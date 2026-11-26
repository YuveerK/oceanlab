/**
 * GPU water queries for physics. A compute pass samples the exact rendered surface (all cascades,
 * plus the local wake field when present) at up to `capacity` world points, inverting the choppy
 * horizontal displacement with a 4-step fixed-point iteration x0 ← xq − λD(x0) (Arc Blanc §3.3).
 * Results are read back asynchronously through a ring of ReadbackBuffers: the main thread never
 * blocks on the GPU. Consumers get the newest completed result (typically 1–3 frames old) and
 * extrapolate it to the current step with η(t) ≈ η + ∂η/∂t·Δt + ∇η·Δx (see BoatPhysics).
 *
 * Output per point (8 floats): η, ∂η/∂x, ∂η/∂z (of the displaced surface), ∂η/∂t, u_x, u_z,
 * η_wake (excess wake height, informational), valid flag.
 */
import { Fn, instanceIndex, instancedArray, float, texture, vec2, vec4, uniform } from 'three/tsl';
import { ReadbackBuffer, type ComputeNode, type Node, type StorageBufferNode, type WebGPURenderer } from 'three/webgpu';
import type { WaveCascades } from '../ocean/WaveCascades';
import type { LocalFieldInputs } from '../rendering/OceanMaterial';

export const QUERY_STRIDE = 8;

export interface WaterQueryResult {
  /** Simulation time the query was evaluated at. */
  time: number;
  /** Floating origin at submission (results are in scene coordinates of that origin). */
  originX: number;
  originZ: number;
  count: number;
  /** Query positions (x, z) as submitted. */
  positions: Float32Array;
  data: Float32Array;
  /** Wall-clock latency of the readback, ms. */
  latencyMs: number;
}

/** Extra wake terms sampled by the query kernel (added in milestone 3). */
export interface WakeQueryInputs extends LocalFieldInputs {
  /** Wake flow texture (ux, uz, hull pressure head P_σ/g, 0), same ring mapping as the wake texture. */
  flowTexture: import('three/webgpu').StorageTexture;
}

export class GpuWaterQuery {
  readonly capacity: number;
  private readonly queries: StorageBufferNode<'vec4'>;
  private readonly results: StorageBufferNode<'vec4'>;
  private readonly kernel: ComputeNode;
  private readonly ring: ReadbackBuffer[] = [];
  private readonly busy: boolean[] = [];
  private nextSlot = 0;
  latest: WaterQueryResult | null = null;
  inFlight = 0;
  completed = 0;
  failed = 0;
  readonly uRenderTime = uniform(0);
  /** 1 = the boat feels the wake field (own radiated waves, other disturbances); 0 = background only. */
  readonly uWakeCoupling = uniform(1);

  constructor(
    private readonly renderer: WebGPURenderer,
    cascades: WaveCascades,
    wake: WakeQueryInputs | null,
    capacity = 128,
    ringSize = 3,
  ) {
    this.capacity = capacity;
    this.queries = instancedArray(new Float32Array(capacity * 4), 'vec4');
    this.results = instancedArray(new Float32Array(capacity * QUERY_STRIDE), 'vec4');
    for (let i = 0; i < ringSize; i++) {
      const rb = new ReadbackBuffer(capacity * QUERY_STRIDE * 4);
      rb.name = `waterQueryReadback${i}`;
      this.ring.push(rb);
      this.busy.push(false);
    }
    this.kernel = this.build(cascades, wake);
  }

  private build(cascades: WaveCascades, wake: WakeQueryInputs | null): ComputeNode {
    const { queries, results } = this;
    const sizes = cascades.cascades.map((c) => c.size);
    const n = cascades.n;
    const lam = cascades.uChoppiness;
    const uvOf = (xz: Node<'vec2'>, c: number) => xz.div(sizes[c]).add(0.5 / n);
    return Fn(() => {
      const i = instanceIndex;
      const q = queries.element(i);
      const xq = vec2(q.x, q.y);
      const x0 = xq.toVar();
      for (let it = 0; it < 4; it++) {
        const d = vec2(0).toVar();
        for (let c = 0; c < sizes.length; c++) {
          const s = texture(cascades.disp[c], uvOf(x0, c)).level(float(0));
          d.addAssign(vec2(s.x, s.z));
        }
        x0.assign(xq.sub(d.mul(lam)));
      }
      const eta = float(0).toVar();
      const ex = float(0).toVar();
      const ez = float(0).toVar();
      const dxx = float(0).toVar();
      const dzz = float(0).toVar();
      const dxz = float(0).toVar();
      const et = float(0).toVar();
      const ux = float(0).toVar();
      const uz = float(0).toVar();
      for (let c = 0; c < sizes.length; c++) {
        const uv = uvOf(x0, c);
        const s = texture(cascades.disp[c], uv).level(float(0));
        const dv = texture(cascades.deriv[c], uv).level(float(0));
        const vl = texture(cascades.vel[c], uv).level(float(0));
        eta.addAssign(s.y);
        dxz.addAssign(s.w);
        ex.addAssign(dv.x);
        ez.addAssign(dv.y);
        dxx.addAssign(dv.z);
        dzz.addAssign(dv.w);
        ux.addAssign(vl.x);
        uz.addAssign(vl.y);
        et.addAssign(vl.z);
      }
      const wakeEta = float(0).toVar();
      if (wake) {
        // Wake field lives on the undisplaced grid of the composed surface: η_total = η + w·η_wake.
        const rel = xq.sub(wake.domainCenter).div(wake.domainSize.mul(0.5));
        const r = rel.x.abs().max(rel.y.abs());
        const win = float(1).sub(r.smoothstep(wake.windowInner, float(0.98))).mul(this.uWakeCoupling);
        const wk = texture(wake.wakeTexture, xq.div(wake.domainSize)).level(float(0));
        wakeEta.assign(wk.x.mul(win));
        eta.addAssign(wakeEta);
        ex.addAssign(wk.y.mul(win));
        ez.addAssign(wk.z.mul(win));
        et.addAssign(wk.w.mul(win));
        // Add back the hydrostatic response to the hull's own pressure (see docs/architecture.md):
        // a floating hull must not lose buoyancy to the static depression it creates itself; only
        // the radiated (dynamic) part of its own wave field acts back on it.
        const fl = texture(wake.flowTexture, xq.div(wake.domainSize)).level(float(0));
        eta.addAssign(fl.z.mul(win));
        ux.addAssign(fl.x.mul(win));
        uz.addAssign(fl.y.mul(win));
      }
      const a1 = float(1).add(lam.mul(dxx));
      const f1 = float(1).add(lam.mul(dzz));
      const d1 = lam.mul(dxz);
      const nx = ez.mul(d1).sub(f1.mul(ex));
      const ny = f1.mul(a1).sub(d1.mul(d1)).max(0.05);
      const nz = d1.mul(ex).sub(ez.mul(a1));
      results.element(i.mul(2)).assign(vec4(eta, nx.negate().div(ny), nz.negate().div(ny), et));
      results.element(i.mul(2).add(1)).assign(vec4(ux, uz, wakeEta, 1));
    })()
      .compute(this.capacity, [64])
      .setName('waterQuery');
  }

  /** Dispatch a query for `count` points (x,z interleaved, scene coordinates). Non-blocking. */
  submit(positions: Float32Array, count: number, time: number, originX: number, originZ: number): boolean {
    const slot = this.nextSlot;
    if (this.busy[slot]) return false;
    const n = Math.min(count, this.capacity);
    const attr = this.queries.value;
    const arr = attr.array as Float32Array;
    for (let i = 0; i < n; i++) {
      arr[4 * i] = positions[2 * i];
      arr[4 * i + 1] = positions[2 * i + 1];
    }
    attr.needsUpdate = true;
    this.renderer.compute(this.kernel);
    const rb = this.ring[slot];
    this.busy[slot] = true;
    this.nextSlot = (slot + 1) % this.ring.length;
    this.inFlight++;
    const posCopy = positions.slice(0, 2 * n);
    const t0 = performance.now();
    this.renderer
      .getArrayBufferAsync(this.results.value, rb, 0, n * QUERY_STRIDE * 4)
      .then((r) => {
        const data = new Float32Array(r.buffer!.slice(0, n * QUERY_STRIDE * 4));
        r.release();
        if (!this.latest || time >= this.latest.time) {
          this.latest = { time, originX, originZ, count: n, positions: posCopy, data, latencyMs: performance.now() - t0 };
        }
        this.completed++;
      })
      .catch((e) => {
        this.failed++;
        console.warn('[OceanLab] water query readback failed', e);
      })
      .finally(() => {
        this.busy[slot] = false;
        this.inFlight--;
      });
    return true;
  }

  dispose(): void {
    this.kernel.dispose();
    for (const rb of this.ring) rb.dispose();
  }
}
