/**
 * GPU water queries for physics. A compute pass samples the exact rendered surface (all cascades,
 * plus the local wake field when present) at up to `capacity` world points, inverting the choppy
 * horizontal displacement with a 4-step fixed-point iteration x0 ← xq − λD(x0) (Arc Blanc §3.3).
 * Results are read back asynchronously through a ring of ReadbackBuffers: the main thread never
 * blocks on the GPU. Consumers get the newest completed result (typically 1–3 frames old) and
 * extrapolate it to the current step with η(t) ≈ η + ∂η/∂t·Δt + ∇η·Δx (see BoatPhysics).
 *
 * Output per point (8 floats): η, ∂η/∂x, ∂η/∂z (of the displaced surface), ∂η/∂t, u_x, u_z,
 * η_wake (excess wake height, informational), vertical orbital velocity.
 */
import { Fn, instanceIndex, instancedArray, float, texture, vec2, vec4, uniform } from 'three/tsl';
import { ReadbackBuffer, type ComputeNode, type Node, type StorageBufferNode, type WebGPURenderer } from 'three/webgpu';
import type { WaveCascades } from '../ocean/WaveCascades';
import type { LocalFieldInputs } from '../rendering/OceanMaterial';
import { wakeDetailHeight } from '../wake/WakeDetail';
import { trackFrameFull } from '../wake/BowWave';
import { farWithCoarse } from '../wake/NearWake';
import { bilinearLoad } from '../rendering/TexelFetch';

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
  /**
   * Hull self-field mask (optional): boat forward axis in world xz and water-relative speed (m/s).
   * At planing speed the hull's own pressure-patch waves are not fed back to it (see kernel).
   */
  boatForward?: Node<'vec2'>;
  boatSpeed?: Node<'float'>;
}

export class GpuWaterQuery {
  readonly capacity: number;
  private readonly queries: StorageBufferNode<'vec4'>;
  private readonly results: StorageBufferNode<'vec4'>;
  private readonly kernel: ComputeNode;
  private readonly ring: ReadbackBuffer[] = [];
  private readonly busy: boolean[] = [];
  private nextSlot = 0;
  private generation = 0;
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
      // Convert parametric derivatives to world-space slopes BEFORE adding the
      // world-anchored wake. The latter is not horizontally displaced by the sea.
      const a1 = float(1).add(lam.mul(dxx));
      const f1 = float(1).add(lam.mul(dzz));
      const d1 = lam.mul(dxz);
      const det = f1.mul(a1).sub(d1.mul(d1)).max(0.05);
      const sx = f1.mul(ex).sub(d1.mul(ez)).div(det).toVar();
      const sz = a1.mul(ez).sub(d1.mul(ex)).div(det).toVar();
      const verticalVelocity = et.toVar();
      // Height at a FIXED world position changes at a different rate from a
      // vertically moving water particle on the horizontally displaced grid.
      et.subAssign(lam.mul(sx.mul(ux).add(sz.mul(uz))));
      const wakeEta = float(0).toVar();
      if (wake) {
        // Wake and foam live at displaced WORLD positions, shared with OceanMaterial.
        const rel = xq.sub(wake.domainCenter).div(wake.domainSize.mul(0.5));
        const r = rel.x.abs().max(rel.y.abs());
        const fw = float(1).sub(r.smoothstep(wake.windowInner, float(0.98)));
        // cm: wake coupling switch × hull self-field mask (below).
        const cm = this.uWakeCoupling.toVar();
        // Self-field mask. The pressure patch is a wake GENERATOR; the hull's own flow is already in
        // its planing-pressure model. At speed the patch's local response is far from the static
        // depression the add-back below assumes, so feeding it back double-counts and drove the bow
        // under (calm water, 34 kn: pitch −11°, wet 8.5 m² vs 1.1°, 2.8 m² uncoupled). Inside the
        // hull footprint (+ margin) the coupling fades out above ~2 m/s; at rest it is unchanged.
        // Limitation: at planing speed the hull does not feel old wake directly beneath itself.
        if (wake.boatForward && wake.boatSpeed) {
          const d = xq.sub(wake.detailBoatPosition);
          const f = wake.boatForward;
          const lx = d.dot(f);
          const lz = d.x.mul(f.y).sub(d.y.mul(f.x));
          const inside = float(1).sub(lx.add(0.3).abs().smoothstep(3.6, 5.0)).mul(float(1).sub(lz.abs().smoothstep(1.6, 2.6)));
          cm.mulAssign(float(1).sub(inside.mul(wake.boatSpeed.smoothstep(2, 6))));
        }
        // Far field (0.5 m) blended with the nested near field (0.125 m) around the hull.
        // Hull queries use the 0.5 m far field only. The nested 0.125 m layer resolves the hull's own
        // short pressure waves; fed back into the 1/120 s rigid-body step at rest they drove a
        // self-excited heave/pitch oscillation that threw the idle boat clear of calm water within
        // ~8 s (measured; far field only: stable). The near layer is visual + foam/spray only.
        const wk = farWithCoarse(bilinearLoad(wake.wakeTexture, xq, wake.domainSize, wake.wakeGridN ?? 512), fw, xq, wake.coarse, 'wake').mul(cm);
        wakeEta.assign(wk.x);
        eta.addAssign(wakeEta);
        sx.addAssign(wk.y);
        sz.addAssign(wk.z);
        et.addAssign(wk.w);
        verticalVelocity.addAssign(wk.w);
        // Add back the hydrostatic response to the hull's own pressure (see docs/architecture.md):
        // a floating hull must not lose buoyancy to the static depression it creates itself; only
        // the radiated (dynamic) part of its own wave field acts back on it.
        const fl = farWithCoarse(bilinearLoad(wake.flowTexture, xq, wake.domainSize, wake.wakeGridN ?? 512), fw, xq, wake.coarse, 'flow').mul(cm);
        eta.addAssign(fl.z);
        ux.addAssign(fl.x);
        uz.addAssign(fl.y);
        const fr = wake.bowWave ? trackFrameFull(xq, wake.bowWave) : undefined;
        const detail = wakeDetailHeight(xq, wake, 0, fr);
        const dw = cm;
        eta.addAssign(detail.mul(dw));
        const e = 0.12;
        sx.addAssign(wakeDetailHeight(xq.add(vec2(e, 0)), wake, 0, fr).sub(detail).div(e).mul(dw));
        sz.addAssign(wakeDetailHeight(xq.add(vec2(0, e)), wake, 0, fr).sub(detail).div(e).mul(dw));
        const detailRate = wakeDetailHeight(xq, wake, 0.02, fr).sub(wakeDetailHeight(xq, wake, -0.02, fr)).div(0.04).mul(dw);
        et.addAssign(detailRate);
        verticalVelocity.addAssign(detailRate);
      }
      results.element(i.mul(2)).assign(vec4(eta, sx, sz, et));
      results.element(i.mul(2).add(1)).assign(vec4(ux, uz, wakeEta, verticalVelocity));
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
    const generation = this.generation;
    const t0 = performance.now();
    this.renderer
      .getArrayBufferAsync(this.results.value, rb, 0, n * QUERY_STRIDE * 4)
      .then((r) => {
        const data = new Float32Array(r.buffer!.slice(0, n * QUERY_STRIDE * 4));
        r.release();
        if (generation === this.generation && (!this.latest || time >= this.latest.time)) {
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

  /** Ignore pending readbacks from the previous simulation/sea state. */
  invalidate(): void {
    this.generation++;
    this.latest = null;
  }

  dispose(): void {
    this.invalidate();
    this.kernel.dispose();
    for (const rb of this.ring) rb.dispose();
  }
}
