/**
 * Persistent vessel foam / propeller churn field (§9.1, §9.2). Separate from ambient whitecaps
 * (which live in the FFT cascades), so sea-state changes never erase wake foam.
 *
 * State per cell (ping-pong storage buffers, world-anchored ring like the wake, same window centre):
 *   x  foam density 0..1 (fine bubbles / surface foam, lifetime τ_foam)
 *   y  churn 0..1 (dense aerated core, lifetime τ_churn; decays partly into foam)
 *   zw jet velocity (m/s, water frame) of the propeller wash, decays with τ_jet
 *
 * Step (one compute pass, ping-pong):
 *   u = wind drift + wake surface velocity ∇φ + jet + churn-scaled seeded curl-noise turbulence
 *   semi-Lagrangian advection  q(x) ← bilinear(q, x − u Δt)          (numerically diffusive; see docs)
 *   decay and sources (prop jet core, hull waterline/transom foam, steep wake crests)
 *
 * The propeller jet speed uses actuator-disk momentum theory: Δv = −V + √(V² + 2|T|/(ρA)), with V
 * the advance speed and A the disk area. Visual turbulence is an approximation, not resolved
 * propeller cavitation or bubble dynamics.
 */
import {
  Fn, If, abs, clamp, exp, float, floor, instanceIndex, instancedArray, int, length, max, min, mx_noise_float, round,
  saturate, select, smoothstep, texture, textureStore, uint, uniform, uvec2, vec2, vec3, vec4,
} from 'three/tsl';
import { HalfFloatType, LinearFilter, RepeatWrapping, StorageTexture, Vector2, type ComputeNode, type Node, type StorageBufferNode, type WebGPURenderer } from 'three/webgpu';
import { hullBottomY, type WakeSolver } from '../wake/WakeSolver';

export interface FoamParams {
  n: number;
  size: number;
  foamLifetime: number;
  churnLifetime: number;
  jetLifetime: number;
}

export const DEFAULT_FOAM: FoamParams = { n: 1024, size: 256, foamLifetime: 12, churnLifetime: 3, jetLifetime: 0.6 };

export class FoamSolver {
  readonly n: number;
  readonly size: number;
  readonly texture: StorageTexture;
  readonly uDt = uniform(1 / 60);
  readonly uTime = uniform(0);
  readonly uFoamTau = uniform(12);
  readonly uChurnTau = uniform(3);
  readonly uJetTau = uniform(0.6);
  /** Wind drift of surface foam (m/s, scene frame), ≈ 3 % of U10 [documented assumption]. */
  readonly uDrift = uniform(new Vector2());
  /** Propeller: position (scene x, z), jet direction (unit, water frame), Δv (m/s), strength 0..1. */
  readonly uPropPos = uniform(new Vector2());
  readonly uJetDir = uniform(new Vector2(-1, 0));
  readonly uJetDv = uniform(0);
  readonly uJetStrength = uniform(0);
  /** Hull water-relative speed (m/s) for waterline/transom foam. */
  readonly uHullSpeed = uniform(0);
  /** Steep wake crests: slope threshold band for breaking foam. */
  readonly uCrestSlope = uniform(new Vector2(0.28, 0.55));
  readonly uTurbulence = uniform(1.2);
  private readonly F: [StorageBufferNode<'vec4'>, StorageBufferNode<'vec4'>];
  private readonly kernels: [ComputeNode, ComputeNode];
  private readonly clearNode: ComputeNode;
  private parity = 0;

  constructor(
    private readonly renderer: WebGPURenderer,
    private readonly wake: WakeSolver,
    readonly params: FoamParams = DEFAULT_FOAM,
  ) {
    this.n = params.n;
    this.size = params.size;
    this.uFoamTau.value = params.foamLifetime;
    this.uChurnTau.value = params.churnLifetime;
    this.uJetTau.value = params.jetLifetime;
    const nn = this.n * this.n;
    this.F = [instancedArray(nn, 'vec4'), instancedArray(nn, 'vec4')];
    this.texture = new StorageTexture(this.n, this.n);
    this.texture.type = HalfFloatType;
    this.texture.wrapS = RepeatWrapping;
    this.texture.wrapT = RepeatWrapping;
    this.texture.magFilter = LinearFilter;
    this.texture.minFilter = LinearFilter;
    this.texture.generateMipmaps = false;
    this.texture.name = 'vesselFoam';
    this.kernels = [this.build(this.F[0], this.F[1]), this.build(this.F[1], this.F[0])];
    const [a, b] = this.F;
    const tex = this.texture;
    const n = this.n;
    const log2n = Math.log2(n);
    this.clearNode = Fn(() => {
      a.element(instanceIndex).assign(vec4(0));
      b.element(instanceIndex).assign(vec4(0));
      textureStore(tex, uvec2(instanceIndex.bitAnd(uint(n - 1)), instanceIndex.shiftRight(uint(log2n))), vec4(0));
    })().compute(nn, [64]);
  }

  get dx(): number {
    return this.size / this.n;
  }

  private build(src: StorageBufferNode<'vec4'>, dst: StorageBufferNode<'vec4'>): ComputeNode {
    const n = this.n;
    const log2n = Math.log2(n);
    const L = this.size;
    const dx = L / n;
    const w = this.wake;
    const Lw = w.size;
    const tex = this.texture;
    const u = this;
    const fetch = (ix: Node<'int'>, iz: Node<'int'>) =>
      src.element(iz.bitAnd(int(n - 1)).mul(int(n)).add(ix.bitAnd(int(n - 1))));
    /** Periodic bilinear sample at continuous cell coordinates (cell centres at i + ½). */
    const bilinear = (p: Node<'vec2'>) => {
      const q = p.sub(0.5);
      const f0 = floor(q);
      const f = q.sub(f0);
      const x0 = int(f0.x);
      const z0 = int(f0.y);
      const a = fetch(x0, z0);
      const b = fetch(x0.add(1), z0);
      const c = fetch(x0, z0.add(1));
      const d = fetch(x0.add(1), z0.add(1));
      return a.mul(float(1).sub(f.x)).add(b.mul(f.x)).mul(float(1).sub(f.y)).add(c.mul(float(1).sub(f.x)).add(d.mul(f.x)).mul(f.y));
    };
    return Fn(() => {
      const i = instanceIndex;
      const ix = i.bitAnd(uint(n - 1));
      const iz = i.shiftRight(uint(log2n));
      const pos = vec2(float(ix), float(iz)).add(0.5).mul(dx);
      const rel = pos.sub(w.uCenter).toVar();
      rel.subAssign(round(rel.div(L)).mul(L));
      const r = max(abs(rel.x), abs(rel.y)).div(L / 2);
      const xw = w.uCenter.add(rel).toVar();
      const out = vec4(0).toVar();
      If(r.lessThan(0.97), () => {
        const cur = src.element(i);
        const flow = texture(w.flowTexture, xw.div(Lw)).level(float(0));
        const wk = texture(w.wakeTexture, xw.div(Lw)).level(float(0));
        // Seeded curl-noise turbulence, scaled by local churn (visual mixing model).
        const np = vec3(xw.mul(0.45), u.uTime.mul(0.35));
        const e = 0.35;
        const n0 = mx_noise_float(np);
        const nx = mx_noise_float(np.add(vec3(e, 0, 0)));
        const nz = mx_noise_float(np.add(vec3(0, e, 0)));
        const curl = vec2(nz.sub(n0), n0.sub(nx)).div(e);
        const turb = curl.mul(u.uTurbulence).mul(min(cur.y, 1).mul(0.8).add(min(cur.x, 1).mul(0.08)));
        const vel = u.uDrift.add(flow.xy).add(cur.zw).add(turb);
        const a = bilinear(xw.sub(vel.mul(u.uDt)).div(dx));
        const dt = u.uDt;
        const churnDecay = exp(dt.div(u.uChurnTau).negate());
        const churn = a.y.mul(churnDecay).toVar();
        const foam = a.x.mul(exp(dt.div(u.uFoamTau).negate())).add(a.y.mul(float(1).sub(churnDecay)).mul(0.35)).toVar();
        const jet = a.zw.mul(exp(dt.div(u.uJetTau).negate())).toVar();
        // Source rates (1/s), applied with saturation dF = rate·(1 − F)·dt so overlapping sources
        // (a boat circling over its own wake) approach full coverage asymptotically, not linearly.
        const srcFoam = float(0).toVar();
        const srcChurn = float(0).toVar();

        // --- propeller wash: jet core along the thrust axis behind the propeller
        const toCell = xw.sub(u.uPropPos);
        If(length(toCell).lessThan(14).and(u.uJetStrength.greaterThan(0.002)), () => {
          const along = toCell.dot(u.uJetDir);
          const segLen = u.uJetDv.mul(0.12).add(1.0);
          const t = clamp(along, 0, segLen);
          const perp = length(toCell.sub(u.uJetDir.mul(t)));
          const sigma = t.mul(0.12).add(0.28);
          const g = exp(perp.mul(perp).div(sigma.mul(sigma).mul(-2))).mul(select(along.lessThan(-0.3), float(0), float(1)));
          const s = u.uJetStrength.mul(g);
          srcChurn.addAssign(s.mul(2.8));
          srcFoam.addAssign(s.mul(0.35));
          const k = float(1).sub(exp(dt.mul(g).mul(-10)));
          jet.assign(jet.add(u.uJetDir.mul(u.uJetDv).sub(jet).mul(k.mul(min(u.uJetStrength.mul(4), 1)))));
        });

        // --- hull: waterline band and transom (water-relative speed driven)
        const bp = w.uBoatPos;
        const dxw = xw.x.sub(bp.x);
        const dzw = xw.y.sub(bp.z);
        If(abs(dxw).lessThan(6).and(abs(dzw).lessThan(6)).and(u.uHullSpeed.greaterThan(1.5)), () => {
          const lx = w.uBoatR0.x.mul(dxw).add(w.uBoatR2.x.mul(dzw));
          const lz = w.uBoatR0.z.mul(dxw).add(w.uBoatR2.z.mul(dzw));
          const ly = hullBottomY(lx, lz);
          const yw = bp.y.add(w.uBoatR1.x.mul(lx)).add(w.uBoatR1.y.mul(min(ly, 5))).add(w.uBoatR1.z.mul(lz));
          const plane = w.uPlane.x.add(w.uPlane.y.mul(dxw)).add(w.uPlane.z.mul(dzw));
          const depth = plane.sub(yw);
          const speedF = smoothstep(1.5, 9.0, u.uHullSpeed);
          // Waterline: the edge of the wetted footprint (shallow immersion), where spray sheets separate.
          const band = smoothstep(0.0, 0.03, depth).mul(float(1).sub(smoothstep(0.06, 0.16, depth))).mul(select(ly.lessThan(100), float(1), float(0)));
          srcFoam.addAssign(band.mul(speedF).mul(1.4));
          srcChurn.addAssign(band.mul(speedF).mul(0.6));
          // Transom: separated flow behind the stern.
          const behind = smoothstep(-2.6, -3.1, lx).mul(float(1).sub(smoothstep(-4.2, -5.5, lx)));
          const across = float(1).sub(smoothstep(0.7, 1.05, abs(lz)));
          srcChurn.addAssign(behind.mul(across).mul(speedF).mul(2.5));
        });

        // --- steep wake crests (breaking-likelihood proxy from the wake slope)
        const slope = length(wk.yz);
        srcFoam.addAssign(smoothstep(u.uCrestSlope.x, u.uCrestSlope.y, slope).mul(0.55));
        foam.addAssign(srcFoam.mul(dt).mul(float(1).sub(saturate(foam))));
        churn.addAssign(srcChurn.mul(dt).mul(float(1).sub(saturate(churn))));

        out.assign(vec4(clamp(foam, 0, 1), clamp(churn, 0, 1), jet));
      });
      dst.element(i).assign(out);
      textureStore(tex, uvec2(ix, iz), vec4(out.x, out.y, out.z, out.w));
    })()
      .compute(n * n, [64])
      .setName('foamStep');
  }

  step(dt: number, time: number): void {
    this.uDt.value = dt;
    this.uTime.value = time;
    this.renderer.compute(this.kernels[this.parity]);
    this.parity ^= 1;
  }

  clear(): void {
    this.renderer.compute(this.clearNode);
    this.parity = 0;
  }

  /** Current state buffer (after the last step), for tests. */
  get debugState(): StorageBufferNode<'vec4'> {
    return this.F[this.parity];
  }

  dispose(): void {
    for (const k of this.kernels) k.dispose();
    this.clearNode.dispose();
    this.texture.dispose();
  }
}

