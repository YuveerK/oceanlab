/**
 * GPU local dispersive wake field (mirror of SpectralWakeCpu, see that file for the maths).
 *
 * Domain: N×N cells of a world-anchored periodic patch of side L (scene x ↔ cell ⌊x/dx⌋ mod N).
 * Because the exact spectral update is shift-invariant, "scrolling" needs no copies: the active
 * window is just the periodic image nearest to a moving centre, and a sponge band at Chebyshev
 * radius ≥ `spongeInner` (in units of L/2) absorbs waves and clears cells before they re-enter on
 * the opposite side. Disturbances therefore stay fixed in world space while the window follows
 * the boat. L divides the floating-origin quantum, so rebasing never moves the data.
 *
 * Per fixed step (one renderer.compute batch):
 *   prepare   S·sponge → A[0];  P = p/ρ (hull + impulses) → A[1]
 *   FFT⁻      A (2 fields)
 *   spectral  exact update + derivative/velocity spectra → C (4 fields)
 *   FFT⁺      C (4 fields)
 *   assemble  S ← η + iφ;  wakeTex = (η, ηx, ηz, ηt);  flowTex = (ux, uz, P_σ/g, 0)
 *
 * Hull forcing: p = ρ g d with d the depth of the analytic hull bottom below the boat's local
 * water plane (from the physics samples), i.e. the classic moving-pressure-patch model of a
 * displacement hull [R7]. This is a perturbation-only field added to the FFT ocean (it does not
 * replace the background spectrum); the coupling to the background is linear superposition.
 */
import {
  Fn, If, abs, cos, exp, float, instanceIndex, instancedArray, max, min, round, select, sin, smoothstep, sqrt, tan,
  textureStore, uint, uniform, uvec2, vec2, vec4, uniformArray,
} from 'three/tsl';
import { HalfFloatType, NearestFilter, RepeatWrapping, StorageTexture, Vector2, Vector3, Vector4, type ComputeNode, type Node, type StorageBufferNode, type WebGPURenderer } from 'three/webgpu';
import { GpuFFT } from '../gpu/GpuFFT';
import { TRACK_POINTS } from './BowWave';
import { GRAVITY } from '../ocean/Spectrum';
import { cflSubsteps } from './BaselineWaveCpu';

export const MAX_IMPULSES = 16;
/** Hull footprint sub-samples per wake cell and axis (anti-aliasing; mirrored on the CPU). */
export const HULL_SS = 3;
/** 'spectral' = dispersive linear potential flow (§7.2); 'baseline' = damped wave equation (§7.1). */
export type WakeMode = 'spectral' | 'baseline';
const FWD_FIELDS = 2;
const INV_FIELDS = 4;

export interface WakeSolverOptions {
  n: number;
  size: number;
  depth: number;
  damping: number;
  viscosity: number;
  pressureFilter: number;
  spongeInner: number;
  spongeRate: number;
  /** Hull footprint sub-samples per cell and axis (anti-aliasing); default HULL_SS. */
  hullSubsamples?: number;
}

export const DEFAULT_WAKE: WakeSolverOptions = {
  n: 512,
  size: 256,
  depth: 500,
  damping: 0.015,
  viscosity: 0.001,
  pressureFilter: 0.35,
  spongeInner: 0.78,
  spongeRate: 4,
};

const mulI = (a: Node<'vec2'>) => vec2(a.y.negate(), a.x);

/** TSL mirror of HullGeometry's analytic hull (local frame, +x bow, +y up, +z starboard). */
/** Gunwale half-breadth of the analytic hull at local x (m); 0 beyond the bow. */
export function hullHalfBreadth(lx: Node<'float'>): Node<'float'> {
  const t = lx.sub(0.3).div(2.7);
  const ell = sqrt(max(float(1).sub(t.mul(t)), 0));
  return select(lx.lessThan(0.3), float(1.1), ell.mul(1.1));
}

export function hullBottomY(lx: Node<'float'>, lz: Node<'float'>): Node<'float'> {
  const t = lx.sub(0.3).div(2.7);
  const ell = sqrt(max(float(1).sub(t.mul(t)), 0));
  const yk = select(lx.lessThan(0.8), float(0), lx.sub(0.8).div(2.2).pow(2).mul(0.55));
  const bc = select(lx.lessThan(0.3), float(0.98), ell.mul(0.98));
  const bg = select(lx.lessThan(0.3), float(1.1), ell.mul(1.1));
  const dr = float(18).add(smoothstep(0.3, 3.0, lx).mul(24)).mul(Math.PI / 180);
  const yc = yk.add(bc.mul(tan(dr)));
  const ys = float(0.95).add(smoothstep(-1.0, 3.0, lx).mul(0.3));
  const a = abs(lz);
  const bottom = yk.add(yc.sub(yk).mul(a.div(max(bc, 1e-4))));
  const side = yc.add(ys.sub(yc).mul(a.sub(bc).div(max(bg.sub(bc), 1e-4))));
  const inside = lx.greaterThan(-3.0).and(lx.lessThan(3.0)).and(a.lessThan(bg));
  return select(inside, select(a.lessThan(bc), bottom, side), float(1e4));
}

/** Pressure taper toward the transom (local x = −3 m): 0 at the stern edge, 1 from 0.7 m forward. */
export const TRANSOM_X = -3.0;
export const TRANSOM_TAPER = 0.7;
function transomTaper(lx: Node<'float'>): Node<'float'> {
  return smoothstep(TRANSOM_X, TRANSOM_X + TRANSOM_TAPER, lx);
}
export function transomTaperCpu(lx: number): number {
  const t = Math.min(Math.max((lx - TRANSOM_X) / TRANSOM_TAPER, 0), 1);
  return t * t * (3 - 2 * t);
}

export class WakeSolver {
  readonly n: number;
  readonly size: number;
  readonly wakeTexture: StorageTexture;
  readonly flowTexture: StorageTexture;
  readonly uCenter = uniform(new Vector2());
  readonly uWindowInner = uniform(0.62);
  readonly uDepth = uniform(500);
  readonly uDamping = uniform(0.015);
  readonly uViscosity = uniform(0.001);
  readonly uFilter = uniform(0.35);
  readonly uDt = uniform(1 / 60);
  /** Boat pose: position, and rotation rows (row-major R, local→world). */
  readonly uBoatPos = uniform(new Vector3(0, -100, 0));
  readonly uBoatR0 = uniform(new Vector3(1, 0, 0));
  readonly uBoatR1 = uniform(new Vector3(0, 1, 0));
  readonly uBoatR2 = uniform(new Vector3(0, 0, 1));
  /** Horizontal water-relative velocity (scene xz), used for the slender-ship Kelvin source pair. */
  readonly uBoatVel = uniform(new Vector2());
  /**
   * Strength of the speed-dependent Kelvin wave-making sources (0..1), independent of hydrostatic
   * load normalisation so a planing hull still radiates divergent/transverse arms.
   */
  readonly uWaveMake = uniform(0);
  /** Near-field bow-wave crest amplitude (m), see BowWave.ts. */
  readonly uBowWave = uniform(0);
  /** Largest bow-wave strength recorded along the track (early-out for the near-field pattern). */
  readonly uBowWaveMax = uniform(0);
  /** Smoothed heading rate (rad/s), for laying the near-field pattern along the curved track. */
  readonly uTurnRate = uniform(0);
  /** Recorded boat path for the near-field pattern (see BowWave.trackCoords). */
  readonly track: Vector4[] = Array.from({ length: TRACK_POINTS }, () => new Vector4());
  readonly uTrack = uniformArray(this.track, 'vec4');
  /** Local water plane under the boat: (η at boat x/z, ∂η/∂x, ∂η/∂z). */
  readonly uPlane = uniform(new Vector3());
  /**
   * Multiplier on the geometric head: start-up ramp × (total hull lift / hydrostatic lift), so the
   * pressure patch carries the hull's full vertical load including planing (dynamic) lift.
   */
  readonly uHullGain = uniform(0);
  /** Impulses: (x, z, head amplitude m, σ m); amplitude 0 = inactive. */
  readonly impulses: Vector4[] = Array.from({ length: MAX_IMPULSES }, () => new Vector4(0, 0, 0, 1));
  private readonly uImpulses = uniformArray(this.impulses, 'vec4');

  private readonly S: StorageBufferNode<'vec2'>;
  private readonly A: StorageBufferNode<'vec2'>;
  private readonly B: StorageBufferNode<'vec2'>;
  private readonly C: StorageBufferNode<'vec2'>;
  private readonly D: StorageBufferNode<'vec2'>;
  private readonly fwd: GpuFFT;
  private readonly inv: GpuFFT;
  private readonly passes: ComputeNode[];
  private readonly baselinePasses: ComputeNode[];
  private readonly clearNode: ComputeNode;
  mode: WakeMode = 'spectral';
  /** Baseline wave speed c (m/s) and damping μ (1/s). */
  readonly uWaveSpeed = uniform(4);
  readonly uWaveDamping = uniform(0.1);
  steps = 0;

  constructor(
    private readonly renderer: WebGPURenderer,
    readonly options: WakeSolverOptions = DEFAULT_WAKE,
  ) {
    const n = options.n;
    const nn = n * n;
    this.n = n;
    this.size = options.size;
    this.uDepth.value = options.depth;
    this.uDamping.value = options.damping;
    this.uViscosity.value = options.viscosity;
    this.uFilter.value = options.pressureFilter;
    this.S = instancedArray(nn, 'vec2');
    this.A = instancedArray(nn * FWD_FIELDS, 'vec2');
    this.B = instancedArray(nn * FWD_FIELDS, 'vec2');
    this.C = instancedArray(nn * INV_FIELDS, 'vec2');
    this.D = instancedArray(nn * INV_FIELDS, 'vec2');
    this.fwd = new GpuFFT(n, FWD_FIELDS, this.A, this.B, -1);
    this.inv = new GpuFFT(n, INV_FIELDS, this.C, this.D, 1);
    this.wakeTexture = makeTex(n, 'wakeField');
    this.flowTexture = makeTex(n, 'wakeFlow');
    this.passes = [this.makePrepare(GRAVITY, 'wakePrepare'), ...this.fwd.passes, this.makeSpectral(), ...this.inv.passes, this.makeAssemble()];
    this.baselinePasses = [this.makePrepare(1, 'wakeBaselinePrepare'), this.makeBaselineStep(), this.makeBaselineAssemble()];
    const S = this.S;
    const wt = this.wakeTexture;
    const ft = this.flowTexture;
    const log2n = Math.log2(n);
    this.clearNode = Fn(() => {
      S.element(instanceIndex).assign(vec2(0));
      const c = uvec2(instanceIndex.bitAnd(uint(n - 1)), instanceIndex.shiftRight(uint(log2n)));
      textureStore(wt, c, vec4(0));
      textureStore(ft, c, vec4(0));
    })().compute(nn, [64]);
  }

  get dx(): number {
    return this.size / this.n;
  }

  /** Sponge/clear S into A[0..nn); forcing head (× headScale) into A[nn..2nn).x. */
  private makePrepare(headScale: number, name: string): ComputeNode {
    const { n, S, A } = this;
    const nn = n * n;
    const log2n = Math.log2(n);
    const L = this.size;
    const dx = L / n;
    const o = this.options;
    const { uCenter, uBoatPos, uBoatR0, uBoatR1, uBoatR2, uBoatVel, uWaveMake, uPlane, uHullGain, uImpulses, uDt } = this;
    const g = GRAVITY;
    const SS = o.hullSubsamples ?? HULL_SS;
    return Fn(() => {
      const i = instanceIndex;
      const ix = i.bitAnd(uint(n - 1));
      const iz = i.shiftRight(uint(log2n));
      const pos = vec2(float(ix), float(iz)).add(0.5).mul(dx);
      const rel = pos.sub(uCenter).toVar();
      rel.subAssign(round(rel.div(L)).mul(L));
      const r = max(abs(rel.x), abs(rel.y)).div(L / 2);
      const s = smoothstep(o.spongeInner, 1.0, r);
      // Ring storage: cells at the seam (r → 1) are cleared outright so nothing re-enters.
      const sp = select(r.greaterThan(0.97), float(0), exp(s.mul(s).mul(-o.spongeRate).mul(uDt)));
      A.element(i).assign(S.element(i).mul(sp));
      const w = uCenter.add(rel);
      // Hull: intersect the vertical line through w with the tilted hull bottom (2 fixed-point steps),
      // averaged over SS×SS sub-samples per cell. A single sample per cell made the footprint edges
      // (above all the square transom) snap from cell to cell as the boat moved, pulsing the load
      // at U/dx (≈ 20 Hz at 20 kn) and radiating a regular washboard of ripples into the wake.
      const head = float(0).toVar();
      const near = abs(w.x.sub(uBoatPos.x)).lessThan(6.0).and(abs(w.y.sub(uBoatPos.z)).lessThan(6.0));
      If(near.and(uHullGain.greaterThan(0)), () => {
        const acc = float(0).toVar();
        for (let sx = 0; sx < SS; sx++) {
          for (let sz = 0; sz < SS; sz++) {
            const ox = ((sx + 0.5) / SS - 0.5) * dx;
            const oz = ((sz + 0.5) / SS - 0.5) * dx;
            const dxw = w.x.add(ox).sub(uBoatPos.x);
            const dzw = w.y.add(oz).sub(uBoatPos.z);
            const yw = uBoatPos.y.toVar();
            const lxLast = float(0).toVar();
            for (let it = 0; it < 2; it++) {
              const dy = yw.sub(uBoatPos.y);
              // local = Rᵀ (w − pos): columns of R.
              const lx = uBoatR0.x.mul(dxw).add(uBoatR1.x.mul(dy)).add(uBoatR2.x.mul(dzw));
              const lz = uBoatR0.z.mul(dxw).add(uBoatR1.z.mul(dy)).add(uBoatR2.z.mul(dzw));
              const ly = hullBottomY(lx, lz);
              yw.assign(uBoatPos.y.add(uBoatR1.x.mul(lx)).add(uBoatR1.y.mul(ly)).add(uBoatR1.z.mul(lz)));
              lxLast.assign(lx);
            }
            const plane = uPlane.x.add(uPlane.y.mul(dxw)).add(uPlane.z.mul(dzw));
            // Pressure falls to atmospheric where the flow leaves the transom (no step at the stern).
            acc.addAssign(max(plane.sub(yw), 0).mul(transomTaper(lxLast)));
          }
        }
        head.assign(min(acc.mul(uHullGain).div(SS * SS), 1.8));
      });
      // Slender-ship Kelvin pair: bow elevation (negative head) + stern trough, ∝ U²/g.
      // Modest amplitudes — large sources pile into an unphysical tubular stern ridge.
      const spd2 = uBoatVel.dot(uBoatVel);
      If(spd2.greaterThan(1.0).and(uWaveMake.greaterThan(0.02)), () => {
        const amp = min(spd2.div(g).mul(0.1), 0.6).mul(uWaveMake);
        // Columns of local-to-world R: forward and starboard in the world XZ plane.
        const fwd = vec2(uBoatR0.x, uBoatR2.x);
        const right = vec2(uBoatR0.z, uBoatR2.z);
        const bow = vec2(uBoatPos.x, uBoatPos.z).add(fwd.mul(2.5));
        const stern = vec2(uBoatPos.x, uBoatPos.z).add(fwd.mul(-2.8));
        const db = w.sub(bow);
        const ds = w.sub(stern);
        head.addAssign(amp.negate().mul(exp(db.dot(db).mul(-1.0 / (1.1 * 1.1 * 2)))));
        head.addAssign(amp.mul(0.7).mul(exp(ds.dot(ds).mul(-1.0 / (1.3 * 1.3 * 2)))));
        // Soft shoulder lobes feed divergent arms without dominating the centreline.
        const port = vec2(uBoatPos.x, uBoatPos.z).add(fwd.mul(-0.4)).add(right.mul(1.05));
        const stbd = vec2(uBoatPos.x, uBoatPos.z).add(fwd.mul(-0.4)).add(right.mul(-1.05));
        const side = amp.mul(0.55);
        const dp = w.sub(port);
        const dt2 = w.sub(stbd);
        head.addAssign(side.mul(exp(dp.dot(dp).mul(-1.0 / (0.7 * 0.7 * 2)))));
        head.addAssign(side.mul(exp(dt2.dot(dt2).mul(-1.0 / (0.7 * 0.7 * 2)))));
      });
      for (let k = 0; k < MAX_IMPULSES; k++) {
        const im = uImpulses.element(k) as unknown as Node<'vec4'>;
        const d = w.sub(vec2(im.x, im.y));
        const rr = d.dot(d);
        head.addAssign(im.z.mul(exp(rr.div(im.w.mul(im.w).mul(-2)))));
      }
      A.element(uint(nn).add(i)).assign(vec2(head.mul(headScale), 0));
    })()
      .compute(nn, [64])
      .setName(name);
  }

  private makeSpectral(): ComputeNode {
    const { n, A, C } = this;
    const nn = n * n;
    const log2n = Math.log2(n);
    const dk = (2 * Math.PI) / this.size;
    const g = GRAVITY;
    const { uDepth, uDamping, uViscosity, uFilter, uDt } = this;
    return Fn(() => {
      const i = instanceIndex;
      const x = i.bitAnd(uint(n - 1));
      const z = i.shiftRight(uint(log2n));
      const jx = uint(n).sub(x).bitAnd(uint(n - 1));
      const jz = uint(n).sub(z).bitAnd(uint(n - 1));
      const j = jz.mul(uint(n)).add(jx);
      const si = A.element(i).toVar();
      const sj = A.element(j).toVar();
      const q = A.element(uint(nn).add(i)).toVar();
      const eta = vec2(si.x.add(sj.x), si.y.sub(sj.y)).mul(0.5).toVar();
      const phi = vec2(si.y.add(sj.y), si.x.sub(sj.x).negate()).mul(0.5).toVar();
      const sx = select(x.greaterThanEqual(uint(n / 2)), float(x).sub(n), float(x));
      const sz = select(z.greaterThanEqual(uint(n / 2)), float(z).sub(n), float(z));
      const kx = sx.mul(dk);
      const kz = sz.mul(dk);
      // Derivative wavenumbers vanish on the Nyquist row/column (keeps derivative fields real).
      const kxd = select(x.equal(uint(n / 2)), float(0), kx);
      const kzd = select(z.equal(uint(n / 2)), float(0), kz);
      const k = sqrt(kx.mul(kx).add(kz.mul(kz)));
      const kh = min(k.mul(uDepth), 20);
      const e2 = exp(kh.mul(-2));
      const G = k.mul(float(1).sub(e2).div(float(1).add(e2)));
      const w = sqrt(G.mul(g));
      const isZero = k.lessThan(1e-9);
      const Gs = max(G, 1e-12);
      const ws = max(w, 1e-12);
      const filt = exp(k.mul(k).mul(uFilter.mul(uFilter)).mul(-0.5));
      const P = q.mul(filt).toVar();
      const ep = P.mul(-1 / g);
      const c = cos(w.mul(uDt));
      const s = sin(w.mul(uDt));
      const decay = exp(uDamping.add(uViscosity.mul(2).mul(k).mul(k)).mul(uDt).negate());
      const de = eta.sub(ep);
      const ne = ep.add(de.mul(c).add(phi.mul(Gs.div(ws).mul(s))).mul(decay)).toVar();
      const np = phi.mul(c).sub(de.mul(ws.div(Gs).mul(s))).mul(decay).toVar();
      If(isZero, () => {
        ne.assign(vec2(0));
        np.assign(vec2(0));
        P.assign(vec2(0));
      });
      C.element(i).assign(ne.add(mulI(np)));
      // ηx + iηz
      C.element(uint(nn).add(i)).assign(mulI(ne).mul(kxd).sub(ne.mul(kzd)));
      // ηt + i P_σ/g
      C.element(uint(2 * nn).add(i)).assign(np.mul(G).add(mulI(P.mul(1 / g))));
      // ux + i uz (surface velocity ∇φ)
      C.element(uint(3 * nn).add(i)).assign(mulI(np).mul(kxd).sub(np.mul(kzd)));
    })()
      .compute(nn, [64])
      .setName('wakeSpectral');
  }

  private makeAssemble(): ComputeNode {
    const { n, S, C } = this;
    const nn = n * n;
    const log2n = Math.log2(n);
    const wt = this.wakeTexture;
    const ft = this.flowTexture;
    const inv = 1 / nn;
    return Fn(() => {
      const i = instanceIndex;
      const s = C.element(i).mul(inv).toVar();
      const d1 = C.element(uint(nn).add(i)).mul(inv);
      const d2 = C.element(uint(2 * nn).add(i)).mul(inv);
      const d3 = C.element(uint(3 * nn).add(i)).mul(inv);
      S.element(i).assign(s);
      const coord = uvec2(i.bitAnd(uint(n - 1)), i.shiftRight(uint(log2n)));
      textureStore(wt, coord, vec4(s.x, d1.x, d1.y, d2.x));
      textureStore(ft, coord, vec4(d3.x, d3.y, d2.y, 0));
    })()
      .compute(nn, [64])
      .setName('wakeAssemble');
  }

  // ------------------------------------------------------------ §7.1 baseline (non-dispersive)

  private makeBaselineStep(): ComputeNode {
    const { n, S, A } = this;
    const nn = n * n;
    const log2n = Math.log2(n);
    const inv = 1 / (this.dx * this.dx);
    const { uWaveSpeed, uWaveDamping, uDt } = this;
    return Fn(() => {
      const i = instanceIndex;
      const x = i.bitAnd(uint(n - 1));
      const z = i.shiftRight(uint(log2n));
      const m = uint(n - 1);
      const at = (xx: Node<'uint'>, zz: Node<'uint'>) => {
        const j = zz.mul(uint(n)).add(xx);
        return A.element(j).x.add(A.element(uint(nn).add(j)).x);
      };
      const xm = x.add(uint(n - 1)).bitAnd(m);
      const xp = x.add(uint(1)).bitAnd(m);
      const zm = z.add(uint(n - 1)).bitAnd(m);
      const zp = z.add(uint(1)).bitAnd(m);
      const lap = at(xm, z).add(at(xp, z)).add(at(x, zm)).add(at(x, zp)).sub(at(x, z).mul(4)).mul(inv);
      const s = A.element(i);
      const v = s.y.add(uDt.mul(uWaveSpeed.mul(uWaveSpeed).mul(lap).sub(uWaveDamping.mul(s.y))));
      S.element(i).assign(vec2(s.x.add(uDt.mul(v)), v));
    })()
      .compute(nn, [64])
      .setName('wakeBaselineStep');
  }

  private makeBaselineAssemble(): ComputeNode {
    const { n, S, A } = this;
    const nn = n * n;
    const log2n = Math.log2(n);
    const wt = this.wakeTexture;
    const ft = this.flowTexture;
    const half = 0.5 / this.dx;
    return Fn(() => {
      const i = instanceIndex;
      const x = i.bitAnd(uint(n - 1));
      const z = i.shiftRight(uint(log2n));
      const m = uint(n - 1);
      const e = (xx: Node<'uint'>, zz: Node<'uint'>) => S.element(zz.mul(uint(n)).add(xx)).x;
      const ex = e(x.add(uint(1)).bitAnd(m), z).sub(e(x.add(uint(n - 1)).bitAnd(m), z)).mul(half);
      const ez = e(x, z.add(uint(1)).bitAnd(m)).sub(e(x, z.add(uint(n - 1)).bitAnd(m))).mul(half);
      const s = S.element(i);
      const coord = uvec2(x, z);
      textureStore(wt, coord, vec4(s.x, ex, ez, s.y));
      textureStore(ft, coord, vec4(0, 0, A.element(uint(nn).add(i)).x, 0));
    })()
      .compute(nn, [64])
      .setName('wakeBaselineAssemble');
  }

  /** Switch solver; clears the state (the two models store different variables). */
  setMode(mode: WakeMode): void {
    if (mode === this.mode) return;
    this.mode = mode;
    this.clear();
  }

  /** Advance one fixed step. */
  step(dt: number): void {
    if (this.mode === 'spectral') {
      this.uDt.value = dt;
      this.renderer.compute(this.passes);
    } else {
      const k = cflSubsteps(this.uWaveSpeed.value, dt, this.dx);
      this.uDt.value = dt / k;
      const list: ComputeNode[] = [];
      for (let s = 0; s < k; s++) list.push(this.baselinePasses[0], this.baselinePasses[1]);
      list.push(this.baselinePasses[2]);
      this.renderer.compute(list);
    }
    this.steps++;
  }

  clear(): void {
    this.renderer.compute(this.clearNode);
  }

  /** Spatial state buffer (η, φ) per cell, for tests. */
  get debugState(): StorageBufferNode<'vec2'> {
    return this.S;
  }

  dispose(): void {
    this.fwd.dispose();
    this.inv.dispose();
    for (const p of this.passes) p.dispose();
    for (const p of this.baselinePasses) p.dispose();
    this.clearNode.dispose();
    this.wakeTexture.dispose();
    this.flowTexture.dispose();
  }
}

function makeTex(n: number, name: string): StorageTexture {
  const t = new StorageTexture(n, n);
  t.type = HalfFloatType;
  t.wrapS = RepeatWrapping;
  t.wrapT = RepeatWrapping;
  // Nearest + manual bilinear in every consumer (TexelFetch.ts): no sampler binding, which keeps
  // the ocean shader and water-query kernel within WebGPU's 16-samplers-per-stage limit.
  t.magFilter = NearestFilter;
  t.minFilter = NearestFilter;
  t.generateMipmaps = false;
  t.name = name;
  return t;
}
