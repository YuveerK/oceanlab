/**
 * CPU water sampler — a documented approximation, never a hidden GPU readback.
 *
 * Uses the SAME seeded spectrum as the GPU cascades: η(x,t) = 2 Re Σ_k h0(k) e^{i(k·x − ωt)}
 * (derivation in docs/research.md). We keep the M bins of highest |h0| from the geometry
 * cascades (default 640, ≈ 95–99% of the variance for typical seas; the captured fraction is
 * reported). Evaluation is double precision with the same quantised ω as the GPU, so phases agree.
 *
 * Choppy displacement: the rendered surface point for undisplaced x0 is x0 + λD(x0). For a world
 * query at x we solve x0 = x − λD(x0) by fixed-point iteration (Arc Blanc Alg. 1, N_iter = 4) and
 * report the residual so callers can check convergence.
 */
import type { CascadeSpectrum } from './Spectrum';

export interface WaterSample {
  height: number;
  normal: { x: number; y: number; z: number };
  /** Linear deep-water orbital velocity at the surface, m/s. */
  velocity: { x: number; y: number; z: number };
  sampleTime: number;
  /** Horizontal residual |x0 + λD(x0) − x| after the fixed-point iterations, m. */
  residual: number;
  valid: boolean;
}

export function makeWaterSample(): WaterSample {
  return {
    height: 0,
    normal: { x: 0, y: 1, z: 0 },
    velocity: { x: 0, y: 0, z: 0 },
    sampleTime: 0,
    residual: 0,
    valid: false,
  };
}

const STRIDE = 6; // kx, kz, omega, Re A, Im A, 1/k   (A = 2 h0)

interface Eval {
  eta: number;
  dx: number;
  dz: number;
  ex: number;
  ez: number;
  dxx: number;
  dzz: number;
  dxz: number;
  ux: number;
  uz: number;
  w: number;
}

export class WaterSampler {
  private modes = new Float64Array(0);
  private count = 0;
  /** Fraction of the total geometry-cascade variance represented by the selected modes. */
  capturedVarianceFraction = 0;
  /** Fraction of the variance with k ≤ kMax (the hull-relevant band) represented. */
  capturedBandFraction = 0;
  choppiness = 0.9;
  iterations = 4;
  private readonly ev: Eval = { eta: 0, dx: 0, dz: 0, ex: 0, ez: 0, dxx: 0, dzz: 0, dxz: 0, ux: 0, uz: 0, w: 0 };

  /**
   * Select the strongest bins with k ≤ kMax across the given cascades. Waves shorter than
   * ~2.5 m (k > 2.5) average out over a 6 m hull; their contribution reaches the boat through
   * the lagged GPU correction instead (see GpuWaterQuery).
   */
  setSpectra(spectra: CascadeSpectrum[], maxModes = 768, kMax = 2.5): void {
    const cand: Array<{ e: number; kx: number; kz: number; w: number; ar: number; ai: number }> = [];
    let total = 0;
    let band = 0;
    for (const s of spectra) {
      const { n, size } = s.config;
      const dk = (2 * Math.PI) / size;
      for (let z = 0; z < n; z++) {
        for (let x = 0; x < n; x++) {
          const idx = z * n + x;
          const ar = s.h0Double[2 * idx];
          const ai = s.h0Double[2 * idx + 1];
          const e = 2 * (ar * ar + ai * ai);
          if (e <= 0) continue;
          total += e;
          const mx = x < n / 2 ? x : x - n;
          const mz = z < n / 2 ? z : z - n;
          if (Math.hypot(mx, mz) * dk > kMax) continue;
          band += e;
          cand.push({ e, kx: mx * dk, kz: mz * dk, w: s.omega[idx], ar, ai });
        }
      }
    }
    cand.sort((a, b) => b.e - a.e);
    const m = Math.min(maxModes, cand.length);
    this.modes = new Float64Array(m * STRIDE);
    let captured = 0;
    for (let i = 0; i < m; i++) {
      const c = cand[i];
      const k = Math.hypot(c.kx, c.kz);
      const o = i * STRIDE;
      this.modes[o] = c.kx;
      this.modes[o + 1] = c.kz;
      this.modes[o + 2] = c.w;
      this.modes[o + 3] = 2 * c.ar;
      this.modes[o + 4] = 2 * c.ai;
      this.modes[o + 5] = k > 0 ? 1 / k : 0;
      captured += c.e;
    }
    this.count = m;
    this.capturedVarianceFraction = total > 0 ? captured / total : 1;
    this.capturedBandFraction = band > 0 ? captured / band : 1;
  }

  get modeCount(): number {
    return this.count;
  }

  /** Evaluate all fields at undisplaced coordinates. `full` adds derivatives and velocity. */
  private evaluate(x0: number, z0: number, t: number, full: boolean): Eval {
    const ev = this.ev;
    let eta = 0, dx = 0, dz = 0, ex = 0, ez = 0, dxx = 0, dzz = 0, dxz = 0, ux = 0, uz = 0, w = 0;
    const md = this.modes;
    for (let i = 0, o = 0; i < this.count; i++, o += STRIDE) {
      const kx = md[o];
      const kz = md[o + 1];
      const om = md[o + 2];
      const th = kx * x0 + kz * z0 - om * t;
      const c = Math.cos(th);
      const s = Math.sin(th);
      // A e^{iθ} = (ar c − ai s) + i (ar s + ai c)
      const re = md[o + 3] * c - md[o + 4] * s;
      const im = md[o + 3] * s + md[o + 4] * c;
      const ik = md[o + 5];
      eta += re;
      // Re[i k̂ A e^{iθ}] = −k̂ · im
      dx -= kx * ik * im;
      dz -= kz * ik * im;
      if (full) {
        ex -= kx * im;
        ez -= kz * im;
        dxx -= kx * kx * ik * re;
        dzz -= kz * kz * ik * re;
        dxz -= kx * kz * ik * re;
        ux += om * kx * ik * re;
        uz += om * kz * ik * re;
        w += om * im; // Re[−iω A e^{iθ}] = ω · im
      }
    }
    ev.eta = eta; ev.dx = dx; ev.dz = dz; ev.ex = ex; ev.ez = ez;
    ev.dxx = dxx; ev.dzz = dzz; ev.dxz = dxz; ev.ux = ux; ev.uz = uz; ev.w = w;
    return ev;
  }

  /** Height etc. of the rendered (choppy-displaced) surface at world (x, z). */
  sample(x: number, z: number, t: number, out: WaterSample = makeWaterSample()): WaterSample {
    const lam = this.choppiness;
    let x0 = x;
    let z0 = z;
    for (let it = 0; it < this.iterations && lam > 0; it++) {
      const e = this.evaluate(x0, z0, t, false);
      x0 = x - lam * e.dx;
      z0 = z - lam * e.dz;
    }
    const e = this.evaluate(x0, z0, t, true);
    out.residual = Math.hypot(x0 + lam * e.dx - x, z0 + lam * e.dz - z);
    out.height = e.eta;
    // Displaced-surface normal: Tz × Tx with Tx = (1+λDxx, ηx, λDxz), Tz = (λDxz, ηz, 1+λDzz).
    const a = 1 + lam * e.dxx;
    const f = 1 + lam * e.dzz;
    const d = lam * e.dxz;
    let nx = e.ez * d - f * e.ex;
    let ny = f * a - d * d;
    let nz = d * e.ex - e.ez * a;
    const len = Math.hypot(nx, ny, nz) || 1;
    nx /= len; ny /= len; nz /= len;
    if (ny < 0) { nx = -nx; ny = -ny; nz = -nz; }
    out.normal.x = nx; out.normal.y = ny; out.normal.z = nz;
    out.velocity.x = e.ux; out.velocity.y = e.w; out.velocity.z = e.uz;
    out.sampleTime = t;
    out.valid = Number.isFinite(e.eta);
    return out;
  }

  /** Raw height at undisplaced coordinates (used by tests). */
  heightAtUndisplaced(x0: number, z0: number, t: number): number {
    return this.evaluate(x0, z0, t, false).eta;
  }

  displacementAtUndisplaced(x0: number, z0: number, t: number): { dx: number; dz: number; eta: number } {
    const e = this.evaluate(x0, z0, t, false);
    return { dx: e.dx, dz: e.dz, eta: e.eta };
  }
}
