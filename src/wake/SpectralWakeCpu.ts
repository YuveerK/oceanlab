/**
 * CPU (double precision) reference of the local dispersive wake solver.
 *
 * Linear potential flow on a periodic patch with an absorbing sponge and an applied surface
 * pressure p (P = p/ρ, m²/s²). In Fourier space, with G(k) = |k| tanh(|k| h) (Dirichlet-to-Neumann
 * operator for depth h) and ω² = g G:
 *     ∂η̂/∂t = G φ̂,       ∂φ̂/∂t = −g η̂ − P̂
 * For P constant over a step the exact solution is (η_p = −P̂/g):
 *     η̂' = η_p + (η̂ − η_p) cos ωΔt + (G/ω) φ̂ sin ωΔt
 *     φ̂' = φ̂ cos ωΔt − (ω/G)(η̂ − η_p) sin ωΔt
 * so the scheme has no CFL limit and no numerical dispersion: every mode travels with the exact
 * phase speed of the finite-depth dispersion relation, which is what produces Kelvin wakes
 * (Rabaud & Moisy 2013 [R7] use the same linear framework). The k = 0 mode is held at zero
 * (volume conservation). Optional damping multiplies the oscillation about η_p by exp(−(γ + 2ν k²)Δt).
 * The pressure is low-pass filtered by exp(−(kσ)²/2) (compact smooth footprint).
 */
import { fft2d, signedIndex } from '../ocean/ReferenceFFT';
import { GRAVITY } from '../ocean/Spectrum';

export interface SpectralWakeParams {
  /** Patch side length, m. */
  size: number;
  n: number;
  depth: number;
  /** Uniform damping rate γ, 1/s. */
  damping: number;
  /** Eddy viscosity ν (m²/s) for the 2νk² damping term. */
  viscosity: number;
  /** Gaussian filter width applied to the pressure, m. */
  pressureFilter: number;
}

export function dtnOperator(k: number, depth: number): number {
  if (k === 0) return 0;
  const kh = k * depth;
  return kh > 20 ? k : k * Math.tanh(kh);
}

export class SpectralWakeCpu {
  readonly eta: Float64Array;
  readonly phi: Float64Array;
  /** Last filtered pressure head P_σ/g (m), spatial. */
  readonly head: Float64Array;
  private readonly kx: Float64Array;
  private readonly kz: Float64Array;

  constructor(readonly p: SpectralWakeParams) {
    const nn = p.n * p.n;
    this.eta = new Float64Array(nn);
    this.phi = new Float64Array(nn);
    this.head = new Float64Array(nn);
    this.kx = new Float64Array(p.n);
    this.kz = new Float64Array(p.n);
    const dk = (2 * Math.PI) / p.size;
    for (let i = 0; i < p.n; i++) {
      // Nyquist bin treated as zero wavenumber for derivatives, but kept for dispersion.
      this.kx[i] = signedIndex(i, p.n) * dk;
      this.kz[i] = this.kx[i];
    }
  }

  /** One exact step. `pressure` is P = p/ρ per cell (m²/s²); `sponge` multiplies η, φ first. */
  step(dt: number, pressure: Float64Array | null = null, sponge: Float64Array | null = null): void {
    const { n, depth } = this.p;
    const nn = n * n;
    const S = new Float64Array(2 * nn);
    const Q = new Float64Array(2 * nn);
    for (let i = 0; i < nn; i++) {
      const s = sponge ? sponge[i] : 1;
      S[2 * i] = this.eta[i] * s;
      S[2 * i + 1] = this.phi[i] * s;
      Q[2 * i] = pressure ? pressure[i] : 0;
    }
    const Sh = fft2d(S, n, -1);
    const Qh = fft2d(Q, n, -1);
    const out = new Float64Array(2 * nn);
    const hd = new Float64Array(2 * nn);
    const g = GRAVITY;
    const sig2 = this.p.pressureFilter * this.p.pressureFilter;
    for (let z = 0; z < n; z++) {
      for (let x = 0; x < n; x++) {
        const i = z * n + x;
        const j = ((n - z) % n) * n + ((n - x) % n);
        // Split packed transform of η + iφ (both real).
        const er = 0.5 * (Sh[2 * i] + Sh[2 * j]);
        const ei = 0.5 * (Sh[2 * i + 1] - Sh[2 * j + 1]);
        const pr = 0.5 * (Sh[2 * i + 1] + Sh[2 * j + 1]);
        const pi = -0.5 * (Sh[2 * i] - Sh[2 * j]);
        const kx = this.kx[x];
        const kz = this.kz[z];
        const k = Math.hypot(kx, kz);
        if (k === 0) continue;
        const G = dtnOperator(k, depth);
        const w = Math.sqrt(g * G);
        const filt = Math.exp(-0.5 * k * k * sig2);
        const Pr = Qh[2 * i] * filt;
        const Pi = Qh[2 * i + 1] * filt;
        const epr = -Pr / g;
        const epi = -Pi / g;
        const c = Math.cos(w * dt);
        const s = Math.sin(w * dt);
        const decay = Math.exp(-(this.p.damping + 2 * this.p.viscosity * k * k) * dt);
        // Damping acts on the oscillation about the forced equilibrium η_p, not on η_p itself.
        const ner = epr + ((er - epr) * c + (G / w) * pr * s) * decay;
        const nei = epi + ((ei - epi) * c + (G / w) * pi * s) * decay;
        const npr = (pr * c - (w / G) * (er - epr) * s) * decay;
        const npi = (pi * c - (w / G) * (ei - epi) * s) * decay;
        // Recompose η̂ + i φ̂.
        out[2 * i] = ner - npi;
        out[2 * i + 1] = nei + npr;
        hd[2 * i] = Pr / g;
        hd[2 * i + 1] = Pi / g;
      }
    }
    const back = fft2d(out, n, 1);
    const hb = fft2d(hd, n, 1);
    const inv = 1 / nn;
    for (let i = 0; i < nn; i++) {
      this.eta[i] = back[2 * i] * inv;
      this.phi[i] = back[2 * i + 1] * inv;
      this.head[i] = hb[2 * i] * inv;
    }
  }

  /** Total energy per unit density: ½ g Σ η² dA + ½ Σ φ G φ dA (Parseval). */
  energy(): number {
    const { n, size, depth } = this.p;
    const nn = n * n;
    const dA = (size / n) ** 2;
    let pot = 0;
    for (let i = 0; i < nn; i++) pot += this.eta[i] * this.eta[i];
    pot *= 0.5 * GRAVITY * dA;
    const P = new Float64Array(2 * nn);
    for (let i = 0; i < nn; i++) P[2 * i] = this.phi[i];
    const Ph = fft2d(P, n, -1);
    let kin = 0;
    for (let z = 0; z < n; z++) {
      for (let x = 0; x < n; x++) {
        const i = z * n + x;
        const k = Math.hypot(this.kx[x], this.kz[z]);
        kin += dtnOperator(k, depth) * (Ph[2 * i] ** 2 + Ph[2 * i + 1] ** 2);
      }
    }
    kin *= (0.5 * dA) / nn;
    return pot + kin;
  }
}

/** Absorbing sponge factor for a cell at periodic Chebyshev radius r ∈ [0,1] from the window centre. */
export function spongeFactor(r: number, dt: number, inner = 0.78, rate = 4): number {
  if (r > 0.97) return 0;
  const t = Math.min(Math.max((r - inner) / (1 - inner), 0), 1);
  const s = t * t * (3 - 2 * t);
  return Math.exp(-rate * s * s * dt);
}
