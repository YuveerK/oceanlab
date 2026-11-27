/**
 * Directional wave spectrum and seeded Fourier amplitudes.
 *
 * References (see docs/research.md):
 *  [R1] Tessendorf, Simulating Ocean Water, §4.3–4.4 (Gaussian amplitudes, eq. 42–43).
 *  [R2]/[R3] Horvath 2015 via Arc Blanc §3.1: JONSWAP, Donelan–Banner spreading (eq. 8–12).
 *  [R4] Xue et al. 2025 eq. 4–6: fetch-limited JONSWAP parameters and cos-2s spreading.
 *
 * Conventions:
 *  - ω in rad/s, k in rad/m, SI throughout.
 *  - Surface η(x,t) = Σ_k h(k,t) e^{i k·x}, h(k,t) = h0(k) e^{-iω t} + conj(h0(-k)) e^{+iω t}.
 *    With this sign the h0(k) term travels along +k, so the directional spectrum is evaluated
 *    at θ = atan2(kz, kx) − θ_wind. (Tessendorf writes e^{+iωt}; that propagates along −k.)
 *  - E|h0(k)|² = P(k) Δk² / 2 so that Var[η] = Σ_k P(k) Δk² ≈ m0 (both travelling terms counted).
 */
import { Random, hashSeed } from '../core/Random';
import { signedIndex } from './ReferenceFFT';

export const GRAVITY = 9.81;
export const SEAWATER_DENSITY = 1025;
/** Dispersion is quantised to multiples of 2π/T_REPEAT so GPU time can be wrapped exactly (Tessendorf §4.? looping). */
export const DISPERSION_REPEAT_PERIOD_S = 4096;
export const OMEGA_QUANTUM = (2 * Math.PI) / DISPERSION_REPEAT_PERIOD_S;

export type SpreadingModel = 'donelan-banner' | 'mitsuyasu';

export interface SeaState {
  /** Wind speed at 10 m, m/s. */
  windSpeed10m: number;
  /** Direction the wind blows TOWARDS, radians, measured from +X towards +Z. */
  windDirectionRad: number;
  /** Fetch, m. */
  fetchM: number;
  /** Water depth, m (finite-depth dispersion + TMA). Use ≥ 200 for deep water. */
  depthM: number;
  /** Horizontal displacement multiplier λ (0 = no chop). Rendering parameter, not spectral. */
  choppiness: number;
  /** Swell component, energy normalised to its own Hs (independent of the wind sea). */
  swellHeightM: number;
  swellPeriodS: number;
  swellDirectionRad: number;
  /** Directional spreading model for the wind sea. */
  spreading: SpreadingModel;
  /** Fraction of directional spread blended to isotropic (Arc Blanc δ inverted): 0 = model, 1 = isotropic. */
  isotropicBlend: number;
  seed: number;
}

export const DEFAULT_SEA_STATE: SeaState = {
  windSpeed10m: 7,
  windDirectionRad: 0.35,
  fetchM: 60_000,
  depthM: 500,
  choppiness: 0.9,
  swellHeightM: 0.45,
  swellPeriodS: 9,
  swellDirectionRad: -0.25,
  spreading: 'donelan-banner',
  isotropicBlend: 0.0,
  seed: 1337,
};

/** Clamp unsafe user input. Returns a new object. */
export function sanitizeSeaState(s: SeaState): SeaState {
  const finite = (v: number, d: number) => (Number.isFinite(v) ? v : d);
  return {
    windSpeed10m: Math.min(Math.max(finite(s.windSpeed10m, 7), 0), 40),
    windDirectionRad: finite(s.windDirectionRad, 0),
    fetchM: Math.min(Math.max(finite(s.fetchM, 60_000), 1_000), 1_000_000),
    depthM: Math.min(Math.max(finite(s.depthM, 500), 1), 5000),
    choppiness: Math.min(Math.max(finite(s.choppiness, 0.9), 0), 2),
    swellHeightM: Math.min(Math.max(finite(s.swellHeightM, 0), 0), 8),
    swellPeriodS: Math.min(Math.max(finite(s.swellPeriodS, 9), 4), 20),
    swellDirectionRad: finite(s.swellDirectionRad, 0),
    spreading: s.spreading === 'mitsuyasu' ? 'mitsuyasu' : 'donelan-banner',
    isotropicBlend: Math.min(Math.max(finite(s.isotropicBlend, 0), 0), 1),
    seed: (Math.floor(finite(s.seed, 1)) >>> 0) || 1,
  };
}

// ---------------------------------------------------------------- dispersion

/** ω(k) = sqrt(g k tanh(k d)). */
export function dispersionOmega(k: number, depth: number): number {
  return Math.sqrt(GRAVITY * k * Math.tanh(Math.min(k * depth, 20)));
}

/** Kinematic surface tension σ/ρ of sea water (m³/s²): 0.074 N/m ÷ 1025 kg/m³. */
export const SURFACE_TENSION = 0.074 / 1025;

/**
 * Gravity–capillary dispersion ω² = (g k + (σ/ρ) k³) tanh(k d). Capillarity matters only for
 * λ ≲ 10 cm (it equals gravity at λ ≈ 1.7 cm); used for the time evolution of the cascades so
 * the shortest (gravity–capillary) band moves at its true phase speed.
 */
export function dispersionOmegaGC(k: number, depth: number): number {
  return Math.sqrt((GRAVITY * k + SURFACE_TENSION * k * k * k) * Math.tanh(Math.min(k * depth, 20)));
}

/**
 * Cox & Munk (1954) clean-surface mean-square slope (sum of both directions), from sun-glitter
 * photographs: mss = 0.003 + 5.12·10⁻³ · U12.5 (U in m/s; U10 used here, a small difference).
 */
export function coxMunkMss(windSpeed: number): number {
  return 0.003 + 5.12e-3 * Math.max(windSpeed, 0);
}

/**
 * Calibrate the gravity–capillary band (the last cascade) so the total resolved mean-square slope
 * does not exceed the Cox–Munk measurement for this wind (leaving `floor` for unresolved roughness).
 * The saturation-range tail extrapolated from the wind-sea spectrum is wind-independent, whereas the
 * measured short-wave slope grows with wind; without this the band over-roughened light winds.
 * Only scales down. Returns the amplitude factor applied.
 */
export function calibrateCapillaryBand(spectra: CascadeSpectrum[], windSpeed: number, floor = 0.0015): number {
  if (spectra.length < 4) return 1;
  const last = spectra[spectra.length - 1];
  const others = spectra.slice(0, -1).reduce((a, s) => a + s.expectedSlopeVarianceX + s.expectedSlopeVarianceZ, 0);
  const own = last.expectedSlopeVarianceX + last.expectedSlopeVarianceZ;
  if (own <= 0) return 1;
  const target = Math.max(coxMunkMss(windSpeed) - floor - others, 0);
  const f2 = Math.min(1, target / own);
  const f = Math.sqrt(f2);
  if (f >= 1) return 1;
  for (let i = 0; i < last.h0.length; i++) last.h0[i] *= f;
  for (let i = 0; i < last.h0Double.length; i++) last.h0Double[i] *= f;
  last.expectedVariance *= f2;
  last.expectedSlopeVarianceX *= f2;
  last.expectedSlopeVarianceZ *= f2;
  return f;
}

/** dω/dk for finite depth. Deep-water limit: g / (2ω). */
export function dispersionDOmegaDk(k: number, depth: number): number {
  const kd = Math.min(k * depth, 20);
  const th = Math.tanh(kd);
  const omega = Math.sqrt(GRAVITY * k * th);
  if (omega < 1e-9) return Math.sqrt(GRAVITY * depth);
  const sech2 = 1 - th * th;
  return (GRAVITY * (th + kd * sech2)) / (2 * omega);
}

/** Inverse of deep/finite-depth dispersion by Newton iteration. */
export function wavenumberFromOmega(omega: number, depth: number): number {
  let k = (omega * omega) / GRAVITY; // deep-water guess
  for (let i = 0; i < 30; i++) {
    const f = dispersionOmega(k, depth) - omega;
    const d = dispersionDOmegaDk(k, depth);
    const step = f / d;
    k = Math.max(k - step, 1e-9);
    if (Math.abs(step) < 1e-12 * k) break;
  }
  return k;
}

export function quantizeOmega(omega: number): number {
  return Math.floor(omega / OMEGA_QUANTUM) * OMEGA_QUANTUM;
}

// ---------------------------------------------------------------- JONSWAP

export interface JonswapParams {
  alpha: number;
  omegaPeak: number;
  gamma: number;
}

/** Fetch-limited JONSWAP parameters, [R4] eq. 4 (Hasselmann 1973 α, ωp; Mitsuyasu γ). */
export function jonswapParams(windSpeed: number, fetch: number): JonswapParams {
  const u = Math.max(windSpeed, 0.5);
  const alpha = 0.076 * Math.pow((u * u) / (fetch * GRAVITY), 0.22);
  const omegaPeak = 22 * Math.pow((GRAVITY * GRAVITY) / (u * fetch), 1 / 3);
  const gamma = Math.min(Math.max(7.0 * Math.pow((GRAVITY * fetch) / (u * u), -0.142), 1), 7);
  return { alpha, omegaPeak, gamma };
}

/** JONSWAP S(ω) in m²·s/rad (variance per unit angular frequency). */
export function jonswap(omega: number, p: JonswapParams): number {
  if (omega <= 1e-6) return 0;
  const sigma = omega <= p.omegaPeak ? 0.07 : 0.09;
  const d = omega - p.omegaPeak;
  const r = Math.exp(-(d * d) / (2 * sigma * sigma * p.omegaPeak * p.omegaPeak));
  const pm = Math.exp(-1.25 * Math.pow(p.omegaPeak / omega, 4));
  return ((p.alpha * GRAVITY * GRAVITY) / Math.pow(omega, 5)) * pm * Math.pow(p.gamma, r);
}

/** TMA / Kitaigorodskii depth attenuation φ(ω,h), Thompson–Vincent approximation as used by Horvath. */
export function tmaAttenuation(omega: number, depth: number): number {
  const wh = omega * Math.sqrt(depth / GRAVITY);
  if (wh <= 1) return 0.5 * wh * wh;
  if (wh < 2) return 1 - 0.5 * (2 - wh) * (2 - wh);
  return 1;
}

// ---------------------------------------------------------------- spreading

/** Lanczos log-gamma (g=7, n=9), accurate to ~1e-13 for x > 0. */
export function lgamma(x: number): number {
  const c = [
    0.99999999999980993, 676.5203681218851, -1259.1392167224028, 771.32342877765313,
    -176.61502916214059, 12.507343278686905, -0.13857109526572012, 9.9843695780195716e-6,
    1.5056327351493116e-7,
  ];
  if (x < 0.5) return Math.log(Math.PI / Math.abs(Math.sin(Math.PI * x))) - lgamma(1 - x);
  x -= 1;
  let a = c[0];
  const t = x + 7.5;
  for (let i = 1; i < 9; i++) a += c[i] / (x + i);
  return 0.5 * Math.log(2 * Math.PI) + (x + 0.5) * Math.log(t) - t + Math.log(a);
}

/** Normalised cos-2s spreading: Γ(s+1)/(2√π Γ(s+½)) |cos(θ/2)|^{2s}. ∫_{-π}^{π} D dθ = 1. */
export function cos2s(theta: number, s: number): number {
  const norm = Math.exp(lgamma(s + 1) - lgamma(s + 0.5)) / (2 * Math.sqrt(Math.PI));
  return norm * Math.pow(Math.abs(Math.cos(theta / 2)), 2 * s);
}

/** Mitsuyasu s(ω) as in [R4] eq. 6. */
export function mitsuyasuS(omega: number, omegaPeak: number): number {
  const r = omega / omegaPeak;
  return 16 * Math.pow(r, r <= 1 ? 5 : -2.5);
}

/** Donelan–Banner spreading ([R3] eq. 8–12; Horvath 2015). θ wrapped into [-π, π]. */
export function donelanBanner(omega: number, omegaPeak: number, theta: number): number {
  const r = omega / omegaPeak;
  let beta: number;
  if (r < 0.95) beta = 2.61 * Math.pow(Math.max(r, 0.56), 1.3);
  else if (r < 1.6) beta = 2.28 * Math.pow(r, -1.3);
  else {
    const eps = -0.4 + 0.8393 * Math.exp(-0.567 * Math.log(r * r));
    beta = Math.pow(10, eps);
  }
  const t = wrapAngle(theta);
  const sech = 1 / Math.cosh(beta * t);
  return (beta / (2 * Math.tanh(beta * Math.PI))) * sech * sech;
}

export function wrapAngle(a: number): number {
  let t = (a + Math.PI) % (2 * Math.PI);
  if (t < 0) t += 2 * Math.PI;
  return t - Math.PI;
}

// ---------------------------------------------------------------- components

export interface SpectrumComponent {
  /** Variance density S(ω) [m² s]. */
  S: (omega: number) => number;
  /** Directional distribution D(ω, θ) with θ relative to the component's mean direction. */
  D: (omega: number, theta: number) => number;
  directionRad: number;
}

function swellAlpha(hs: number, omegaPeak: number): number {
  // Normalise a γ=3.3 JONSWAP shape so that 4·sqrt(m0) = Hs (numerical integral).
  const unit: JonswapParams = { alpha: 1, omegaPeak, gamma: 3.3 };
  const m0Unit = integrate((w) => jonswap(w, unit), omegaPeak * 0.3, omegaPeak * 8, 4000);
  return (hs * hs) / 16 / m0Unit;
}

export function buildComponents(state: SeaState): SpectrumComponent[] {
  const s = sanitizeSeaState(state);
  const comps: SpectrumComponent[] = [];
  if (s.windSpeed10m > 0.05) {
    const p = jonswapParams(s.windSpeed10m, s.fetchM);
    const iso = s.isotropicBlend;
    comps.push({
      S: (w) => jonswap(w, p) * tmaAttenuation(w, s.depthM),
      D: (w, th) => {
        const model =
          s.spreading === 'mitsuyasu' ? cos2s(th, mitsuyasuS(w, p.omegaPeak)) : donelanBanner(w, p.omegaPeak, th);
        return (1 - iso) * model + iso / (2 * Math.PI);
      },
      directionRad: s.windDirectionRad,
    });
  }
  if (s.swellHeightM > 0.01) {
    const wp = (2 * Math.PI) / s.swellPeriodS;
    const p: JonswapParams = { alpha: swellAlpha(s.swellHeightM, wp), omegaPeak: wp, gamma: 3.3 };
    comps.push({
      S: (w) => jonswap(w, p) * tmaAttenuation(w, s.depthM),
      D: (_w, th) => cos2s(th, 40),
      directionRad: s.swellDirectionRad,
    });
  }
  return comps;
}

/** Full-plane wavenumber spectrum P(kx,kz) = Σ_c S_c(ω) D_c(ω,θ) (dω/dk) / k  [m⁴]. */
export function wavenumberSpectrum(
  comps: SpectrumComponent[],
  kx: number,
  kz: number,
  depth: number,
): number {
  const k = Math.hypot(kx, kz);
  if (k < 1e-9) return 0;
  const omega = dispersionOmega(k, depth);
  const dwdk = dispersionDOmegaDk(k, depth);
  const th = Math.atan2(kz, kx);
  let sum = 0;
  for (const c of comps) sum += c.S(omega) * c.D(omega, wrapAngle(th - c.directionRad));
  return (sum * dwdk) / k;
}

// ---------------------------------------------------------------- cascades

export interface CascadeConfig {
  /** Domain side length, m. */
  size: number;
  /** Grid resolution (power of two). */
  n: number;
}

export interface BandEdges {
  /** Pairs [kLo, kHi] of the smooth crossover between cascade i and i+1. */
  crossovers: Array<[number, number]>;
}

export const DEFAULT_CASCADES: CascadeConfig[] = [
  { size: 1024, n: 256 },
  { size: 128, n: 256 },
  { size: 16, n: 256 },
  // Gravity–capillary band (λ ≈ 1.6–25 cm): never displaces the mesh (vertex weights fade it out),
  // shades normals close to the camera, and its slope variance moves into BRDF roughness with
  // distance. Its spectrum is the saturation-range tail of the wind sea (see research.md).
  { size: 2, n: 256 },
];

/** Default crossovers chosen inside both neighbours' resolved ranges (see docs/research.md). */
export function defaultBands(cascades: CascadeConfig[]): BandEdges {
  const crossovers: Array<[number, number]> = [];
  for (let i = 0; i + 1 < cascades.length; i++) {
    const nyqCoarse = (Math.PI * cascades[i].n) / cascades[i].size;
    const dkFine = (2 * Math.PI) / cascades[i + 1].size;
    // Upper edge well below the coarse Nyquist, lower edge ≥ ~6 Δk of the fine cascade.
    const hi = 0.8 * nyqCoarse;
    const lo = Math.max(hi * 0.5, 6 * dkFine);
    crossovers.push([Math.min(lo, hi * 0.9), hi]);
  }
  return { crossovers };
}

function smoothstep(e0: number, e1: number, x: number): number {
  const t = Math.min(Math.max((x - e0) / (e1 - e0), 0), 1);
  return t * t * (3 - 2 * t);
}

/** Energy weight of cascade `c` at wavenumber k. Σ_c weight = 1 for every k. Log-k smoothstep. */
export function cascadeWeight(c: number, k: number, bands: BandEdges): number {
  const n = bands.crossovers.length + 1;
  const lk = Math.log(Math.max(k, 1e-9));
  const up = (i: number) => {
    const [lo, hi] = bands.crossovers[i];
    return smoothstep(Math.log(lo), Math.log(hi), lk);
  };
  const below = c === 0 ? 1 : up(c - 1);
  const above = c === n - 1 ? 0 : up(c);
  return below * (1 - above);
}

export interface CascadeSpectrum {
  config: CascadeConfig;
  /** vec4 per bin: [Re h0(k), Im h0(k), Re conj(h0(-k)), Im conj(h0(-k))]. Row-major [z][x]. */
  h0: Float32Array;
  /** Same data in Float64, h0(k) only (2 per bin), for CPU mirrors. */
  h0Double: Float64Array;
  /** Quantised ω per bin (rad/s). */
  omega: Float32Array;
  /** Expected variance Σ P Δk² w (m²). */
  expectedVariance: number;
  /** Expected mean-square slope per axis, Σ k_x² P Δk² w (dimensionless). */
  expectedSlopeVarianceX: number;
  expectedSlopeVarianceZ: number;
}

export function buildCascadeSpectrum(
  state: SeaState,
  cascadeIndex: number,
  cascades: CascadeConfig[] = DEFAULT_CASCADES,
  bands: BandEdges = defaultBands(cascades),
): CascadeSpectrum {
  const s = sanitizeSeaState(state);
  const cfg = cascades[cascadeIndex];
  const { n, size } = cfg;
  const dk = (2 * Math.PI) / size;
  const comps = buildComponents(s);
  const rng = new Random(hashSeed(s.seed, cascadeIndex + 1));
  const h0d = new Float64Array(2 * n * n);
  const omega = new Float32Array(n * n);
  let variance = 0;
  let slopeX = 0;
  let slopeZ = 0;
  for (let z = 0; z < n; z++) {
    for (let x = 0; x < n; x++) {
      // Always draw the two Gaussians so that each bin's phase is independent of the spectrum shape.
      const gr = rng.gaussian();
      const gi = rng.gaussian();
      const mz = signedIndex(z, n);
      const mx = signedIndex(x, n);
      const idx = z * n + x;
      const kx = mx * dk;
      const kz = mz * dk;
      const k = Math.hypot(kx, kz);
      omega[idx] = quantizeOmega(dispersionOmegaGC(k, s.depthM));
      // Exclude k = 0 and the Nyquist row/column (no self-conjugate partner for odd terms).
      if (k < 1e-9 || mx === -n / 2 || mz === -n / 2) continue;
      const w = cascadeWeight(cascadeIndex, k, bands);
      if (w <= 0) continue;
      const p = wavenumberSpectrum(comps, kx, kz, s.depthM) * w;
      const binVar = p * dk * dk;
      const amp = Math.sqrt(binVar / 4); // E|ξr + iξi|² = 2 → E|h0|² = binVar / 2
      h0d[2 * idx] = gr * amp;
      h0d[2 * idx + 1] = gi * amp;
      variance += binVar;
      slopeX += kx * kx * binVar;
      slopeZ += kz * kz * binVar;
    }
  }
  const h0 = new Float32Array(4 * n * n);
  for (let z = 0; z < n; z++) {
    for (let x = 0; x < n; x++) {
      const idx = z * n + x;
      const nIdx = ((n - z) % n) * n + ((n - x) % n);
      h0[4 * idx] = h0d[2 * idx];
      h0[4 * idx + 1] = h0d[2 * idx + 1];
      h0[4 * idx + 2] = h0d[2 * nIdx];
      h0[4 * idx + 3] = -h0d[2 * nIdx + 1];
    }
  }
  return {
    config: cfg,
    h0,
    h0Double: h0d,
    omega,
    expectedVariance: variance,
    expectedSlopeVarianceX: slopeX,
    expectedSlopeVarianceZ: slopeZ,
  };
}

/**
 * Time-evolved spectrum h(k,t) for a CPU mirror: h0(k)e^{-iωt} + conj(h0(-k))e^{+iωt}.
 * Returns interleaved complex Float64 (row-major).
 */
export function evolveSpectrumCpu(spec: CascadeSpectrum, t: number): Float64Array {
  const { n } = spec.config;
  const out = new Float64Array(2 * n * n);
  for (let idx = 0; idx < n * n; idx++) {
    const w = spec.omega[idx];
    const c = Math.cos(w * t);
    const sn = Math.sin(w * t);
    const ar = spec.h0[4 * idx];
    const ai = spec.h0[4 * idx + 1];
    const br = spec.h0[4 * idx + 2];
    const bi = spec.h0[4 * idx + 3];
    // a e^{-iωt} + b e^{+iωt}
    out[2 * idx] = ar * c + ai * sn + br * c - bi * sn;
    out[2 * idx + 1] = ai * c - ar * sn + bi * c + br * sn;
  }
  return out;
}

// ---------------------------------------------------------------- statistics

export function integrate(f: (x: number) => number, a: number, b: number, steps: number): number {
  // Composite Simpson.
  const m = steps % 2 === 0 ? steps : steps + 1;
  const h = (b - a) / m;
  let s = f(a) + f(b);
  for (let i = 1; i < m; i++) s += f(a + i * h) * (i % 2 === 1 ? 4 : 2);
  return (s * h) / 3;
}

/** Analytic m0 = ∫ S(ω) dω over ω(kMin)..ω(kMax) for all components. */
export function analyticVariance(state: SeaState, kMin: number, kMax: number): number {
  const s = sanitizeSeaState(state);
  const comps = buildComponents(s);
  const w0 = dispersionOmega(kMin, s.depthM);
  const w1 = dispersionOmega(kMax, s.depthM);
  let m0 = 0;
  for (const c of comps) m0 += integrate((w) => c.S(w), w0, w1, 20000);
  return m0;
}

export interface SeaStateSummary {
  hsWindSea: number;
  hsSwell: number;
  hsTotal: number;
  peakPeriodS: number;
  peakWavelengthM: number;
  jonswap: JonswapParams;
}

export function summarizeSeaState(state: SeaState): SeaStateSummary {
  const s = sanitizeSeaState(state);
  const p = jonswapParams(s.windSpeed10m, s.fetchM);
  const wind =
    s.windSpeed10m > 0.05
      ? integrate((w) => jonswap(w, p) * tmaAttenuation(w, s.depthM), 0.05, 40, 40000)
      : 0;
  const hsWind = 4 * Math.sqrt(wind);
  const hsSwell = s.swellHeightM > 0.01 ? s.swellHeightM : 0;
  const kp = wavenumberFromOmega(p.omegaPeak, s.depthM);
  return {
    hsWindSea: hsWind,
    hsSwell,
    hsTotal: Math.sqrt(hsWind * hsWind + hsSwell * hsSwell),
    peakPeriodS: (2 * Math.PI) / p.omegaPeak,
    peakWavelengthM: (2 * Math.PI) / kp,
    jonswap: p,
  };
}
