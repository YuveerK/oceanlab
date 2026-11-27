/**
 * Daylight model (CPU): absolute sun and sky levels in scene radiometric units.
 *
 *  Direct normal irradiance — Kasten's Linke-turbidity formulation (ESRA, Rigollier et al. 2000):
 *    DNI = E0 · exp(−0.8662 · T_L · m · δR(m)),  E0 = 1361 W/m²,
 *    m: Kasten & Young (1989) relative air mass; δR: Kasten (1996) Rayleigh optical thickness.
 *  Diffuse horizontal irradiance — ESRA clear-sky model (same paper, same T_L):
 *    E_dh = E0 · Trd(T_L) · Fd(h),  Trd = −1.5843e-2 + 3.0543e-2 T_L + 3.797e-4 T_L²,
 *    Fd = A0 + A1 sin h + A2 sin² h (A0..A2 quadratic in T_L). (Liu & Jordan's τ_d = 0.271 − 0.294 τ_b
 *    was used first; it underestimates clear-sky diffuse light by ≈ 20 %.)
 *  Cloud cover (EMPIRICAL): direct attenuated by (1 − 0.97 c), diffuse blends to an overcast global
 *    irradiance of 28 % of the clear-sky global (typical overcast transmittance 0.2–0.35).
 *  Sky luminance distribution — CIE Standard General Sky (ISO 15469 / CIE S 011:2003):
 *    L/Lz = φ(Z) f(χ) / (φ(0) f(Zs)),  φ(Z) = 1 + a·exp(b/cos Z),
 *    f(χ) = 1 + c·(exp(dχ) − exp(dπ/2)) + e·cos²χ.
 *    Type 12 (clear) → 13 (polluted clear) with haze (same gradation a, b; only the indicatrix changes).
 *    Partial cloud is a SUM of two distributions — the clear-sky part (clear diffuse × (1 − c)) and an
 *    overcast type-1 part (the cloud-deck diffuse) — each with its own zenith luminance. (Interpolating
 *    the CIE parameters instead was tried: it is strongly non-linear and removed the horizon
 *    brightening already at 10 % cloud.)
 *  Each zenith luminance is set so that its ∫ L cos Z dω over the sky equals its share of E_dh.
 *  Sun colour: spectral transmittance along air mass m at effective wavelengths of the sRGB primaries
 *    (0.61, 0.55, 0.465 µm): Rayleigh τ_R = 0.008735 λ^−4.08 (Leckner 1978) plus Ångström aerosol
 *    τ_a = β λ^−1.3 with β ≈ 0.04 (T_L − 2) (EMPIRICAL mapping); normalised to unit luminance.
 *    (Preetham's extinction was used first; with the sunset preset's exaggerated Rayleigh factor it gave
 *    a magenta-red sun, g/r ≈ 0.08, and pink foam and glints.)
 *
 * Scene units: irradiance in W/m² ÷ UNIT_W (radiance likewise per sr). With UNIT_W = 190 a white
 * diffuse surface (ρ ≈ 0.85) lit by the 38° midday sun has radiance ≈ 0.8 before tone mapping.
 */
import { Color, Vector3 } from 'three/webgpu';

export const UNIT_W = 190;
const E0 = 1361;
const LUMA = [0.2126, 0.7152, 0.0722];

export interface DaylightInputs {
  sunElevationDeg: number;
  sunAzimuthDeg: number;
  /** Preetham turbidity (2 = very clear … 10 = hazy); Linke turbidity T_L ≈ turbidity + 1. */
  turbidity: number;
  rayleigh: number;
  mieCoefficient: number;
  cloudCoverage: number;
  cloudDensity: number;
}

export interface Daylight {
  sunDirection: Vector3;
  /** Direct sun irradiance on a surface facing the sun (scene units, linear RGB). */
  sunIrradiance: Color;
  /** Sun disc radiance (scene units) for the visible disc. */
  sunDiscRadiance: number;
  /** Diffuse sky irradiance on a horizontal surface (scene units, luminance). */
  skyHorizontal: number;
  /** Clear-sky part: zenith luminance (scene units) and CIE parameters (a, b, c, d, e). */
  zenithLuminance: number;
  cie: [number, number, number, number, number];
  /** Overcast (cloud-deck, CIE type 1) part: zenith luminance (scene units). */
  zenithOvercast: number;
  /** Effective overcast fraction 0..1 (from cloud coverage × density). */
  overcast: number;
  /** Diagnostics in W/m². */
  dniW: number;
  dhiW: number;
}

export const CIE_CLEAR: [number, number, number, number, number] = [-1, -0.32, 10, -3, 0.45]; // type 12
export const CIE_POLLUTED: [number, number, number, number, number] = [-1, -0.32, 16, -3, 0.3]; // type 13
export const CIE_OVERCAST: [number, number, number, number, number] = [4, -0.7, 0, -1, 0]; // type 1

export function airMass(elevationRad: number): number {
  const hDeg = Math.max((elevationRad * 180) / Math.PI, -0.5);
  return 1 / (Math.sin(Math.max(elevationRad, -0.0087)) + 0.50572 * Math.pow(hDeg + 6.07995, -1.6364));
}

/** Kasten (1996) Rayleigh optical thickness: polynomial fit for m ≤ 20, linear fit above. */
export function rayleighThickness(m: number): number {
  if (m > 20) return 1 / (10.4 + 0.718 * m);
  return 1 / (6.6296 + 1.7513 * m - 0.1202 * m * m + 0.0065 * m ** 3 - 0.00013 * m ** 4);
}

export function cieRelative(cosZ: number, chi: number, cosZs: number, p: readonly number[]): number {
  const [a, b, c, d, e] = p;
  const phi = (cz: number) => 1 + a * Math.exp(b / Math.max(cz, 0.01));
  const f = (x: number) => 1 + c * (Math.exp(d * x) - Math.exp((d * Math.PI) / 2)) + e * Math.cos(x) ** 2;
  return (phi(cosZ) * f(chi)) / (phi(1) * f(Math.acos(Math.min(Math.max(cosZs, -1), 1))));
}

/** ∫ (L/Lz) cos Z dω over the upper hemisphere (sr). */
export function cieHorizontalIntegral(sunDir: Vector3, p: readonly number[], nTheta = 48, nPhi = 96): number {
  let sum = 0;
  const dT = Math.PI / 2 / nTheta;
  const dP = (2 * Math.PI) / nPhi;
  for (let i = 0; i < nTheta; i++) {
    const z = (i + 0.5) * dT;
    const cz = Math.cos(z);
    const sz = Math.sin(z);
    for (let j = 0; j < nPhi; j++) {
      const ph = (j + 0.5) * dP;
      const vx = sz * Math.cos(ph);
      const vy = cz;
      const vz = sz * Math.sin(ph);
      const chi = Math.acos(Math.min(Math.max(vx * sunDir.x + vy * sunDir.y + vz * sunDir.z, -1), 1));
      sum += cieRelative(cz, chi, sunDir.y, p) * cz * sz * dT * dP;
    }
  }
  return sum;
}

const SUN_LAMBDA_UM = [0.61, 0.55, 0.465];

/** Ångström turbidity β from Linke turbidity (EMPIRICAL, clean maritime air β ≈ 0.03–0.06). */
export function angstromBeta(TL: number): number {
  return Math.max(0.04 * (TL - 2), 0.01);
}

/** Direct-beam spectral transmittance (R, G, B) along relative air mass m. */
export function sunTransmittance(m: number, beta: number): [number, number, number] {
  return SUN_LAMBDA_UM.map((l) => Math.exp(-m * (0.008735 * l ** -4.08 + beta * l ** -1.3))) as [number, number, number];
}

/** ESRA diffuse transmission at zenith, Trd(T_L) (Rigollier et al. 2000, eq. 21). */
export function esraDiffuseTransmission(TL: number): number {
  return -1.5843e-2 + 3.0543e-2 * TL + 3.797e-4 * TL * TL;
}

/** ESRA diffuse angular function Fd(h) (Rigollier et al. 2000, eqs. 22–23). */
export function esraDiffuseAngular(TL: number, sinH: number): number {
  const trd = esraDiffuseTransmission(TL);
  let a0 = 2.6463e-1 - 6.1581e-2 * TL + 3.1408e-3 * TL * TL;
  if (a0 * trd < 2e-3) a0 = 2e-3 / trd;
  const a1 = 2.0402 + 1.8945e-2 * TL - 1.1161e-2 * TL * TL;
  const a2 = -1.3025 + 3.9231e-2 * TL + 8.5079e-3 * TL * TL;
  return Math.max(a0 + a1 * sinH + a2 * sinH * sinH, 0);
}

const lerp5 = (a: readonly number[], b: readonly number[], t: number) => a.map((v, i) => v + (b[i] - v) * t) as [number, number, number, number, number];

export function computeDaylight(p: DaylightInputs): Daylight {
  const el = (p.sunElevationDeg * Math.PI) / 180;
  const az = (p.sunAzimuthDeg * Math.PI) / 180;
  const sunDirection = new Vector3(Math.cos(el) * Math.cos(az), Math.sin(el), Math.cos(el) * Math.sin(az)).normalize();
  const sinH = Math.max(sunDirection.y, 0);
  const m = airMass(el);
  const TL = p.turbidity + 1;
  const tauB = sunDirection.y > -0.01 ? Math.exp(-0.8662 * TL * m * rayleighThickness(m)) : 0;
  const dniClear = E0 * tauB;
  const dhiClear = sunDirection.y > -0.01 ? E0 * esraDiffuseTransmission(TL) * esraDiffuseAngular(TL, sinH) : 0;
  const overcast = Math.min(1, p.cloudCoverage * p.cloudDensity * 1.15);
  const dni = dniClear * (1 - 0.97 * overcast);
  const dhiClearPart = dhiClear * (1 - overcast);
  const dhiOvercastPart = overcast * 0.28 * (dniClear * sinH + dhiClear);
  const dhi = dhiClearPart + dhiOvercastPart;
  const tint = sunTransmittance(m, angstromBeta(TL));
  const ty = tint[0] * LUMA[0] + tint[1] * LUMA[1] + tint[2] * LUMA[2] || 1;
  const sunScene = dni / UNIT_W;
  const sunIrradiance = new Color(sunScene * (tint[0] / ty), sunScene * (tint[1] / ty), sunScene * (tint[2] / ty));
  const haze = Math.min(Math.max((p.turbidity - 2) / 4, 0), 1);
  const cie = lerp5(CIE_CLEAR, CIE_POLLUTED, haze);
  const skyHorizontal = dhi / UNIT_W;
  const iClear = cieHorizontalIntegral(sunDirection, cie);
  const iOvercast = cieHorizontalIntegral(sunDirection, CIE_OVERCAST, 24, 8);
  const zenithLuminance = iClear > 1e-6 ? dhiClearPart / UNIT_W / iClear : 0;
  const zenithOvercast = dhiOvercastPart / UNIT_W / iOvercast;
  const SUN_SOLID_ANGLE = 6.8e-5;
  return {
    sunDirection, sunIrradiance, sunDiscRadiance: sunScene / SUN_SOLID_ANGLE, skyHorizontal, zenithLuminance, cie, zenithOvercast, overcast,
    dniW: dni, dhiW: dhi,
  };
}
