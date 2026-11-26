/**
 * Wake-angle measurement following Rabaud & Moisy 2013 [R7]: the angle is the slope of a linear
 * fit through the maxima of the envelope |ζ| = |η + i H[η]| on each side of the track, where the
 * quadrature field H has spectrum √(G/g) φ̂ (so |ζ| is the local wave amplitude).
 */
import { fft2d, signedIndex } from '../ocean/ReferenceFFT';
import { GRAVITY } from '../ocean/Spectrum';
import { dtnOperator } from './SpectralWakeCpu';

/** R7 Eq. (3): finite-size wake angle (radians) for hull Froude number Fr = U/√(gL). */
export function rabaudMoisyAngle(fr: number): number {
  const frc = Math.sqrt(3 / (4 * Math.PI));
  if (fr <= frc) return Math.atan(1 / Math.sqrt(8));
  const f2 = fr * fr;
  return Math.atan(Math.sqrt(2 * Math.PI * f2 - 1) / (4 * Math.PI * f2 - 1));
}

/** Envelope |η + iH| from interleaved (η, φ) per cell. */
export function wakeEnvelope(state: ArrayLike<number>, n: number, size: number, depth: number): Float64Array {
  const nn = n * n;
  const P = new Float64Array(2 * nn);
  for (let i = 0; i < nn; i++) P[2 * i] = state[2 * i + 1];
  const Ph = fft2d(P, n, -1);
  const dk = (2 * Math.PI) / size;
  for (let z = 0; z < n; z++) {
    for (let x = 0; x < n; x++) {
      const i = z * n + x;
      const k = Math.hypot(signedIndex(x, n) * dk, signedIndex(z, n) * dk);
      const f = Math.sqrt(dtnOperator(k, depth) / GRAVITY) / nn;
      Ph[2 * i] *= f;
      Ph[2 * i + 1] *= f;
    }
  }
  const H = fft2d(Ph, n, 1);
  const env = new Float64Array(nn);
  for (let i = 0; i < nn; i++) env[i] = Math.hypot(state[2 * i], H[2 * i]);
  return env;
}

export interface AngleFit {
  angleDeg: number;
  sides: [number, number];
  points: { d: number; z: number }[];
}

/**
 * Fits the envelope-maximum lines behind a source at scene (xs, zs) moving in +x.
 * `field` is periodic, cell centres at (i + ½)·dx. Distances d ∈ [dMin, dMax] behind the source.
 */
export function fitWakeAngle(
  field: Float64Array, n: number, size: number, xs: number, zs: number, dMin: number, dMax: number, maxHalfAngleDeg = 30,
): AngleFit {
  const dx = size / n;
  const at = (x: number, z: number) => {
    const ix = ((Math.floor(x / dx) % n) + n) % n;
    const iz = ((Math.floor(z / dx) % n) + n) % n;
    return field[iz * n + ix];
  };
  const points: { d: number; z: number }[] = [];
  const slopes: number[] = [];
  for (const side of [1, -1]) {
    const ds: number[] = [];
    const zsList: number[] = [];
    for (let d = dMin; d <= dMax; d += dx) {
      const zMax = d * Math.tan((maxHalfAngleDeg * Math.PI) / 180);
      let best = -1;
      let bestZ = 0;
      for (let z = dx; z <= zMax; z += dx) {
        const v = at(xs - d, zs + side * z);
        if (v > best) {
          best = v;
          bestZ = z;
        }
      }
      ds.push(d);
      zsList.push(bestZ);
      points.push({ d, z: side * bestZ });
    }
    const m = ds.length;
    const mx = ds.reduce((a, b) => a + b, 0) / m;
    const mz = zsList.reduce((a, b) => a + b, 0) / m;
    let sxx = 0;
    let sxz = 0;
    for (let i = 0; i < m; i++) {
      sxx += (ds[i] - mx) ** 2;
      sxz += (ds[i] - mx) * (zsList[i] - mz);
    }
    slopes.push(sxz / sxx);
  }
  const a0 = (Math.atan(slopes[0]) * 180) / Math.PI;
  const a1 = (Math.atan(slopes[1]) * 180) / Math.PI;
  return { angleDeg: 0.5 * (a0 + a1), sides: [a0, a1], points };
}

/** Dominant wavelength along the track behind the source from mean zero-crossing spacing of η. */
export function centrelineWavelength(
  eta: (x: number) => number, xs: number, dMin: number, dMax: number, step: number,
): number {
  const crossings: number[] = [];
  let prev = eta(xs - dMin);
  for (let d = dMin + step; d <= dMax; d += step) {
    const v = eta(xs - d);
    if (prev * v < 0) crossings.push(d - step + (step * prev) / (prev - v));
    prev = v;
  }
  if (crossings.length < 3) return NaN;
  return (2 * (crossings[crossings.length - 1] - crossings[0])) / (crossings.length - 1);
}
