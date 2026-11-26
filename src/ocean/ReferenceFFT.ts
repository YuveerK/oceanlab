/**
 * CPU reference transforms (Float64). These are the oracles for the GPU FFT and the
 * CPU mirror used by the deterministic solver tests.
 *
 * Conventions (used identically on the GPU):
 *  - Complex data is interleaved [re0, im0, re1, im1, ...].
 *  - Natural frequency order: bin m in [0, N) represents signed index m < N/2 ? m : m - N.
 *  - Inverse transform:  x[n] = sum_m X[m] exp(+2πi m n / N)  (NO 1/N factor).
 *  - Forward transform:  X[m] = sum_n x[n] exp(-2πi m n / N)  (NO 1/N factor).
 *  The ocean spectrum amplitudes are defined as Fourier-series coefficients, so the
 *  inverse transform needs no normalisation. Forward-then-inverse needs exactly one
 *  1/N² factor, applied explicitly by the caller (local wake solver).
 */

export type Direction = 1 | -1; // +1 = inverse (exp(+i)), -1 = forward (exp(-i))

/** Direct O(N²) 1-D DFT, used only as a test oracle. */
export function dft1d(input: Float64Array, dir: Direction): Float64Array {
  const n = input.length / 2;
  const out = new Float64Array(2 * n);
  for (let m = 0; m < n; m++) {
    let re = 0;
    let im = 0;
    for (let j = 0; j < n; j++) {
      const a = (dir * 2 * Math.PI * m * j) / n;
      const c = Math.cos(a);
      const s = Math.sin(a);
      const xr = input[2 * j];
      const xi = input[2 * j + 1];
      re += xr * c - xi * s;
      im += xr * s + xi * c;
    }
    out[2 * m] = re;
    out[2 * m + 1] = im;
  }
  return out;
}

/** Direct O(N⁴) 2-D DFT oracle. Row-major [row z][col x]. */
export function dft2d(input: Float64Array, n: number, dir: Direction): Float64Array {
  const out = new Float64Array(2 * n * n);
  for (let mz = 0; mz < n; mz++) {
    for (let mx = 0; mx < n; mx++) {
      let re = 0;
      let im = 0;
      for (let z = 0; z < n; z++) {
        for (let x = 0; x < n; x++) {
          const a = (dir * 2 * Math.PI * (mx * x + mz * z)) / n;
          const c = Math.cos(a);
          const s = Math.sin(a);
          const i = 2 * (z * n + x);
          re += input[i] * c - input[i + 1] * s;
          im += input[i] * s + input[i + 1] * c;
        }
      }
      out[2 * (mz * n + mx)] = re;
      out[2 * (mz * n + mx) + 1] = im;
    }
  }
  return out;
}

/**
 * One radix-2 Stockham autosort stage. This mirrors the GPU kernel exactly:
 * for j in [0, N/2): k = j mod Ns; v0 = src[j]; v1 = src[j + N/2] * w(k);
 * dst[(j/Ns)*2Ns + k] = v0 + v1; dst[(j/Ns)*2Ns + k + Ns] = v0 - v1;
 * with w(k) = exp(dir * iπ k / Ns). Ns = 1, 2, 4, ... N/2. Output is naturally ordered.
 */
export function stockhamStage(
  src: Float64Array,
  dst: Float64Array,
  n: number,
  ns: number,
  dir: Direction,
  offset = 0,
  stride = 1,
): void {
  const half = n >> 1;
  for (let j = 0; j < half; j++) {
    const k = j % ns;
    const a = (dir * Math.PI * k) / ns;
    const wr = Math.cos(a);
    const wi = Math.sin(a);
    const i0 = 2 * (offset + j * stride);
    const i1 = 2 * (offset + (j + half) * stride);
    const v0r = src[i0];
    const v0i = src[i0 + 1];
    const xr = src[i1];
    const xi = src[i1 + 1];
    const v1r = xr * wr - xi * wi;
    const v1i = xr * wi + xi * wr;
    const outIdx = Math.floor(j / ns) * 2 * ns + k;
    const o0 = 2 * (offset + outIdx * stride);
    const o1 = 2 * (offset + (outIdx + ns) * stride);
    dst[o0] = v0r + v1r;
    dst[o0 + 1] = v0i + v1i;
    dst[o1] = v0r - v1r;
    dst[o1 + 1] = v0i - v1i;
  }
}

function assertPow2(n: number): number {
  const log2 = Math.round(Math.log2(n));
  if (1 << log2 !== n) throw new Error(`FFT size must be a power of two, got ${n}`);
  return log2;
}

/** In-place-semantics 1-D Stockham FFT (returns a new array). */
export function fft1d(input: Float64Array, dir: Direction): Float64Array {
  const n = input.length / 2;
  const stages = assertPow2(n);
  let a = Float64Array.from(input);
  let b = new Float64Array(a.length);
  for (let s = 0; s < stages; s++) {
    stockhamStage(a, b, n, 1 << s, dir);
    [a, b] = [b, a];
  }
  return a;
}

/** Separable 2-D Stockham FFT: rows (x) then columns (z). Row-major [z][x]. */
export function fft2d(input: Float64Array, n: number, dir: Direction): Float64Array {
  const stages = assertPow2(n);
  let a = Float64Array.from(input);
  let b = new Float64Array(a.length);
  for (let s = 0; s < stages; s++) {
    for (let row = 0; row < n; row++) stockhamStage(a, b, n, 1 << s, dir, row * n, 1);
    [a, b] = [b, a];
  }
  for (let s = 0; s < stages; s++) {
    for (let col = 0; col < n; col++) stockhamStage(a, b, n, 1 << s, dir, col, n);
    [a, b] = [b, a];
  }
  return a;
}

/** Signed frequency index for natural ordering. */
export function signedIndex(m: number, n: number): number {
  return m < n / 2 ? m : m - n;
}

/** Relative RMS error between two complex arrays (|a-b|_2 / max(|b|_2, tiny)). */
export function relativeRms(a: ArrayLike<number>, b: ArrayLike<number>): number {
  let num = 0;
  let den = 0;
  for (let i = 0; i < b.length; i++) {
    const d = a[i] - b[i];
    num += d * d;
    den += b[i] * b[i];
  }
  return Math.sqrt(num / Math.max(den, 1e-300));
}
