/**
 * CPU reference for vessel-foam transport (mirrors the GPU kernels in FoamSolver.ts).
 *
 * Periodic n×n grid of side L (cell centres at (i + ½)·dx), world-anchored: cell index = ⌊x/dx⌋ mod n.
 * One step of  ∂F/∂t + u·∇F = D∇²F − F/τ  is split as
 *   1. advection: semi-Lagrangian  F̂(x) = F(x − u Δt)  (bilinear), or
 *      MacCormack (Selle et al. 2008):  F̃ = F̂ + ½ (F − F̂_back),  F̂_back(x) = F̂(x + u Δt),
 *      limited to [min, max] of the four cells that the semi-Lagrangian step interpolated
 *      (falls back to F̂ where the corrected value leaves that range: no new extrema);
 *   2. explicit diffusion  F += D Δt ∇²F  (5-point; stable for D Δt / dx² ≤ ¼);
 *   3. decay  F *= exp(−Δt/τ).
 * Sources are added afterwards by the caller (FoamSolver does the same on the GPU).
 */
export type AdvectionScheme = 'semi-lagrangian' | 'maccormack';

export interface FoamGrid {
  n: number;
  size: number;
  data: Float64Array;
}

export function makeGrid(n: number, size: number): FoamGrid {
  return { n, size, data: new Float64Array(n * n) };
}

const wrap = (i: number, n: number) => ((i % n) + n) % n;

/** Periodic bilinear sample at continuous cell coordinates (cell centres at i + ½). */
export function bilinear(g: FoamGrid, cx: number, cz: number): number {
  const { n, data } = g;
  const qx = cx - 0.5;
  const qz = cz - 0.5;
  const x0 = Math.floor(qx);
  const z0 = Math.floor(qz);
  const fx = qx - x0;
  const fz = qz - z0;
  const a = data[wrap(z0, n) * n + wrap(x0, n)];
  const b = data[wrap(z0, n) * n + wrap(x0 + 1, n)];
  const c = data[wrap(z0 + 1, n) * n + wrap(x0, n)];
  const d = data[wrap(z0 + 1, n) * n + wrap(x0 + 1, n)];
  return (a * (1 - fx) + b * fx) * (1 - fz) + (c * (1 - fx) + d * fx) * fz;
}

/** Min and max of the four cells a bilinear sample at (cx, cz) reads. */
export function cornerRange(g: FoamGrid, cx: number, cz: number): [number, number] {
  const { n, data } = g;
  const x0 = Math.floor(cx - 0.5);
  const z0 = Math.floor(cz - 0.5);
  let lo = Infinity;
  let hi = -Infinity;
  for (const [ox, oz] of [[0, 0], [1, 0], [0, 1], [1, 1]]) {
    const v = data[wrap(z0 + oz, n) * n + wrap(x0 + ox, n)];
    lo = Math.min(lo, v);
    hi = Math.max(hi, v);
  }
  return [lo, hi];
}

/** Velocity (m/s) at world position (x, z). */
export type VelocityField = (x: number, z: number) => [number, number];

export interface StepParams {
  dt: number;
  scheme: AdvectionScheme;
  /** Diffusivity (m²/s); 0 = none. */
  diffusion?: number;
  /** Decay e-folding time (s); Infinity = none. */
  tau?: number;
  /** World x/z of cell (0,0)'s lower corner, modulo L (floating-origin offset). */
  originX?: number;
  originZ?: number;
}

export function step(g: FoamGrid, u: VelocityField, p: StepParams): FoamGrid {
  const { n, size } = g;
  const dx = size / n;
  const ox = p.originX ?? 0;
  const oz = p.originZ ?? 0;
  const out = makeGrid(n, size);
  const hat = makeGrid(n, size);
  // 1a. semi-Lagrangian predictor.
  for (let iz = 0; iz < n; iz++) {
    for (let ix = 0; ix < n; ix++) {
      const x = (ix + 0.5) * dx + ox;
      const z = (iz + 0.5) * dx + oz;
      const [vx, vz] = u(x, z);
      hat.data[iz * n + ix] = bilinear(g, (x - vx * p.dt - ox) / dx, (z - vz * p.dt - oz) / dx);
    }
  }
  if (p.scheme === 'semi-lagrangian') {
    out.data.set(hat.data);
  } else {
    // 1b. MacCormack corrector with the min/max limiter.
    for (let iz = 0; iz < n; iz++) {
      for (let ix = 0; ix < n; ix++) {
        const x = (ix + 0.5) * dx + ox;
        const z = (iz + 0.5) * dx + oz;
        const [vx, vz] = u(x, z);
        const back = bilinear(hat, (x + vx * p.dt - ox) / dx, (z + vz * p.dt - oz) / dx);
        const i = iz * n + ix;
        const corrected = hat.data[i] + 0.5 * (g.data[i] - back);
        const [lo, hi] = cornerRange(g, (x - vx * p.dt - ox) / dx, (z - vz * p.dt - oz) / dx);
        out.data[i] = corrected < lo || corrected > hi ? hat.data[i] : corrected;
      }
    }
  }
  // 2. explicit diffusion.
  const D = p.diffusion ?? 0;
  if (D > 0) {
    const k = (D * p.dt) / (dx * dx);
    const src = out.data.slice();
    for (let iz = 0; iz < n; iz++) {
      for (let ix = 0; ix < n; ix++) {
        const c = src[iz * n + ix];
        const lap = src[iz * n + wrap(ix - 1, n)] + src[iz * n + wrap(ix + 1, n)] + src[wrap(iz - 1, n) * n + ix] + src[wrap(iz + 1, n) * n + ix] - 4 * c;
        out.data[iz * n + ix] = c + k * lap;
      }
    }
  }
  // 3. decay.
  const tau = p.tau ?? Infinity;
  if (Number.isFinite(tau)) {
    const f = Math.exp(-p.dt / tau);
    for (let i = 0; i < out.data.length; i++) out.data[i] *= f;
  }
  return out;
}

export function total(g: FoamGrid): number {
  const dx = g.size / g.n;
  let s = 0;
  for (const v of g.data) s += v;
  return s * dx * dx;
}

/** Gaussian blob of peak `a` and standard deviation `sigma` (m) centred at (x0, z0), periodic. */
export function gaussian(g: FoamGrid, x0: number, z0: number, sigma: number, a = 1, ox = 0, oz = 0): void {
  const { n, size } = g;
  const dx = size / n;
  for (let iz = 0; iz < n; iz++) {
    for (let ix = 0; ix < n; ix++) {
      let rx = (ix + 0.5) * dx + ox - x0;
      let rz = (iz + 0.5) * dx + oz - z0;
      rx -= Math.round(rx / size) * size;
      rz -= Math.round(rz / size) * size;
      g.data[iz * n + ix] = a * Math.exp(-(rx * rx + rz * rz) / (2 * sigma * sigma));
    }
  }
}

/** Centroid and isotropic variance (m²) of the field (periodic-unwrapped around a guess). */
export function moments(g: FoamGrid, gx: number, gz: number): { x: number; z: number; variance: number; peak: number } {
  const { n, size } = g;
  const dx = size / n;
  let m = 0, sx = 0, sz = 0, peak = 0;
  for (let iz = 0; iz < n; iz++) {
    for (let ix = 0; ix < n; ix++) {
      const v = g.data[iz * n + ix];
      let rx = (ix + 0.5) * dx - gx;
      let rz = (iz + 0.5) * dx - gz;
      rx -= Math.round(rx / size) * size;
      rz -= Math.round(rz / size) * size;
      m += v;
      sx += v * rx;
      sz += v * rz;
      peak = Math.max(peak, v);
    }
  }
  const cx = sx / m;
  const cz = sz / m;
  let vv = 0;
  for (let iz = 0; iz < n; iz++) {
    for (let ix = 0; ix < n; ix++) {
      const v = g.data[iz * n + ix];
      let rx = (ix + 0.5) * dx - gx;
      let rz = (iz + 0.5) * dx - gz;
      rx -= Math.round(rx / size) * size;
      rz -= Math.round(rz / size) * size;
      vv += v * ((rx - cx) ** 2 + (rz - cz) ** 2);
    }
  }
  return { x: gx + cx, z: gz + cz, variance: vv / m / 2, peak };
}
