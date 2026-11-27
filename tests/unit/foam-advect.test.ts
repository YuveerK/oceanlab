import { describe, expect, it } from 'vitest';
import { gaussian, makeGrid, moments, step, total, type AdvectionScheme } from '../../src/foam/FoamAdvect';

/**
 * Numerical foam-transport tests (improvement-v2 §3E) on the CPU reference that mirrors the GPU
 * kernels. 64×64 cells of 0.25 m (16 m periodic patch), dt = 1/60 s unless stated.
 */
const N = 64;
const L = 16;
const DT = 1 / 60;
const schemes: AdvectionScheme[] = ['semi-lagrangian', 'maccormack'];

function blob(sigma = 0.8): ReturnType<typeof makeGrid> {
  const g = makeGrid(N, L);
  gaussian(g, 8, 8, sigma);
  return g;
}

describe('foam transport (CPU reference)', () => {
  it.each(schemes)('%s keeps concentrations within the initial bounds [0, 1]', (scheme) => {
    let g = makeGrid(N, L);
    // A sharp-edged square (worst case for overshoot).
    for (let iz = 24; iz < 40; iz++) for (let ix = 24; ix < 40; ix++) g.data[iz * N + ix] = 1;
    for (let k = 0; k < 120; k++) g = step(g, () => [1.3, -0.7], { dt: DT, scheme });
    let lo = Infinity, hi = -Infinity;
    for (const v of g.data) { lo = Math.min(lo, v); hi = Math.max(hi, v); }
    expect(lo).toBeGreaterThanOrEqual(-1e-12);
    expect(hi).toBeLessThanOrEqual(1 + 1e-12);
  });

  it('translates under uniform velocity to the analytic position; MacCormack diffuses less', () => {
    const res: Record<string, { err: number; peak: number; spread: number }> = {};
    for (const scheme of schemes) {
      let g = blob();
      // 3 s at (1.5, 0.75) m/s, non-integer cell shift per step.
      for (let k = 0; k < 180; k++) g = step(g, () => [1.5, 0.75], { dt: DT, scheme });
      const m = moments(g, 12.5, 10.25);
      res[scheme] = { err: Math.hypot(m.x - 12.5, m.z - 10.25), peak: m.peak, spread: m.variance - 0.64 };
    }
    for (const scheme of schemes) expect(res[scheme].err).toBeLessThan(0.05);
    // Numerical diffusion: variance growth (m²) and peak loss, lower for MacCormack.
    expect(res.maccormack.spread).toBeLessThan(res['semi-lagrangian'].spread * 0.5);
    expect(res.maccormack.peak).toBeGreaterThan(res['semi-lagrangian'].peak);
    console.log('translation 3 s:', JSON.stringify(res));
  });

  it.each(schemes)('%s rotates a blob around a solid-body vortex by the analytic angle', (scheme) => {
    let g = makeGrid(N, L);
    gaussian(g, 11, 8, 0.7);
    const omega = 0.5; // rad/s about (8, 8)
    const field = (x: number, z: number): [number, number] => [-omega * (z - 8), omega * (x - 8)];
    const T = Math.PI / omega / 2; // quarter turn
    const steps = Math.round(T / DT);
    for (let k = 0; k < steps; k++) g = step(g, field, { dt: DT, scheme });
    const m = moments(g, 8, 11);
    expect(Math.hypot(m.x - 8, m.z - 11)).toBeLessThan(0.12);
  });

  it('decays against the analytic exponential exp(−t/τ)', () => {
    let g = blob();
    const m0 = total(g);
    for (let k = 0; k < 120; k++) g = step(g, () => [0, 0], { dt: DT, scheme: 'maccormack', tau: 1.5 });
    expect(total(g) / m0).toBeCloseTo(Math.exp(-2 / 1.5), 6);
  });

  it('diffuses a Gaussian as σ²(t) = σ0² + 2Dt', () => {
    let g = blob(0.6);
    const D = 0.05;
    for (let k = 0; k < 180; k++) g = step(g, () => [0, 0], { dt: DT, scheme: 'semi-lagrangian', diffusion: D });
    const m = moments(g, 8, 8);
    expect(m.variance).toBeCloseTo(0.36 + 2 * D * 3, 2);
  });

  it.each(schemes)('%s mass error with sources and sinks disabled (uniform flow) is small', (scheme) => {
    let g = blob();
    const m0 = total(g);
    for (let k = 0; k < 300; k++) g = step(g, () => [0.9, -1.1], { dt: DT, scheme });
    const err = Math.abs(total(g) - m0) / m0;
    // Bilinear semi-Lagrangian conserves mass exactly for uniform flow on a periodic grid;
    // the limited MacCormack corrector does not, but stays within 1 %.
    expect(err).toBeLessThan(scheme === 'semi-lagrangian' ? 1e-9 : 0.01);
  });

  it('is continuous in world space across a floating-origin shift of whole cells', () => {
    // World-anchored ring: shifting the scene origin by k·dx relabels cells, it does not move foam.
    let a = makeGrid(N, L);
    let b = makeGrid(N, L);
    const shift = 3 * (L / N); // origin moved by 3 cells
    gaussian(a, 8, 8, 0.8, 1, 0, 0);
    gaussian(b, 8, 8, 0.8, 1, shift, -shift);
    const field = (_x: number, z: number): [number, number] => [0.6 + 0.1 * Math.sin(z), -0.4];
    for (let k = 0; k < 60; k++) {
      a = step(a, field, { dt: DT, scheme: 'maccormack' });
      b = step(b, field, { dt: DT, scheme: 'maccormack', originX: shift, originZ: -shift });
    }
    // Same world point → same value: cell (ix, iz) of `a` equals cell (ix − 3, iz + 3) of `b`.
    let maxDiff = 0;
    for (let iz = 0; iz < N; iz++) {
      for (let ix = 0; ix < N; ix++) {
        const va = a.data[iz * N + ix];
        const vb = b.data[((iz + 3) % N) * N + ((ix - 3 + N) % N)];
        maxDiff = Math.max(maxDiff, Math.abs(va - vb));
      }
    }
    expect(maxDiff).toBeLessThan(1e-12);
  });
});
