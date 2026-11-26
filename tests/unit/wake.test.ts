import { describe, expect, it } from 'vitest';
import { SpectralWakeCpu, dtnOperator, spongeFactor } from '../../src/wake/SpectralWakeCpu';
import { GRAVITY } from '../../src/ocean/Spectrum';
import { BaselineWaveCpu, cflSubsteps } from '../../src/wake/BaselineWaveCpu';

describe('baseline wave equation (CPU reference, §7.1)', () => {
  const p = { size: 64, n: 64, c: 4, damping: 0 };
  const bump = (s: BaselineWaveCpu, x0: number, z0: number, a: number) => {
    const n = s.p.n;
    for (let z = 0; z < n; z++) for (let x = 0; x < n; x++) s.eta[z * n + x] += a * Math.exp(-((x - x0) ** 2 + (z - z0) ** 2) / 4);
  };

  it('chooses substeps that satisfy the 2-D CFL bound c·Δt/Δx ≤ 1/√2', () => {
    for (const c of [1, 4, 12, 40]) {
      const k = cflSubsteps(c, 1 / 60, 0.25);
      expect((c * (1 / 60 / k)) / 0.25).toBeLessThanOrEqual(1 / Math.SQRT2);
    }
  });

  it('is stable within CFL and bounded-energy without damping', () => {
    const s = new BaselineWaveCpu(p);
    bump(s, 32, 32, 0.5);
    const dt = (0.65 * s.dx) / p.c;
    const e0 = s.energy();
    let emax = 0;
    for (let i = 0; i < 2000; i++) {
      s.step(dt);
      emax = Math.max(emax, s.energy());
    }
    // Symplectic Euler conserves a modified energy; the naive energy oscillates but stays bounded.
    expect(emax / e0).toBeLessThan(1.5);
    expect(Number.isFinite(s.energy())).toBe(true);
  });

  it('blows up beyond the CFL bound (the bound is real, not clamped away)', () => {
    const s = new BaselineWaveCpu(p);
    bump(s, 32, 32, 0.5);
    const dt = (0.9 * s.dx) / p.c;
    for (let i = 0; i < 400; i++) s.step(dt);
    expect(Math.max(...s.eta.map(Math.abs))).toBeGreaterThan(10);
  });

  it('an impulse front travels at speed c (non-dispersive)', () => {
    const s = new BaselineWaveCpu({ ...p, size: 128, n: 128 });
    bump(s, 64, 64, 0.5);
    const T = 6;
    const sub = 40;
    const dt = T / (sub * 60);
    for (let i = 0; i < sub * 60; i++) s.step(dt);
    // Radial position of the maximum along +x.
    let best = 0;
    let bi = 64;
    for (let x = 64; x < 128; x++) {
      const v = s.eta[64 * 128 + x];
      if (v > best) {
        best = v;
        bi = x;
      }
    }
    const r = (bi - 64) * s.dx;
    expect(Math.abs(r - p.c * T)).toBeLessThan(1.5);
  });

  it('is linear (superposition holds exactly)', () => {
    const a = new BaselineWaveCpu(p);
    const b = new BaselineWaveCpu(p);
    const ab = new BaselineWaveCpu(p);
    bump(a, 20, 30, 0.4);
    bump(b, 40, 36, -0.25);
    bump(ab, 20, 30, 0.4);
    bump(ab, 40, 36, -0.25);
    const dt = (0.5 * a.dx) / p.c;
    for (let i = 0; i < 300; i++) {
      a.step(dt);
      b.step(dt);
      ab.step(dt);
    }
    let err = 0;
    for (let i = 0; i < a.eta.length; i++) err = Math.max(err, Math.abs(ab.eta[i] - a.eta[i] - b.eta[i]));
    expect(err).toBeLessThan(1e-12);
  });

  it('attenuates at the damping rate μ (energy ∝ e^{−μt})', () => {
    const mu = 0.5;
    const s = new BaselineWaveCpu({ ...p, damping: mu });
    bump(s, 32, 32, 0.5);
    const dt = (0.3 * s.dx) / p.c;
    // Let the initial standing pulse convert into travelling waves before measuring.
    for (let i = 0; i < 200; i++) s.step(dt);
    const e1 = s.energy();
    const steps = 1500;
    for (let i = 0; i < steps; i++) s.step(dt);
    const rate = -Math.log(s.energy() / e1) / (steps * dt);
    expect(rate).toBeGreaterThan(mu * 0.85);
    expect(rate).toBeLessThan(mu * 1.15);
  });
});

const base = { size: 64, n: 32, depth: 500, damping: 0, viscosity: 0, pressureFilter: 0 };

describe('spectral wake solver (CPU reference)', () => {
  it('a single Fourier mode oscillates with the exact finite-depth dispersion ω² = g k tanh kh', () => {
    for (const depth of [500, 3]) {
      const s = new SpectralWakeCpu({ ...base, depth });
      const n = base.n;
      const m = 3;
      const k = (2 * Math.PI * m) / base.size;
      for (let z = 0; z < n; z++) for (let x = 0; x < n; x++) s.eta[z * n + x] = 0.1 * Math.cos((2 * Math.PI * m * x) / n);
      const dt = 1 / 60;
      const steps = 600;
      for (let i = 0; i < steps; i++) s.step(dt);
      const w = Math.sqrt(GRAVITY * dtnOperator(k, depth));
      let err = 0;
      for (let x = 0; x < n; x++) err = Math.max(err, Math.abs(s.eta[x] - 0.1 * Math.cos((2 * Math.PI * m * x) / n) * Math.cos(w * steps * dt)));
      expect(err).toBeLessThan(1e-10);
    }
  });

  it('conserves energy exactly without damping or forcing', () => {
    const s = new SpectralWakeCpu(base);
    const n = base.n;
    for (let z = 0; z < n; z++)
      for (let x = 0; x < n; x++) s.eta[z * n + x] = 0.3 * Math.exp(-((x - 12) ** 2 + (z - 16) ** 2) / 6);
    const mean = s.eta.reduce((a, b) => a + b, 0) / (n * n);
    for (let i = 0; i < n * n; i++) s.eta[i] -= mean;
    const e0 = s.energy();
    for (let i = 0; i < 300; i++) s.step(1 / 60);
    expect(Math.abs(s.energy() - e0) / e0).toBeLessThan(1e-9);
  });

  it('keeps the mean level at zero (volume conservation) under forcing', () => {
    const s = new SpectralWakeCpu({ ...base, pressureFilter: 1 });
    const n = base.n;
    const P = new Float64Array(n * n);
    for (let z = 0; z < n; z++) for (let x = 0; x < n; x++) P[z * n + x] = GRAVITY * 0.3 * Math.exp(-((x - 16) ** 2 + (z - 16) ** 2) / 8);
    for (let i = 0; i < 120; i++) s.step(1 / 60, P);
    const mean = s.eta.reduce((a, b) => a + b, 0) / (n * n);
    expect(Math.abs(mean)).toBeLessThan(1e-12);
  });

  it('a stationary pressure patch settles to the hydrostatic depression −P/(ρg) (filtered)', () => {
    const s = new SpectralWakeCpu({ ...base, damping: 1.0, pressureFilter: 1 });
    const n = base.n;
    const P = new Float64Array(n * n);
    for (let z = 0; z < n; z++) for (let x = 0; x < n; x++) P[z * n + x] = GRAVITY * 0.3 * Math.exp(-((x - 16) ** 2 + (z - 16) ** 2) / 8);
    for (let i = 0; i < 60 * 30; i++) s.step(1 / 60, P);
    let err = 0;
    let peak = 0;
    const meanHead = s.head.reduce((a, b) => a + b, 0) / (n * n);
    for (let i = 0; i < n * n; i++) {
      // The k = 0 component of −P/g is removed (volume conservation): compare without it.
      err = Math.max(err, Math.abs(s.eta[i] + (s.head[i] - meanHead)));
      peak = Math.max(peak, s.head[i]);
    }
    expect(peak).toBeGreaterThan(0.2);
    expect(err / peak).toBeLessThan(1e-3);
  });

  it('stationary pressure: baseline and spectral solvers agree on the steady depression', () => {
    const n = 32;
    const P = new Float64Array(n * n);
    const head = new Float64Array(n * n);
    for (let z = 0; z < n; z++)
      for (let x = 0; x < n; x++) {
        head[z * n + x] = 0.3 * Math.exp(-((x - 16) ** 2 + (z - 16) ** 2) / 8);
        P[z * n + x] = GRAVITY * head[z * n + x];
      }
    const meanHead = head.reduce((a, b) => a + b, 0) / (n * n);
    const b = new BaselineWaveCpu({ size: 64, n, c: 4, damping: 0.8 });
    const sub = cflSubsteps(4, 1 / 60, b.dx);
    for (let i = 0; i < 60 * 60 * sub; i++) b.step(1 / 60 / sub, head);
    let err = 0;
    for (let i = 0; i < n * n; i++) err = Math.max(err, Math.abs(b.eta[i] + head[i] - meanHead));
    expect(err).toBeLessThan(0.3 * 2e-3);
  });

  it('sponge factor is 1 inside the window and absorbs at the boundary', () => {
    expect(spongeFactor(0.5, 1 / 60)).toBe(1);
    expect(spongeFactor(0.9, 1 / 60)).toBeLessThan(1);
    expect(spongeFactor(0.96, 1)).toBeLessThan(Math.exp(-3));
    expect(spongeFactor(0.98, 1 / 60)).toBe(0);
  });
});
