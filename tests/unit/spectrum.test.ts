import { describe, expect, it } from 'vitest';
import {
  DEFAULT_CASCADES,
  DEFAULT_SEA_STATE,
  analyticVariance,
  buildCascadeSpectrum,
  cascadeWeight,
  cos2s,
  defaultBands,
  dispersionDOmegaDk,
  dispersionOmega,
  donelanBanner,
  evolveSpectrumCpu,
  integrate,
  jonswapParams,
  summarizeSeaState,
  wavenumberFromOmega,
  type SeaState,
} from '../../src/ocean/Spectrum';
import { fft2d } from '../../src/ocean/ReferenceFFT';

describe('dispersion', () => {
  it('deep water: ω² = gk and group velocity = half phase speed', () => {
    for (const k of [0.01, 0.1, 1, 10]) {
      const w = dispersionOmega(k, 5000);
      expect(w * w).toBeCloseTo(9.81 * k, 6);
      expect(dispersionDOmegaDk(k, 5000)).toBeCloseTo(0.5 * (w / k), 6);
    }
  });
  it('shallow water limit: phase speed → sqrt(g d)', () => {
    const d = 2;
    const k = 0.001;
    expect(dispersionOmega(k, d) / k).toBeCloseTo(Math.sqrt(9.81 * d), 3);
  });
  it('dω/dk matches a finite difference at finite depth', () => {
    const d = 8;
    for (const k of [0.05, 0.3, 2]) {
      const h = 1e-6;
      const fd = (dispersionOmega(k + h, d) - dispersionOmega(k - h, d)) / (2 * h);
      expect(dispersionDOmegaDk(k, d)).toBeCloseTo(fd, 6);
    }
  });
  it('wavenumberFromOmega inverts the dispersion relation', () => {
    for (const d of [3, 30, 3000]) {
      const k = wavenumberFromOmega(1.3, d);
      expect(dispersionOmega(k, d)).toBeCloseTo(1.3, 9);
    }
  });
});

describe('directional spreading normalisation (∫D dθ = 1)', () => {
  it('Donelan–Banner', () => {
    for (const r of [0.6, 0.9, 1, 1.3, 2, 5]) {
      const v = integrate((t) => donelanBanner(r, 1, t), -Math.PI, Math.PI, 20000);
      expect(v).toBeCloseTo(1, 4);
    }
  });
  it('cos-2s', () => {
    for (const s of [1, 4, 16, 40]) {
      const v = integrate((t) => cos2s(t, s), -Math.PI, Math.PI, 20000);
      expect(v).toBeCloseTo(1, 4);
    }
  });
});

describe('cascade band windows', () => {
  it('weights sum to 1 for all k', () => {
    const bands = defaultBands(DEFAULT_CASCADES);
    for (let lk = -6; lk < 4.5; lk += 0.05) {
      const k = Math.exp(lk);
      let s = 0;
      for (let c = 0; c < DEFAULT_CASCADES.length; c++) s += cascadeWeight(c, k, bands);
      expect(s).toBeCloseTo(1, 12);
    }
  });
  it('each crossover lies inside both neighbours resolved ranges', () => {
    const bands = defaultBands(DEFAULT_CASCADES);
    bands.crossovers.forEach(([lo, hi], i) => {
      const nyq = (Math.PI * DEFAULT_CASCADES[i].n) / DEFAULT_CASCADES[i].size;
      const dkFine = (2 * Math.PI) / DEFAULT_CASCADES[i + 1].size;
      expect(hi).toBeLessThan(nyq);
      expect(lo).toBeGreaterThan(dkFine * 2);
    });
  });
});

describe('seeded amplitudes and realised statistics', () => {
  const state: SeaState = { ...DEFAULT_SEA_STATE, swellHeightM: 0 };

  it('JONSWAP parameters are physically plausible for 7 m/s, 60 km', () => {
    const p = jonswapParams(7, 60_000);
    const s = summarizeSeaState(state);
    expect(p.gamma).toBeGreaterThan(1);
    expect(p.gamma).toBeLessThan(7);
    expect(s.peakPeriodS).toBeGreaterThan(3);
    expect(s.peakPeriodS).toBeLessThan(7);
    // Hasselmann fetch law Hs ≈ 0.0016 U sqrt(F/g) gives ~0.88 m; allow broad band (γ differs).
    expect(s.hsWindSea).toBeGreaterThan(0.6);
    expect(s.hsWindSea).toBeLessThan(1.6);
  });

  it('deterministic for a seed, different for another seed', () => {
    const a = buildCascadeSpectrum(state, 1);
    const b = buildCascadeSpectrum(state, 1);
    const c = buildCascadeSpectrum({ ...state, seed: 99 }, 1);
    expect(a.h0).toEqual(b.h0);
    expect(a.h0).not.toEqual(c.h0);
  });

  it('expected cascade variance sums to the analytic m0 over the resolved band (within 6%)', () => {
    let sum = 0;
    for (let c = 0; c < DEFAULT_CASCADES.length; c++) sum += buildCascadeSpectrum(state, c).expectedVariance;
    const kMin = (2 * Math.PI) / DEFAULT_CASCADES[0].size;
    const last = DEFAULT_CASCADES[DEFAULT_CASCADES.length - 1];
    const kMax = (Math.PI * last.n) / last.size;
    const m0 = analyticVariance(state, kMin, kMax);
    expect(Math.abs(sum / m0 - 1)).toBeLessThan(0.06);
  });

  it('IFFT of h(k,t) is real (Hermitian symmetry) and realised variance matches expectation', () => {
    // Ensemble over seeds on the swell-carrying cascade 0 at N=256 is slow; use a reduced cascade.
    const cascades = [{ size: 256, n: 64 }];
    const bands = { crossovers: [] as Array<[number, number]> };
    let ratioSum = 0;
    const seeds = 24;
    let maxImag = 0;
    let maxReal = 0;
    for (let s = 0; s < seeds; s++) {
      const spec = buildCascadeSpectrum({ ...state, seed: 1000 + s, windSpeed10m: 5, fetchM: 20000 }, 0, cascades, bands);
      const h = evolveSpectrumCpu(spec, 12.345 + s);
      const eta = fft2d(h, 64, 1);
      let v = 0;
      for (let i = 0; i < 64 * 64; i++) {
        v += eta[2 * i] * eta[2 * i];
        maxImag = Math.max(maxImag, Math.abs(eta[2 * i + 1]));
        maxReal = Math.max(maxReal, Math.abs(eta[2 * i]));
      }
      ratioSum += v / (64 * 64) / spec.expectedVariance;
    }
    expect(maxImag / maxReal).toBeLessThan(1e-9);
    // Ensemble Hs within 10% (variance within ~20%) over 24 seeds.
    const hsRatio = Math.sqrt(ratioSum / seeds);
    expect(Math.abs(hsRatio - 1)).toBeLessThan(0.1);
  });
});
