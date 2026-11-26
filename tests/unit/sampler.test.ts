import { describe, expect, it } from 'vitest';
import { WaterSampler } from '../../src/ocean/WaterSampler';
import { DEFAULT_SEA_STATE, buildCascadeSpectrum, evolveSpectrumCpu } from '../../src/ocean/Spectrum';
import { fft2d } from '../../src/ocean/ReferenceFFT';

const cascades = [{ size: 128, n: 32 }];
const bands = { crossovers: [] as Array<[number, number]> };
const state = { ...DEFAULT_SEA_STATE, swellHeightM: 0, windSpeed10m: 6, fetchM: 20000 };

describe('CPU water sampler', () => {
  const spec = buildCascadeSpectrum(state, 0, cascades, bands);

  it('with all modes, matches the FFT surface exactly at grid points', () => {
    const s = new WaterSampler();
    s.setSpectra([spec], 1e9);
    expect(s.capturedVarianceFraction).toBeCloseTo(1, 12);
    const t = 3.7;
    const eta = fft2d(evolveSpectrumCpu(spec, t), 32, 1);
    let maxErr = 0;
    let maxAbs = 0;
    for (const [x, z] of [[0, 0], [5, 7], [31, 2], [16, 16], [9, 30]]) {
      const ref = eta[2 * (z * 32 + x)];
      const got = s.heightAtUndisplaced((x * 128) / 32, (z * 128) / 32, t);
      maxErr = Math.max(maxErr, Math.abs(got - ref));
      maxAbs = Math.max(maxAbs, Math.abs(ref));
    }
    expect(maxErr / maxAbs).toBeLessThan(1e-6);
  });

  it('horizontal displacement matches FFT of i k̂ h', () => {
    const s = new WaterSampler();
    s.setSpectra([spec], 1e9);
    const t = 1.25;
    const h = evolveSpectrumCpu(spec, t);
    const dxSpec = new Float64Array(h.length);
    const dk = (2 * Math.PI) / 128;
    for (let z = 0; z < 32; z++) {
      for (let x = 0; x < 32; x++) {
        const kx = (x < 16 ? x : x - 32) * dk;
        const kz = (z < 16 ? z : z - 32) * dk;
        const k = Math.hypot(kx, kz);
        const i = 2 * (z * 32 + x);
        if (k === 0) continue;
        // i (kx/k) h
        dxSpec[i] = (-kx / k) * h[i + 1];
        dxSpec[i + 1] = (kx / k) * h[i];
      }
    }
    const dx = fft2d(dxSpec, 32, 1);
    const got = s.displacementAtUndisplaced((7 * 128) / 32, (11 * 128) / 32, t).dx;
    expect(got).toBeCloseTo(dx[2 * (11 * 32 + 7)], 8);
  });

  it('inverse choppy mapping converges (residual ≪ 1 cm) for default choppiness', () => {
    const s = new WaterSampler();
    s.setSpectra([spec], 512);
    s.choppiness = 0.9;
    let worst = 0;
    for (let i = 0; i < 50; i++) {
      const r = s.sample(i * 3.1, i * -1.7, 10 + i * 0.3);
      worst = Math.max(worst, r.residual);
    }
    expect(worst).toBeLessThan(0.01);
  });

  it('positive choppiness sharpens crests: Jacobian < 1 where η is maximal', () => {
    // Single dominant mode test: a crest has ∂Dx/∂x < 0 with the +i k̂ convention.
    const s = new WaterSampler();
    s.setSpectra([spec], 1);
    const t = 0;
    let best = -Infinity;
    let bx = 0;
    for (let x = 0; x < 128; x += 0.05) {
      const e = s.heightAtUndisplaced(x, 0, t);
      if (e > best) {
        best = e;
        bx = x;
      }
    }
    const h = 1e-3;
    const d1 = s.displacementAtUndisplaced(bx + h, 0, t).dx;
    const d0 = s.displacementAtUndisplaced(bx - h, 0, t).dx;
    const dDxdx = (d1 - d0) / (2 * h);
    expect(dDxdx).toBeLessThan(0);
  });

  it('top-M selection: report band and total capture (gate on the hull-relevant band)', () => {
    const s = new WaterSampler();
    const full = [0, 1].map((c) => buildCascadeSpectrum(DEFAULT_SEA_STATE, c));
    s.setSpectra(full, 768, 2.5);
    console.log(
      `sampler capture: band(k≤2.5) ${(100 * s.capturedBandFraction).toFixed(1)}%, total ${(100 * s.capturedVarianceFraction).toFixed(1)}%`,
    );
    // The CPU sampler is only the stale-sample fallback; the primary path is the GPU gather.
    expect(s.capturedBandFraction).toBeGreaterThan(0.55);
  });
});
