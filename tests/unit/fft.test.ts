import { describe, expect, it } from 'vitest';
import { dft1d, dft2d, fft1d, fft2d, relativeRms } from '../../src/ocean/ReferenceFFT';
import { Random } from '../../src/core/Random';

function randomComplex(n: number, seed: number): Float64Array {
  const r = new Random(seed);
  const a = new Float64Array(2 * n);
  for (let i = 0; i < a.length; i++) a[i] = r.gaussian();
  return a;
}

describe('reference FFT (Stockham radix-2) vs direct DFT oracle', () => {
  for (const n of [2, 4, 8, 16, 32, 64]) {
    it(`1-D inverse and forward agree with DFT at N=${n}`, () => {
      const x = randomComplex(n, n);
      expect(relativeRms(fft1d(x, 1), dft1d(x, 1))).toBeLessThan(1e-12);
      expect(relativeRms(fft1d(x, -1), dft1d(x, -1))).toBeLessThan(1e-12);
    });
  }
  for (const n of [8, 16, 32]) {
    it(`2-D inverse agrees with DFT at N=${n}`, () => {
      const x = randomComplex(n * n, 100 + n);
      expect(relativeRms(fft2d(x, n, 1), dft2d(x, n, 1))).toBeLessThan(1e-12);
    });
  }
  it('forward then inverse returns N² × input (normalisation applied exactly once by caller)', () => {
    const n = 32;
    const x = randomComplex(n * n, 7);
    const y = fft2d(fft2d(x, n, -1), n, 1).map((v) => v / (n * n));
    expect(relativeRms(y, x)).toBeLessThan(1e-12);
  });
  it('rejects non power-of-two sizes', () => {
    expect(() => fft1d(new Float64Array(6), 1)).toThrow();
  });
});
