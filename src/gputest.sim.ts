import type { WebGPURenderer } from 'three/webgpu';
import type { GpuTestResult } from './gputest';
import { WaveCascades } from './ocean/WaveCascades';
import { DEFAULT_SEA_STATE, OMEGA_QUANTUM } from './ocean/Spectrum';
import { fft2d, relativeRms, signedIndex } from './ocean/ReferenceFFT';

/**
 * CPU double-precision mirror of the packed spectral fields (see WaveCascades header).
 * Phase uses the exact quantised ω = m·Q so it matches the GPU's integer phase arithmetic.
 */
function cpuPackedFields(h0: Float32Array, omega: Float32Array, n: number, size: number, t: number): Float64Array[] {
  const nn = n * n;
  const fields = Array.from({ length: WaveCascades.FIELDS }, () => new Float64Array(2 * nn));
  const dk = (2 * Math.PI) / size;
  for (let z = 0; z < n; z++) {
    for (let x = 0; x < n; x++) {
      const i = z * n + x;
      const kx = signedIndex(x, n) * dk;
      const kz = signedIndex(z, n) * dk;
      const k = Math.hypot(kx, kz);
      const ik = k > 0 ? 1 / k : 0;
      const m = Math.round(omega[i] / OMEGA_QUANTUM);
      const w = m * OMEGA_QUANTUM;
      const ph = w * t;
      const c = Math.cos(ph);
      const s = Math.sin(ph);
      const [ar, ai, br, bi] = [h0[4 * i], h0[4 * i + 1], h0[4 * i + 2], h0[4 * i + 3]];
      const pr = ar * c + ai * s;
      const pi = ai * c - ar * s;
      const qr = br * c - bi * s;
      const qi = bi * c + br * s;
      const hr = pr + qr;
      const hi = pi + qi;
      const gr = pr - qr;
      const gi = pi - qi;
      // i·h = (−hi, hr)
      const set = (f: number, re: number, im: number) => {
        fields[f][2 * i] = re;
        fields[f][2 * i + 1] = im;
      };
      set(0, -hi * kx * ik - hr * kz * ik, hr * kx * ik - hi * kz * ik);
      const dxz = -kx * kz * ik;
      set(1, hr - hi * dxz, hi + hr * dxz);
      set(2, -hi * kx - hr * kz, hr * kx - hi * kz);
      set(3, -hr * kx * kx * ik + hi * kz * kz * ik, -hi * kx * kx * ik - hr * kz * kz * ik);
      const ux = w * kx * ik;
      const uz = w * kz * ik;
      set(4, gr * ux - gi * uz, gi * ux + gr * uz);
      set(5, gi * w, -gr * w);
    }
  }
  return fields.map((f) => fft2d(f, n, 1));
}

async function cascadeParity(renderer: WebGPURenderer, report: (r: GpuTestResult) => void): Promise<void> {
  const cascades = new WaveCascades(renderer, DEFAULT_SEA_STATE);
  const names = ['D', 'η+iDxz', '∇η', 'Dxx+iDzz', 'u', 'ηt'];
  for (const t of [0.25, 3000.3]) {
    cascades.update(t, 1 / 60);
    const buf = new Float32Array(await renderer.getArrayBufferAsync(cascades.debugSpatialBuffer.value));
    const n = cascades.n;
    const nn = n * n;
    let worst = 0;
    let worstName = '';
    cascades.spectra.forEach((spec, c) => {
      const ref = cpuPackedFields(spec.h0, spec.omega, n, spec.config.size, t);
      ref.forEach((r, f) => {
        const off = 2 * nn * (c * WaveCascades.FIELDS + f);
        const err = relativeRms(buf.subarray(off, off + 2 * nn), r);
        if (err > worst) {
          worst = err;
          worstName = `cascade ${c} field ${names[f]}`;
        }
      });
    });
    const tol = 2e-4;
    report({
      name: `Ocean cascades GPU vs CPU (t=${t} s, ${cascades.spectra.length}×6 fields)`,
      status: worst <= tol ? 'pass' : 'fail',
      detail: `worst relative RMS ${worst.toExponential(3)} (${worstName}); tolerance ${tol}`,
      value: worst,
    });
  }
  cascades.dispose();
}

/** Simulation-level GPU vs CPU comparisons. */
export async function runSimulationGpuTests(renderer: WebGPURenderer, report: (r: GpuTestResult) => void): Promise<void> {
  await cascadeParity(renderer, report);
}
