import type { WebGPURenderer } from 'three/webgpu';
import type { GpuTestResult } from './gputest';
import { WaveCascades } from './ocean/WaveCascades';
import { DEFAULT_SEA_STATE, OMEGA_QUANTUM } from './ocean/Spectrum';
import { fft2d, relativeRms, signedIndex } from './ocean/ReferenceFFT';
import { DEFAULT_WAKE, WakeSolver } from './wake/WakeSolver';
import { SpectralWakeCpu, spongeFactor } from './wake/SpectralWakeCpu';
import { BaselineWaveCpu, cflSubsteps } from './wake/BaselineWaveCpu';
import { centrelineWavelength, fitWakeAngle, rabaudMoisyAngle, wakeEnvelope, type AngleFit } from './wake/KelvinAnalysis';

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

async function wakeParity(renderer: WebGPURenderer, report: (r: GpuTestResult) => void): Promise<void> {
  const n = 64;
  const size = 64;
  const opts = { ...DEFAULT_WAKE, n, size, depth: 4, damping: 0.05, viscosity: 0.01, pressureFilter: 1.0 };
  const gpu = new WakeSolver(renderer, opts);
  const cpu = new SpectralWakeCpu(opts);
  const center = { x: 30, z: 36 };
  gpu.uCenter.value.set(center.x, center.z);
  gpu.clear();
  const dt = 1 / 60;
  const imp = { x: 20.5, z: 30.5, a: 0.3, s: 2 };
  const nn = n * n;
  const dx = size / n;
  const sponge = new Float64Array(nn);
  const P = new Float64Array(nn);
  for (let z = 0; z < n; z++) {
    for (let x = 0; x < n; x++) {
      const px = (x + 0.5) * dx;
      const pz = (z + 0.5) * dx;
      let rx = px - center.x;
      let rz = pz - center.z;
      rx -= Math.round(rx / size) * size;
      rz -= Math.round(rz / size) * size;
      sponge[z * n + x] = spongeFactor(Math.max(Math.abs(rx), Math.abs(rz)) / (size / 2), dt, opts.spongeInner, opts.spongeRate);
      const wx = center.x + rx - imp.x;
      const wz = center.z + rz - imp.z;
      P[z * n + x] = 9.81 * imp.a * Math.exp(-(wx * wx + wz * wz) / (2 * imp.s * imp.s));
    }
  }
  const steps = 120;
  for (let i = 0; i < steps; i++) {
    const on = i < 20;
    gpu.impulses[0].set(imp.x, imp.z, on ? imp.a : 0, imp.s);
    gpu.step(dt);
    cpu.step(dt, on ? P : null, sponge);
  }
  const buf = new Float32Array(await renderer.getArrayBufferAsync(gpu.debugState.value));
  const ref = new Float64Array(2 * nn);
  for (let i = 0; i < nn; i++) {
    ref[2 * i] = cpu.eta[i];
    ref[2 * i + 1] = cpu.phi[i];
  }
  const err = relativeRms(buf, ref);
  const tol = 1e-3;
  report({
    name: `Wake solver GPU vs CPU (${n}², ${steps} steps, impulse + sponge, h = ${opts.depth} m)`,
    status: err <= tol && Number.isFinite(err) ? 'pass' : 'fail',
    detail: `relative RMS (η, φ) ${err.toExponential(3)}; tolerance ${tol}`,
    value: err,
  });
  gpu.dispose();
}

async function baselineParity(renderer: WebGPURenderer, report: (r: GpuTestResult) => void): Promise<void> {
  const n = 64;
  const size = 64;
  const gpu = new WakeSolver(renderer, { ...DEFAULT_WAKE, n, size });
  gpu.setMode('baseline');
  gpu.uWaveSpeed.value = 6;
  gpu.uWaveDamping.value = 0.2;
  const cpu = new BaselineWaveCpu({ size, n, c: 6, damping: 0.2 });
  const center = { x: 30, z: 36 };
  gpu.uCenter.value.set(center.x, center.z);
  gpu.clear();
  const dt = 1 / 60;
  const k = cflSubsteps(6, dt, size / n);
  const imp = { x: 20.5, z: 30.5, a: 0.3, s: 2 };
  const nn = n * n;
  const dx = size / n;
  const sponge = new Float64Array(nn);
  const head = new Float64Array(nn);
  for (let z = 0; z < n; z++) {
    for (let x = 0; x < n; x++) {
      let rx = (x + 0.5) * dx - center.x;
      let rz = (z + 0.5) * dx - center.z;
      rx -= Math.round(rx / size) * size;
      rz -= Math.round(rz / size) * size;
      sponge[z * n + x] = spongeFactor(Math.max(Math.abs(rx), Math.abs(rz)) / (size / 2), dt / k);
      const wx = center.x + rx - imp.x;
      const wz = center.z + rz - imp.z;
      head[z * n + x] = imp.a * Math.exp(-(wx * wx + wz * wz) / (2 * imp.s * imp.s));
    }
  }
  const steps = 120;
  for (let i = 0; i < steps; i++) {
    const on = i < 20;
    gpu.impulses[0].set(imp.x, imp.z, on ? imp.a : 0, imp.s);
    gpu.step(dt);
    for (let s = 0; s < k; s++) cpu.step(dt / k, on ? head : null, sponge);
  }
  const buf = new Float32Array(await renderer.getArrayBufferAsync(gpu.debugState.value));
  const ref = new Float64Array(2 * nn);
  for (let i = 0; i < nn; i++) {
    ref[2 * i] = cpu.eta[i];
    ref[2 * i + 1] = cpu.vel[i];
  }
  const err = relativeRms(buf, ref);
  const tol = 1e-3;
  report({
    name: `Baseline wave equation GPU vs CPU (${n}², ${steps}×${k} substeps, c = 6 m/s)`,
    status: err <= tol && Number.isFinite(err) ? 'pass' : 'fail',
    detail: `relative RMS (η, v) ${err.toExponential(3)}; tolerance ${tol}`,
    value: err,
  });
  gpu.dispose();
}

/**
 * The non-dispersive baseline cannot form a Kelvin wake: a source faster than c makes a Mach cone
 * with half-angle asin(c/U) (shown for contrast with the dispersive solver).
 */
async function baselineMachCone(renderer: WebGPURenderer, report: (r: GpuTestResult) => void): Promise<void> {
  const solver = new WakeSolver(renderer, DEFAULT_WAKE);
  solver.setMode('baseline');
  const c = 4;
  const U = 8;
  solver.uWaveSpeed.value = c;
  solver.uWaveDamping.value = 0;
  solver.clear();
  const dt = 1 / 60;
  const steps = Math.round(25 / dt);
  let xs = 0;
  for (let i = 0; i < steps; i++) {
    xs = U * i * dt;
    solver.uCenter.value.set(xs - 45, 0);
    solver.impulses[0].set(xs, 0, 0.05, 1.2);
    solver.step(dt);
    if (i % 600 === 599) await renderer.getArrayBufferAsync(solver.debugState.value);
  }
  const state = new Float32Array(await renderer.getArrayBufferAsync(solver.debugState.value));
  const n = solver.n;
  const absEta = new Float64Array(n * n);
  for (let i = 0; i < n * n; i++) absEta[i] = Math.abs(state[2 * i]);
  const fit = fitWakeAngle(absEta, n, solver.size, xs, 0, 20, 120, 45);
  const expected = (Math.asin(c / U) * 180) / Math.PI;
  report({
    name: `Baseline (non-dispersive) Mach cone, c=${c} m/s, U=${U} m/s`,
    status: Math.abs(fit.angleDeg - expected) <= 3 ? 'pass' : 'fail',
    detail: `measured ${fit.angleDeg.toFixed(2)}° vs asin(c/U) = ${expected.toFixed(2)}° (no Kelvin pattern possible)`,
    value: fit.angleDeg,
  });
  solver.dispose();
}

/**
 * R7 experiment: axisymmetric Gaussian pressure P ∝ exp(−2π² r²/L²) moving at U = Fr √(gL) over
 * deep water; angle from the envelope maxima, compared with R7 Eq. (3). Tolerance is loose
 * (±max(2°, 20%)) because R7's own simulations scatter around Eq. (3) and finite-time transients
 * and grid resolution (dx = 0.5 m, L = 8 m) bias the fit.
 */
async function kelvinExperiment(renderer: WebGPURenderer, report: (r: GpuTestResult) => void): Promise<void> {
  const L = 8;
  const sigma = L / (2 * Math.PI);
  const opts = { ...DEFAULT_WAKE, depth: 1000, damping: 0, viscosity: 0, pressureFilter: 0 };
  const gallery = document.getElementById('gallery');
  for (const fr of [0.5, 1, 2]) {
    const solver = new WakeSolver(renderer, opts);
    solver.clear();
    const U = fr * Math.sqrt(9.81 * L);
    const dt = 1 / 60;
    const T = Math.max(40, 170 / U);
    const steps = Math.round(T / dt);
    let xs = 0;
    for (let i = 0; i < steps; i++) {
      xs = U * i * dt;
      solver.uCenter.value.set(xs - 45, 0);
      solver.impulses[0].set(xs, 0, 0.05, sigma);
      solver.step(dt);
      if (i % 600 === 599) await renderer.getArrayBufferAsync(solver.debugState.value);
    }
    const state = new Float32Array(await renderer.getArrayBufferAsync(solver.debugState.value));
    const n = solver.n;
    const env = wakeEnvelope(state, n, solver.size, opts.depth);
    const dMax = Math.min(140, 0.8 * U * T);
    const fit = fitWakeAngle(env, n, solver.size, xs, 0, 3 * L, dMax);
    const expected = (rabaudMoisyAngle(fr) * 180) / Math.PI;
    const tol = Math.max(2, 0.2 * expected);
    let extra = '';
    if (fr === 0.5) {
      const dx = solver.size / n;
      const eta = (x: number) => {
        const ix = ((Math.floor(x / dx) % n) + n) % n;
        return state[2 * ix];
      };
      const lam = centrelineWavelength(eta, xs, 2 * L, 6 * L, dx / 2);
      extra = `; centreline wavelength ${lam.toFixed(2)} m vs λg = 2πU²/g = ${((2 * Math.PI * U * U) / 9.81).toFixed(2)} m`;
    }
    report({
      name: `Kelvin/Mach wake angle Fr=${fr} (L=${L} m, U=${U.toFixed(2)} m/s)`,
      status: Math.abs(fit.angleDeg - expected) <= tol ? 'pass' : 'fail',
      detail: `measured ${fit.angleDeg.toFixed(2)}° (sides ${fit.sides.map((a) => a.toFixed(1)).join('/')}) vs R7 Eq.3 ${expected.toFixed(2)}° ± ${tol.toFixed(1)}°${extra}`,
      value: fit.angleDeg,
    });
    if (gallery) gallery.appendChild(renderWakeImage(state, env, n, solver.size, xs, fit, fr, expected));
    solver.dispose();
  }
}

function renderWakeImage(
  state: Float32Array, env: Float64Array, n: number, size: number, xs: number, fit: AngleFit, fr: number, expected: number,
): HTMLElement {
  const W = 400;
  const H = 240;
  const metres = 160;
  const scale = W / metres;
  const fig = document.createElement('figure');
  fig.className = 'wake';
  const cv = document.createElement('canvas');
  cv.width = W;
  cv.height = 2 * H;
  const ctx = cv.getContext('2d')!;
  const img = ctx.createImageData(W, 2 * H);
  const dx = size / n;
  let maxE = 0;
  for (const v of env) maxE = Math.max(maxE, v);
  for (let py = 0; py < 2 * H; py++) {
    const half = py < H ? 0 : 1;
    const zz = ((py % H) - H / 2) / scale;
    for (let px = 0; px < W; px++) {
      const x = xs + 10 - px / scale;
      const ix = ((Math.floor(x / dx) % n) + n) % n;
      const iz = ((Math.floor(zz / dx) % n) + n) % n;
      const i = iz * n + ix;
      const o = 4 * (py * W + px);
      if (half === 0) {
        const v = Math.max(-1, Math.min(1, state[2 * i] / (0.6 * maxE)));
        img.data[o] = 128 + 127 * v;
        img.data[o + 1] = 128 + 127 * v;
        img.data[o + 2] = 140 + 115 * v;
      } else {
        const v = Math.sqrt(env[i] / maxE);
        img.data[o] = 255 * v;
        img.data[o + 1] = 230 * v;
        img.data[o + 2] = 120 * v;
      }
      img.data[o + 3] = 255;
    }
  }
  ctx.putImageData(img, 0, 0);
  const line = (angDeg: number, color: string, dash: number[]) => {
    ctx.strokeStyle = color;
    ctx.setLineDash(dash);
    for (const s of [1, -1]) {
      ctx.beginPath();
      ctx.moveTo(10 * scale, H + H / 2);
      ctx.lineTo(W, H + H / 2 + s * Math.tan((angDeg * Math.PI) / 180) * (W - 10 * scale));
      ctx.stroke();
    }
  };
  line(19.47, '#ffffff', [4, 4]);
  line(fit.angleDeg, '#40c0ff', []);
  ctx.setLineDash([]);
  const cap = document.createElement('figcaption');
  cap.textContent = `Fr=${fr}: top η, bottom |ζ|; cyan measured ${fit.angleDeg.toFixed(1)}°, R7 ${expected.toFixed(1)}°, white dashed Kelvin 19.47°`;
  fig.append(cv, cap);
  return fig;
}

/** Simulation-level GPU vs CPU comparisons. */
export async function runSimulationGpuTests(renderer: WebGPURenderer, report: (r: GpuTestResult) => void): Promise<void> {
  await cascadeParity(renderer, report);
  await wakeParity(renderer, report);
  await baselineParity(renderer, report);
  await baselineMachCone(renderer, report);
  await kelvinExperiment(renderer, report);
}
