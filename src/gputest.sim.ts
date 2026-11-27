import type { WebGPURenderer } from 'three/webgpu';
import type { GpuTestResult } from './gputest';
import { WaveCascades } from './ocean/WaveCascades';
import { GpuWaterQuery } from './physics/GpuWaterQuery';
import { uniform } from 'three/tsl';
import { DEFAULT_FOAM, FoamSolver } from './foam/FoamSolver';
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

async function wakeHeadingParity(renderer: WebGPURenderer, report: (r: GpuTestResult) => void): Promise<void> {
  const n = 64;
  const snapshots: Float32Array[] = [];
  for (const turned of [false, true]) {
    const w = new WakeSolver(renderer, { ...DEFAULT_WAKE, n, size: 64 });
    w.clear();
    w.uCenter.value.set(32, 32);
    w.uBoatPos.value.set(32, -0.3, 32);
    w.uWaveMake.value = 1;
    w.uBoatVel.value.set(turned ? 0 : 8, turned ? 8 : 0);
    if (turned) {
      w.uBoatR0.value.set(0, 0, -1);
      w.uBoatR1.value.set(0, 1, 0);
      w.uBoatR2.value.set(1, 0, 0);
    }
    for (let i = 0; i < 60; i++) w.step(1 / 60);
    snapshots.push(new Float32Array(await renderer.getArrayBufferAsync(w.debugState.value)));
    w.dispose();
  }
  const rotated = new Float64Array(n * n);
  const ref = new Float64Array(n * n);
  for (let z = 0; z < n; z++) for (let x = 0; x < n; x++) {
    ref[z * n + x] = snapshots[0][2 * (z * n + x)];
    rotated[z * n + x] = snapshots[1][2 * (x * n + n - 1 - z)];
  }
  const error = relativeRms(rotated, ref);
  report({ name: 'Hull wake sources rotate with boat heading', status: error < 0.001 ? 'pass' : 'fail', detail: `90-degree rotation RMS ${error.toExponential(3)}` });
}

/** Compare hull queries with a CPU FFT and the same bilinear reconstruction as the GPU. */
async function waterQueryParity(renderer: WebGPURenderer, report: (r: GpuTestResult) => void): Promise<void> {
  const sea = { ...DEFAULT_SEA_STATE, windSpeed10m: 4, swellHeightM: 1.2, swellPeriodS: 7, choppiness: 1.1 };
  const cascades = new WaveCascades(renderer, sea, [{ n: 256, size: 64 }]);
  const query = new GpuWaterQuery(renderer, cascades, null, 16);
  const points = Float32Array.from({ length: 32 }, (_, i) => Math.sin(i * 2.1) * 12);
  const t = 2.3;
  const spec = cascades.spectra[0];
  const fields = cpuPackedFields(spec.h0, spec.omega, cascades.n, 64, t);
  const sample = (field: number, component: number, x: number, z: number) => {
    const gx = x * cascades.n / 64, gz = z * cascades.n / 64;
    const ix = Math.floor(gx), iz = Math.floor(gz), fx = gx - ix, fz = gz - iz;
    const wrap = (v: number) => ((v % cascades.n) + cascades.n) % cascades.n;
    const at = (dx: number, dz: number) => fields[field][2 * (wrap(iz + dz) * cascades.n + wrap(ix + dx)) + component];
    return (at(0, 0) * (1 - fx) + at(1, 0) * fx) * (1 - fz) + (at(0, 1) * (1 - fx) + at(1, 1) * fx) * fz;
  };
  cascades.update(t, 0);
  query.submit(points, 16, t, 0, 0);
  const wait = async () => {
    const deadline = performance.now() + 10000;
    while (query.inFlight && performance.now() < deadline) await new Promise((r) => setTimeout(r, 5));
    if (query.inFlight || query.failed) throw new Error('Water query readback did not complete');
  };
  await wait();
  let heightError = 0;
  let rateError = 0;
  let velocityError = 0;
  const result = query.latest!;
  for (let i = 0; i < 16; i++) {
    const x = points[2 * i], z = points[2 * i + 1];
    let x0 = x, z0 = z;
    for (let it = 0; it < 4; it++) {
      const dx = sample(0, 0, x0, z0), dz = sample(0, 1, x0, z0);
      x0 = x - sea.choppiness * dx;
      z0 = z - sea.choppiness * dz;
    }
    const ex = sample(2, 0, x0, z0), ez = sample(2, 1, x0, z0);
    const a = 1 + sea.choppiness * sample(3, 0, x0, z0);
    const b = sea.choppiness * sample(1, 1, x0, z0);
    const c = 1 + sea.choppiness * sample(3, 1, x0, z0);
    const det = Math.max(a * c - b * b, 0.05);
    const sx = (c * ex - b * ez) / det, sz = (a * ez - b * ex) / det;
    const w = sample(5, 0, x0, z0);
    const rate = w - sea.choppiness * (sx * sample(4, 0, x0, z0) + sz * sample(4, 1, x0, z0));
    heightError = Math.max(heightError, Math.abs(result.data[8 * i] - sample(1, 0, x0, z0)));
    rateError = Math.max(rateError, Math.abs(result.data[8 * i + 3] - rate));
    velocityError = Math.max(velocityError, Math.abs(result.data[8 * i + 7] - w));
  }
  report({
    name: 'Choppy GPU water queries vs CPU FFT surface and time derivative',
    status: heightError < 0.003 && rateError < 0.005 && velocityError < 0.005 ? 'pass' : 'fail',
    detail: `max height ${heightError.toFixed(4)} m, height-rate ${rateError.toFixed(4)} m/s, orbital velocity ${velocityError.toFixed(4)} m/s`,
  });
  query.submit(points, 16, t + 1, 0, 0);
  query.invalidate();
  await wait();
  report({ name: 'Reset rejects in-flight water queries', status: query.latest === null ? 'pass' : 'fail', detail: 'Previous-generation readbacks cannot repopulate the cache' });
  query.dispose();
  cascades.dispose();
}

async function propWashRelief(renderer: WebGPURenderer, report: (r: GpuTestResult) => void): Promise<void> {
  const ocean = new WaveCascades(renderer, { ...DEFAULT_SEA_STATE, windSpeed10m: 0, swellHeightM: 0 }, [{ n: 64, size: 64 }]);
  ocean.update(0, 0);
  const wake = new WakeSolver(renderer, { ...DEFAULT_WAKE, n: 64, size: 64 });
  wake.clear();
  wake.uCenter.value.set(32, 32);
  const foam = new FoamSolver(renderer, wake, { ...DEFAULT_FOAM, n: 128, size: 64 });
  foam.clear();
  foam.uPropPos.value.set(32, 32);
  foam.uJetDir.value.set(-1, 0);
  foam.uJetDv.value = 2;
  foam.uSurfaceStrength.value = 0.3;
  foam.uTime.value = 1.2;
  const query = new GpuWaterQuery(renderer, ocean, {
    wakeTexture: wake.wakeTexture, flowTexture: wake.flowTexture, foamTexture: foam.texture,
    domainSize: uniform(64), domainCenter: wake.uCenter, windowInner: wake.uWindowInner,
    foamDomainSize: uniform(64), foamDomainCenter: wake.uCenter, detailTime: foam.uTime,
    detailBoatPosition: wake.uBoatPos.xz,
    propPosition: foam.uPropPos, propDirection: foam.uJetDir, propMotion: foam.uPropMotion,
    propStrength: foam.uSurfaceStrength, propJetSpeed: foam.uJetDv,
  }, 32);
  const points = new Float32Array(64);
  const sample = async (rotated: boolean, time: number) => {
    for (let i = 0; i < 32; i++) {
      const d = i * 0.35 - 0.7;
      points[2 * i] = 32 - (rotated ? 0 : d);
      points[2 * i + 1] = 32 - (rotated ? d : 0);
    }
    query.submit(points, 32, time, 0, 0);
    const deadline = performance.now() + 10000;
    while (query.inFlight && performance.now() < deadline) await new Promise((r) => setTimeout(r, 5));
    if (query.inFlight || query.failed || !query.latest) throw new Error('Propeller query failed');
    return Array.from({ length: 32 }, (_, i) => query.latest!.data[8 * i]);
  };
  const profile = await sample(false, 0);
  foam.uJetDir.value.set(0, -1);
  const turned = await sample(true, 1);
  foam.uSurfaceStrength.value = 0;
  const off = await sample(true, 2);
  const relief = Math.max(...profile) - Math.min(...profile);
  const rotationError = Math.max(...profile.map((v, i) => Math.abs(v - turned[i])));
  const offHeight = Math.max(...off.map(Math.abs));
  report({
    name: 'Propeller wash has real surface relief and follows engine direction',
    status: relief > 0.05 && relief < 0.4 && rotationError < 0.001 && offHeight < 0.00001 && Math.abs(profile[0]) < 0.00001 ? 'pass' : 'fail',
    detail: `crest-to-trough ${relief.toFixed(3)} m; rotation error ${rotationError.toExponential(2)} m; throttle-off height ${offHeight.toExponential(2)} m`,
  });
  query.dispose(); foam.dispose(); wake.dispose(); ocean.dispose();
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

/**
 * Resolution convergence (§13): the same Fr = 0.5 impulse wake at 1, 0.5 and 0.25 m cells on a
 * 256 m domain. Checks the centreline wavelength against λg = 2πU²/g (the deep-water dispersion
 * relation ω² = gk for waves phase-locked to the source) and the wake angle at every resolution, and
 * that the wavelength error does not grow with refinement.
 */
async function wakeConvergence(renderer: WebGPURenderer, report: (r: GpuTestResult) => void): Promise<void> {
  const L = 8;
  const sigma = L / (2 * Math.PI);
  const fr = 0.5;
  const U = fr * Math.sqrt(9.81 * L);
  const lamG = (2 * Math.PI * U * U) / 9.81;
  const rows: string[] = [];
  const errs: number[] = [];
  let ok = true;
  for (const n of [256, 512, 1024]) {
    const opts = { ...DEFAULT_WAKE, n, size: 256, depth: 1000, damping: 0, viscosity: 0, pressureFilter: 0 };
    const solver = new WakeSolver(renderer, opts);
    solver.clear();
    const dt = 1 / 60;
    const T = 40;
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
    const dx = solver.size / n;
    const env = wakeEnvelope(state, n, solver.size, opts.depth);
    const fit = fitWakeAngle(env, n, solver.size, xs, 0, 3 * L, Math.min(140, 0.8 * U * T));
    const eta = (x: number) => state[2 * (((Math.floor(x / dx) % n) + n) % n)];
    const lam = centrelineWavelength(eta, xs, 2 * L, 6 * L, dx / 2);
    const err = Math.abs(lam - lamG) / lamG;
    const expected = (rabaudMoisyAngle(fr) * 180) / Math.PI;
    errs.push(err);
    ok &&= err < 0.05 && Math.abs(fit.angleDeg - expected) <= Math.max(2, 0.2 * expected);
    rows.push(`dx ${dx} m: λ ${lam.toFixed(2)} m (${(err * 100).toFixed(1)} %), angle ${fit.angleDeg.toFixed(1)}°`);
    solver.dispose();
  }
  ok &&= errs[2] <= errs[0] + 0.01;
  report({
    name: `Wake resolution convergence, Fr=${fr} (λg = ${lamG.toFixed(2)} m)`,
    status: ok ? 'pass' : 'fail',
    detail: rows.join(' · '),
  });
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
  await waterQueryParity(renderer, report);
  await propWashRelief(renderer, report);
  await wakeParity(renderer, report);
  await wakeHeadingParity(renderer, report);
  await baselineParity(renderer, report);
  await baselineMachCone(renderer, report);
  await kelvinExperiment(renderer, report);
  await wakeConvergence(renderer, report);
}
