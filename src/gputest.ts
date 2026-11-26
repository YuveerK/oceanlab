/**
 * In-browser GPU numerical tests (driven by Playwright, see tests/e2e/gpu.spec.ts).
 * Results are published on window.__oceanlabGpuTests. GPU tests report "skipped" with a reason
 * when no adapter exists; they never silently pass.
 */
import { WebGPURenderer } from 'three/webgpu';
import { instancedArray } from 'three/tsl';
import { diagnoseDeviceCreation, probeWebGPU } from './core/Capabilities';
import { Random } from './core/Random';
import { GpuFFT } from './gpu/GpuFFT';
import { fft2d, relativeRms } from './ocean/ReferenceFFT';
import { runSimulationGpuTests } from './gputest.sim';

export interface GpuTestResult {
  name: string;
  status: 'pass' | 'fail' | 'skip';
  detail: string;
  value?: number;
}

declare global {
  interface Window {
    __oceanlabGpuTests?: { done: boolean; results: GpuTestResult[]; adapter: string };
  }
}

const logEl = document.getElementById('log')!;
const results: GpuTestResult[] = [];
window.__oceanlabGpuTests = { done: false, results, adapter: '' };

function report(r: GpuTestResult): void {
  results.push(r);
  logEl.innerHTML = results
    .map((x) => `<span class="${x.status}">[${x.status.toUpperCase()}]</span> ${x.name}: ${x.detail}`)
    .join('\n');
}

async function fftTest(renderer: WebGPURenderer, n: number, batch: number, dir: 1 | -1): Promise<void> {
  const rng = new Random(n * 31 + batch);
  const data = new Float32Array(2 * n * n * batch);
  for (let i = 0; i < data.length; i++) data[i] = rng.gaussian();
  const a = instancedArray(data, 'vec2');
  const b = instancedArray(data.length / 2, 'vec2');
  const fft = new GpuFFT(n, batch, a, b, dir);
  for (const p of fft.passes) renderer.compute(p);
  const out = new Float32Array(await renderer.getArrayBufferAsync(a.value));
  let worst = 0;
  for (let f = 0; f < batch; f++) {
    const slice = Float64Array.from(data.subarray(2 * n * n * f, 2 * n * n * (f + 1)));
    const ref = fft2d(slice, n, dir);
    const got = out.subarray(2 * n * n * f, 2 * n * n * (f + 1));
    worst = Math.max(worst, relativeRms(got, ref));
  }
  fft.dispose();
  const tol = 1e-4;
  report({
    name: `GPU ${dir > 0 ? 'inverse' : 'forward'} FFT N=${n} batch=${batch}`,
    status: worst <= tol ? 'pass' : 'fail',
    detail: `relative RMS error ${worst.toExponential(3)} (tolerance ${tol})`,
    value: worst,
  });
}

async function main(): Promise<void> {
  const caps = await probeWebGPU();
  window.__oceanlabGpuTests!.adapter = caps.adapterInfo;
  if (!caps.adapterFound) {
    report({ name: 'WebGPU adapter', status: 'skip', detail: caps.problems.join(' ') });
    window.__oceanlabGpuTests!.done = true;
    return;
  }
  const renderer = new WebGPURenderer({ antialias: false });
  await renderer.init();
  if (!(renderer.backend as { isWebGPUBackend?: boolean }).isWebGPUBackend) {
    const why = await diagnoseDeviceCreation();
    report({ name: 'WebGPU backend', status: 'skip', detail: `Renderer fell back to WebGL; compute tests not applicable. Diagnosis: ${why}` });
    window.__oceanlabGpuTests!.done = true;
    return;
  }
  report({ name: 'WebGPU adapter', status: 'pass', detail: caps.adapterInfo });
  try {
    for (const n of [8, 16, 32]) await fftTest(renderer, n, 3, 1);
    await fftTest(renderer, 32, 2, -1);
    await fftTest(renderer, 256, 2, 1);
    await fftTest(renderer, 512, 1, -1);
    await runSimulationGpuTests(renderer, report);
  } catch (e) {
    report({ name: 'GPU test harness', status: 'fail', detail: String((e as Error).stack ?? e) });
  }
  window.__oceanlabGpuTests!.done = true;
}

main();
