/**
 * Scripted benchmark scenarios (straight run, S-turn) with frame-time and GPU-time statistics.
 * Start with `?bench=straight|sturn` or the GUI; results are published on window.__oceanlabBench.
 * GPU times need `?gputime` (timestamp queries); Chrome quantises them, so treat as indicative.
 */
import type { App } from './App';

export interface BenchScenario {
  name: string;
  label: string;
  durationS: number;
  warmupS: number;
  sea: string;
  /** Scripted lever/steer at sim time t. */
  control(t: number): { lever: number; steer: number };
}

export const BENCH_SCENARIOS: Record<string, BenchScenario> = {
  straight: {
    name: 'straight',
    label: 'Straight run (full throttle, moderate sea)',
    durationS: 25,
    warmupS: 5,
    sea: 'moderate',
    control: () => ({ lever: 1, steer: 0 }),
  },
  sturn: {
    name: 'sturn',
    label: 'S-turn (80 % throttle, ±full helm every 6 s, moderate sea)',
    durationS: 30,
    warmupS: 5,
    sea: 'moderate',
    control: (t) => ({ lever: 0.8, steer: t < 4 ? 0 : Math.sign(Math.sin(((t - 4) * Math.PI) / 6)) }),
  },
};

export interface BenchResult {
  scenario: string;
  label: string;
  frames: number;
  durationS: number;
  fpsMean: number;
  frameMsMean: number;
  frameMsP50: number;
  frameMsP95: number;
  frameMsP99: number;
  cpuMsMean: number;
  gpuRenderMsMean: number | null;
  gpuComputeMsMean: number | null;
  maxSpeedKn: number;
  adapter: string;
  canvas: string;
  pixelRatio: number;
  note: string;
}

declare global {
  interface Window {
    __oceanlabBench?: { running: boolean; result: BenchResult | null };
  }
}

const pct = (a: number[], p: number) => {
  if (!a.length) return 0;
  const s = [...a].sort((x, y) => x - y);
  return s[Math.min(s.length - 1, Math.floor((p / 100) * s.length))];
};

export class BenchmarkRunner {
  private scenario: BenchScenario | null = null;
  private t0 = 0;
  private frameMs: number[] = [];
  private cpuMs: number[] = [];
  private gpuR: number[] = [];
  private gpuC: number[] = [];
  private maxSpeed = 0;

  constructor(private readonly app: App) {
    window.__oceanlabBench = { running: false, result: null };
    app.frameHooks.push(() => this.frame());
    app.hudHooks.push(() => (this.scenario ? `<span class="k">Bench</span> ${this.scenario.label} · ${(this.app.clock.simTime - this.t0).toFixed(1)} s` : ''));
  }

  get running(): boolean {
    return this.scenario !== null;
  }

  start(name: string): void {
    const sc = BENCH_SCENARIOS[name];
    if (!sc || !this.app.boat) return;
    this.app.runCommand(`sea:${sc.sea}`);
    this.app.resetSimulation();
    this.app.boat.scripted = { lever: 0, steer: 0 };
    this.app.rig.setMode('follow');
    this.scenario = sc;
    this.t0 = this.app.clock.simTime;
    this.frameMs = [];
    this.cpuMs = [];
    this.gpuR = [];
    this.gpuC = [];
    this.maxSpeed = 0;
    window.__oceanlabBench = { running: true, result: null };
  }

  /** Called by App every frame with timings (ms). */
  record(frameMs: number, cpuMs: number): void {
    if (!this.scenario) return;
    const t = this.app.clock.simTime - this.t0;
    if (t < this.scenario.warmupS) return;
    this.frameMs.push(frameMs);
    this.cpuMs.push(cpuMs);
  }

  recordGpu(renderMs: number, computeMs: number): void {
    if (!this.scenario || this.app.clock.simTime - this.t0 < this.scenario.warmupS) return;
    if (renderMs > 0) this.gpuR.push(renderMs);
    if (computeMs > 0) this.gpuC.push(computeMs);
  }

  private frame(): void {
    const sc = this.scenario;
    const boat = this.app.boat;
    if (!sc || !boat) return;
    const t = this.app.clock.simTime - this.t0;
    boat.scripted = sc.control(t);
    this.maxSpeed = Math.max(this.maxSpeed, boat.physics.speed * 1.94384);
    if (t >= sc.durationS) this.finish();
  }

  private finish(): void {
    const sc = this.scenario!;
    const mean = (a: number[]) => (a.length ? a.reduce((x, y) => x + y, 0) / a.length : 0);
    const r = this.app.renderer;
    const el = r.domElement;
    const fm = mean(this.frameMs);
    const result: BenchResult = {
      scenario: sc.name,
      label: sc.label,
      frames: this.frameMs.length,
      durationS: sc.durationS - sc.warmupS,
      fpsMean: fm > 0 ? 1000 / fm : 0,
      frameMsMean: fm,
      frameMsP50: pct(this.frameMs, 50),
      frameMsP95: pct(this.frameMs, 95),
      frameMsP99: pct(this.frameMs, 99),
      cpuMsMean: mean(this.cpuMs),
      gpuRenderMsMean: this.gpuR.length ? mean(this.gpuR) : null,
      gpuComputeMsMean: this.gpuC.length ? mean(this.gpuC) : null,
      maxSpeedKn: this.maxSpeed,
      adapter: this.app.adapterInfo,
      canvas: `${el.width}×${el.height}`,
      pixelRatio: r.getPixelRatio(),
      note: 'Frame times are wall-clock between animation frames (capped by display refresh / vsync).',
    };
    this.scenario = null;
    if (this.app.boat) this.app.boat.scripted = null;
    window.__oceanlabBench = { running: false, result };
    console.info('[OceanLab] benchmark', result);
  }
}
