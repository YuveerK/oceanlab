/**
 * Application root: renderer + capability gate, fixed-step loop, scene composition and UI.
 *
 * Frame order (see docs/architecture.md):
 *   input → N fixed steps (physics, interaction sources, local solvers) → evolve global FFT at the
 *   render time → sky/PMREM refresh (rare) → CDLOD selection → render → HUD.
 */
import { ACESFilmicToneMapping, AgXToneMapping, NeutralToneMapping, PerspectiveCamera, Scene, Vector3, WebGPURenderer, type Camera } from 'three/webgpu';
import GUI from 'lil-gui';
import { FixedClock } from '../core/FixedClock';
import { diagnoseDeviceCreation, probeWebGPU, type CapabilityReport } from '../core/Capabilities';
import { WaveCascades } from '../ocean/WaveCascades';
import { WaterSampler, makeWaterSample } from '../ocean/WaterSampler';
import { coxMunkMss, summarizeSeaState, type SeaState } from '../ocean/Spectrum';
import { Environment, SKY_PRESETS } from '../rendering/Sky';
import { OceanSurface } from '../rendering/OceanSurface';
import { DEBUG_MODES } from '../rendering/OceanMaterial';
import { MirrorCamera } from '../rendering/MirrorCamera';
import { WATER_OPTICS } from '../presets/WaterOptics';
import { SEA_STATES } from '../presets/SeaStates';
import { Hud } from '../ui/Hud';
import { loadSettings, saveSettings, defaultSettings, QUALITY_LEVELS, type Settings } from '../ui/Settings';
import { CameraRig, type CameraTarget } from './CameraRig';
import { BoatSystem, initRapier } from './BoatSystem';
import { WakeSystem } from './WakeSystem';
import { SprayDriver } from './SprayDriver';
import { BenchmarkRunner } from './Benchmark';
import { Input } from './Input';

/** Floating-origin quantum: a multiple of every periodic domain (FFT cascades and local rings). */
export const ORIGIN_QUANTUM = 1024;

export class CapabilityError extends Error {
  constructor(message: string, readonly report?: CapabilityReport) {
    super(message);
  }
}

/**
 * Quality presets. Pixel ratio is capped by the device ratio. The nested 0.125 m near-field wake
 * costs ≈ 2–3 ms/frame (measured, see docs/performance.md) and is dropped on 'low'; 'ultra' is the
 * 4K-class preset (full device ratio up to 2).
 */
/** Tone-mapping operators (applied once, by the renderer's output pass, to every material). */
const TONE_MAPPINGS = { agx: AgXToneMapping, aces: ACESFilmicToneMapping, neutral: NeutralToneMapping } as const;

const QUALITY = {
  low: { pixelRatio: 0.75, nearField: false, farWake: false, spray: 0.5 },
  medium: { pixelRatio: 1.0, nearField: true, farWake: true, spray: 0.75 },
  high: { pixelRatio: 1.5, nearField: true, farWake: true, spray: 1 },
  ultra: { pixelRatio: 2.0, nearField: true, farWake: true, spray: 1 },
} as const;
const QUALITY_PIXEL_RATIO = { low: QUALITY.low.pixelRatio, medium: QUALITY.medium.pixelRatio, high: QUALITY.high.pixelRatio, ultra: QUALITY.ultra.pixelRatio } as const;

export class App {
  readonly renderer: WebGPURenderer;
  readonly scene = new Scene();
  readonly camera: PerspectiveCamera;
  readonly clock = new FixedClock(1 / 60);
  readonly input = new Input();
  readonly env = new Environment();
  readonly cascades: WaveCascades;
  readonly ocean: OceanSurface;
  readonly wake: WakeSystem;
  readonly sampler = new WaterSampler();
  readonly rig: CameraRig;
  readonly hud: Hud;
  gui: GUI | null = null;
  boat: BoatSystem | null = null;
  spray: SprayDriver | null = null;
  bench: BenchmarkRunner | null = null;
  adapterInfo = '';
  trackGpuTime = false;
  private gpuRenderMs: number | null = null;
  private gpuComputeMs: number | null = null;
  private gpuFramesSince = 0;
  private gpuPending = false;
  settings: Settings;
  /** World position of the scene origin (scene = world − origin). */
  readonly origin = new Vector3();
  readonly target: CameraTarget = { position: new Vector3(0, 0, 0), heading: 0 };
  private lastFrame = performance.now();
  private fpsAcc = 0;
  private fpsFrames = 0;
  private fps = 0;
  private frameMs = 0;
  private cpuMs = 0;
  private seaSummary = summarizeSeaState(defaultSettings().sea);
  /** Hooks for later milestones (boat, wake, foam) to run inside the fixed step and per frame. */
  readonly stepHooks: Array<(dt: number, t: number) => void> = [];
  readonly frameHooks: Array<(dt: number) => void> = [];
  readonly hudHooks: Array<() => string> = [];
  readonly rebaseHooks: Array<(dx: number, dz: number) => void> = [];

  static async create(container: HTMLElement, status: (s: string) => void): Promise<App> {
    status('Checking WebGPU support…');
    const caps = await probeWebGPU();
    if (!caps.ok && !caps.adapterFound) {
      throw new CapabilityError(caps.problems.join('\n'), caps);
    }
    const q = new URLSearchParams(location.search);
    const trackTimestamp = q.has('gputime') || q.has('bench');
    // The ocean fragment shader samples ~24 textures (4 cascades × 3, three wake layers, foam state,
    // history, environment, reflection, scene colour/depth) and the MacCormack foam kernel binds 10
    // storage buffers — above WebGPU's default per-stage limits (16 / 8). Request what the adapter
    // offers, up to what is needed (the request fails if the adapter cannot provide it).
    const requiredLimits: Record<string, number> = {};
    try {
      const adapter = await navigator.gpu?.requestAdapter({ powerPreference: 'high-performance' });
      if (adapter) {
        requiredLimits.maxSampledTexturesPerShaderStage = Math.min(adapter.limits.maxSampledTexturesPerShaderStage, 32);
        requiredLimits.maxStorageBuffersPerShaderStage = Math.min(adapter.limits.maxStorageBuffersPerShaderStage, 12);
        requiredLimits.maxStorageTexturesPerShaderStage = Math.min(adapter.limits.maxStorageTexturesPerShaderStage, 8);
      }
    } catch {
      /* fall back to defaults; CapabilityError reporting below covers missing WebGPU */
    }
    const renderer = new WebGPURenderer({ antialias: !q.has('noaa'), reversedDepthBuffer: !q.has('noreversed'), powerPreference: 'high-performance', trackTimestamp, requiredLimits });
    status('Creating GPU device…');
    await renderer.init();
    if (!(renderer.backend as { isWebGPUBackend?: boolean }).isWebGPUBackend) {
      const why = await diagnoseDeviceCreation();
      renderer.dispose();
      throw new CapabilityError(
        `The renderer could only create a WebGL 2 context. OceanLab needs WebGPU compute (FFT, wake solver).\nDevice diagnosis: ${why}`,
        caps,
      );
    }
    if (caps.problems.length) console.warn('[OceanLab] capability warnings:', caps.problems);
    status('Building ocean spectrum and GPU pipelines…');
    const app = new App(renderer, container);
    app.adapterInfo = caps.adapterInfo;
    app.trackGpuTime = trackTimestamp;
    status('Loading physics (Rapier WASM)…');
    await initRapier();
    app.boat = new BoatSystem(app, app.wake.queryInputs);
    app.wake.attach(app, app.boat);
    app.spray = new SprayDriver(app, app.boat);
    app.bench = new BenchmarkRunner(app);
    app.applySettings();
    app.applyQuality();
    status('Compiling shaders…');
    await app.warmup();
    return app;
  }

  private constructor(renderer: WebGPURenderer, container: HTMLElement) {
    this.renderer = renderer;
    this.settings = loadSettings();
    container.appendChild(renderer.domElement);
    renderer.toneMapping = TONE_MAPPINGS[this.settings.toneMapping];
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, QUALITY_PIXEL_RATIO[this.settings.quality]));
    renderer.setSize(container.clientWidth, container.clientHeight);

    this.camera = new PerspectiveCamera(55, container.clientWidth / container.clientHeight, 0.1, 1_000_000);
    this.camera.position.set(-12, 4, 0);

    this.scene.add(this.env.background);
    this.env.setParams(this.settings.sky);
    // Image-based lighting for the boat from the same sky that the water reflects.
    this.scene.environment = this.env.cubeTarget.texture;

    this.cascades = new WaveCascades(renderer, this.settings.sea);
    this.sampler.setSpectra(this.cascades.spectra);
    this.wake = new WakeSystem(renderer, this.settings.sea.depthM);
    this.ocean = new OceanSurface(this.cascades, this.env.cubeTarget.texture, this.wake.localInputs);
    // Layers: 0 = objects the planar water reflection shows (boat), 1 = everything else the main
    // camera sees but the reflection must not (sky dome — reflected via the environment map — and
    // spray). The reflector's virtual camera is pre-seeded with layer 0 only.
    this.env.background.layers.set(1);
    this.camera.layers.enable(1);
    this.scene.add(this.ocean.reflectionTarget);
    const mirrorCam = new MirrorCamera(this.camera, renderer.reversedDepthBuffer === true);
    mirrorCam.layers.set(0);
    this.mirrorCamera = mirrorCam;
    (this.ocean.reflection.reflector as unknown as { virtualCameras: WeakMap<object, object> }).virtualCameras.set(this.camera, mirrorCam);
    this.scene.add(this.ocean.mesh);

    this.rig = new CameraRig(this.camera, renderer.domElement, this.input);
    this.rig.waterHeight = (x, z) => this.waterHeightApprox(x, z);
    this.hud = new Hud(container.parentElement ?? document.body);

    this.applySettings();
    window.addEventListener('resize', this.onResize);
    renderer.onDeviceLost = (info) => {
      this.showFatal(`The GPU device was lost (${info.reason ?? 'unknown'}): ${info.message}\nReload the page to restart.`);
    };
  }

  private async warmup(): Promise<void> {
    this.cascades.update(0, this.clock.step);
    this.env.update(this.renderer, 0);
    this.ocean.update(this.camera);
    await this.renderer.compileAsync(this.scene, this.camera);
  }

  start(): void {
    this.lastFrame = performance.now();
    this.renderer.setAnimationLoop(this.frame);
  }

  private readonly sampleTmp = makeWaterSample();

  /** CPU approximation of the surface height (camera clamp, ray picks); see WaterSampler limits. */
  waterHeightApprox(x: number, z: number): number {
    return this.sampler.sample(x + this.origin.x, z + this.origin.z, this.renderTime, this.sampleTmp).height;
  }

  /** Render time lags the newest physics state by (1 − α) steps so poses can be interpolated. */
  get renderTime(): number {
    return Math.max(0, this.clock.simTime - (1 - this.clock.alpha) * this.clock.step);
  }

  private readonly onResize = () => {
    const el = this.renderer.domElement.parentElement!;
    this.camera.aspect = el.clientWidth / el.clientHeight;
    this.camera.updateProjectionMatrix();
    this.renderer.setSize(el.clientWidth, el.clientHeight);
  };

  private handleKeys(): void {
    const i = this.input;
    if (i.consume('KeyC')) this.rig.cycle();
    if (i.consume('KeyP')) this.clock.paused = !this.clock.paused;
    if (i.consume('KeyF')) {
      this.hud.toggle();
      if (this.gui) this.gui.show(this.gui._hidden);
    }
    if (i.consume('KeyR')) this.resetSimulation();
  }

  resetSimulation(): void {
    this.clock.reset();
    this.cascades.resetFoam();
    for (const h of this.resetHooks) h();
  }
  readonly resetHooks: Array<() => void> = [];

  private readonly frame = () => {
    const now = performance.now();
    const realDt = (now - this.lastFrame) / 1000;
    this.realDt = realDt;
    this.lastFrame = now;
    const cpu0 = performance.now();
    this.handleKeys();

    const steps = this.clock.advance(realDt);
    for (let s = 0; s < steps; s++) {
      for (const h of this.stepHooks) h(this.clock.step, this.clock.simTime);
      this.clock.tick();
      if (this.stopAtStep > 0 && this.clock.stepIndex >= this.stopAtStep) {
        // Deterministic capture: pause exactly at the requested step.
        this.clock.paused = true;
        this.stopAtStep = 0;
        break;
      }
    }
    const frameDt = this.clock.paused ? 0 : steps * this.clock.step;
    this.cascades.update(this.renderTime, Math.max(frameDt, 0));
    for (const h of this.frameHooks) h(frameDt);
    this.maybeRebase();

    // In lockstep the camera and sky follow simulation time, so captures are frame-exact.
    const visualDt = this.clock.lockstep ? frameDt : realDt;
    this.rig.update(Math.min(visualDt, 0.1), this.target);
    this.env.update(this.renderer, visualDt);
    const u = this.ocean.handles.uniforms;
    u.sunDir.value.copy(this.env.sunDirection);
    u.sunIrr.value.copy(this.env.sunIrradiance);
    this.ocean.update(this.camera);
    this.input.endFrame();
    this.cpuMs = performance.now() - cpu0;

    if (this.renderEnabled) this.renderer.render(this.scene, this.camera);
    this.updateStats(realDt);
    this.bench?.record(realDt * 1000, this.cpuMs);
    if (this.trackGpuTime) this.resolveGpuTime();
  };

  /** Timestamp-query GPU times, averaged over the frames since the previous resolve. */
  private resolveGpuTime(): void {
    this.gpuFramesSince++;
    if (this.gpuPending) return;
    const frames = this.gpuFramesSince;
    this.gpuFramesSince = 0;
    this.gpuPending = true;
    Promise.all([this.renderer.resolveTimestampsAsync('render'), this.renderer.resolveTimestampsAsync('compute')])
      .then(([r, c]) => {
        if (typeof r === 'number' && typeof c === 'number' && frames > 0) {
          this.gpuRenderMs = r / frames;
          this.gpuComputeMs = c / frames;
          this.bench?.recordGpu(this.gpuRenderMs, this.gpuComputeMs);
        }
      })
      .catch(() => (this.trackGpuTime = false))
      .finally(() => (this.gpuPending = false));
  }

  private maybeRebase(): void {
    const t = this.target.position;
    const q = ORIGIN_QUANTUM;
    if (Math.abs(t.x) < q && Math.abs(t.z) < q) return;
    const dx = Math.round(t.x / q) * q;
    const dz = Math.round(t.z / q) * q;
    this.origin.x += dx;
    this.origin.z += dz;
    t.x -= dx;
    t.z -= dz;
    this.rig.rebase(dx, dz);
    for (const h of this.rebaseHooks) h(dx, dz);
  }

  /**
   * Estimated GPU memory of the simulation's own buffers and textures (MB), from their known
   * sizes: cascades (h0, spectra ping-pong, foam, 3 half-float textures each), both wake solvers
   * (state + 2-field forward and 4-field inverse FFT ping-pong + 2 textures), the foam solver
   * (2 ping-pong states + deposit + 2 textures) and the spray pool. Excludes the mesh, PMREM,
   * swap chain and driver overhead, so it is a floor, not a total.
   */
  gpuMemoryMB(): number {
    const c = this.cascades;
    const cnn = c.n * c.n * c.cascades.length;
    let bytes = cnn * (16 + 2 * 6 * 8 + 4 + 3 * 8);
    const solver = (n: number) => n * n * (8 + 2 * 16 + 2 * 32 + 2 * 8);
    bytes += solver(this.wake.solver.n) + solver(this.wake.near.n) + solver(this.wake.coarse.n);
    // Foam: F, G, H ping-pong + MacCormack predictor (2) + velocity = 9 vec4 buffers, deposit,
    // 3 half-float textures; far history: 2 vec4 buffers + 1 texture.
    const fn = this.wake.foam.n * this.wake.foam.n;
    bytes += fn * (9 * 16 + 4 + 3 * 8);
    const hn = this.wake.history.n * this.wake.history.n;
    bytes += hn * (2 * 16 + 8);
    if (this.spray) bytes += this.spray.spray.capacity * 3 * 16;
    return bytes / (1024 * 1024);
  }

  /** Apply the current quality preset (pixel ratio, near-field wake, spray rate). */
  applyQuality(): void {
    const q = QUALITY[this.settings.quality];
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, q.pixelRatio));
    this.wake.nearEnabled = q.nearField;
    this.wake.coarseEnabled = q.farWake;
    if (this.spray) this.spray.rateScale = q.spray;
    this.onResize();
  }

  private slowTime = 0;
  private fastTime = 0;
  /**
   * Adaptive quality: one preset down after 3 s above 18 ms/frame, one up after 8 s below 11 ms
   * (hysteresis so it does not oscillate). Uses the smoothed wall-clock frame time.
   */
  private adaptQuality(realDt: number): void {
    if (!this.settings.autoQuality) return;
    const i = QUALITY_LEVELS.indexOf(this.settings.quality);
    this.slowTime = this.frameMs > 18 ? this.slowTime + realDt : 0;
    this.fastTime = this.frameMs < 11 ? this.fastTime + realDt : 0;
    if (this.slowTime > 3 && i > 0) {
      this.settings.quality = QUALITY_LEVELS[i - 1];
      this.slowTime = 0;
      this.applyQuality();
    } else if (this.fastTime > 8 && i < QUALITY_LEVELS.length - 1) {
      this.settings.quality = QUALITY_LEVELS[i + 1];
      this.fastTime = 0;
      this.applyQuality();
    }
  }

  private updateStats(realDt: number): void {
    this.adaptQuality(realDt);
    this.fpsAcc += realDt;
    this.fpsFrames++;
    this.frameMs = this.frameMs * 0.9 + realDt * 1000 * 0.1;
    if (this.fpsAcc >= 0.5) {
      this.fps = this.fpsFrames / this.fpsAcc;
      this.fpsAcc = 0;
      this.fpsFrames = 0;
      const sea = this.settings.sea;
      this.hud.update({
        fps: this.fps,
        frameMs: this.frameMs,
        cpuMs: this.cpuMs,
        gpuRenderMs: this.gpuRenderMs,
        gpuComputeMs: this.gpuComputeMs,
        simTime: this.clock.simTime,
        paused: this.clock.paused,
        camera: this.rig.mode,
        speedKn: this.boatHud?.speedKn ?? null,
        throttle: this.boatHud?.throttle ?? null,
        gear: this.boatHud?.gear ?? null,
        propSpeed: this.boatHud?.propSpeed ?? null,
        headingDeg: this.boatHud?.headingDeg ?? null,
        windMs: sea.windSpeed10m,
        windDirDeg: (sea.windDirectionRad * 180) / Math.PI,
        hsSpectral: 4 * Math.sqrt(this.cascades.expectedVariance),
        hsRealised: null,
        peakPeriod: this.seaSummary.peakPeriodS,
        nodes: this.ocean.nodeCount,
        triangles: this.ocean.triangleCount,
        waterQuery: this.waterQueryStatus,
        extra: this.hudHooks.map((h) => h()),
      });
    }
  }

  /** Cox–Munk vs resolved mean-square slope for the current sea (HUD / docs). */
  mssSummary = { coxMunk: 0, resolved: 0 };
  /** Virtual camera of the planar water reflection (layer mask 0 = boat; 31 = nothing). */
  mirrorCamera: Camera | null = null;
  /** Diagnostics: skip scene rendering (measures loop/compositor overhead alone). */
  renderEnabled = true;
  /** Pause after this fixed step index (0 = off); used by deterministic capture harnesses. */
  stopAtStep = 0;
  /** Wall-clock duration of the current frame (s), for purely visual animation. */
  realDt = 0;
  boatHud: { speedKn: number; throttle: number; headingDeg: number; gear: string; propSpeed: number } | null = null;
  waterQueryStatus = 'CPU approx';

  // ----------------------------------------------------------------- settings

  setSeaState(sea: SeaState): void {
    this.settings.sea = { ...sea };
    this.cascades.setSeaState(sea);
    this.sampler.setSpectra(this.cascades.spectra);
    this.sampler.choppiness = sea.choppiness;
    this.boat?.query.invalidate();
    this.seaSummary = summarizeSeaState(sea);
    this.wake?.setDepth(sea.depthM);
    const u = this.ocean.handles.uniforms;
    u.waterDepth.value = sea.depthM;
    const sv = this.cascades.spectra.map((s) => s.expectedSlopeVarianceX + s.expectedSlopeVarianceZ);
    u.slopeVar.value.set(sv[0] ?? 0, sv[1] ?? 0, sv[2] ?? 0, sv[3] ?? 0);
    // Unresolved slope variance → BRDF roughness: Cox–Munk measured mss minus what the cascades
    // resolve, floored at 0.0015 (sub-centimetre capillaries and calm-water roughness never vanish).
    const resolvedMss = sv.reduce((a, b) => a + b, 0);
    this.mssSummary = { coxMunk: coxMunkMss(sea.windSpeed10m), resolved: resolvedMss };
    u.residualMss.value = Math.max(coxMunkMss(sea.windSpeed10m) - resolvedMss, 0.0015);
    const hs = 4 * Math.sqrt(this.cascades.expectedVariance);
    u.hsScale.value = Math.max(hs * 0.5, 0.05);
    // Bounding slab for CDLOD culling and morph distance (must match the shader uniform).
    const amp = Math.max(2, hs * 1.6 * (1 + sea.choppiness * 0.3));
    this.ocean.selector.params.maxAmplitude = amp;
    u.maxAmplitude.value = amp;
    saveSettings(this.settings);
  }

  applySettings(): void {
    const s = this.settings;
    this.setSeaState(s.sea);
    this.env.sunIntensity = s.sunIntensity;
    this.env.skyIntensity = s.skyIntensity;
    this.env.setParams(s.sky);
    this.env.setHaze(s.haze);
    const o = WATER_OPTICS[s.optics] ?? WATER_OPTICS.openOcean;
    const u = this.ocean.handles.uniforms;
    u.absorption.value.set(...o.absorption);
    u.backscatter.value.set(...o.backscatter);
    u.fogDensity.value = o.fogDensity * (s.sky.turbidity > 8 ? 3 : 1) * s.haze;
    u.foamStrength.value = s.foamStrength;
    u.sssStrength.value = s.sssStrength;
    this.cascades.setWhitecaps({ threshold: s.whitecapThreshold, rate: 2.5, decayS: s.whitecapDecayS });
    // Fixed, metered exposure per lighting preset (incident-light metering, Environment.meteredExposure)
    // times the user's EV compensation. No per-frame adaptation.
    const q = new URLSearchParams(location.search).get('tonemap');
    this.renderer.toneMapping = TONE_MAPPINGS[(q as Settings['toneMapping']) ?? s.toneMapping] ?? TONE_MAPPINGS.neutral;
    this.renderer.toneMappingExposure = this.env.meteredExposure() * Math.pow(2, s.exposure);
    this.wake.apply(s.wake);
    if (this.boat) this.boat.query.uWakeCoupling.value = s.wake.coupling ? 1 : 0;
    saveSettings(s);
  }

  buildGui(): void {
    const s = this.settings;
    const gui = new GUI({ title: 'OceanLab' });
    this.gui = gui;
    const presets = {
      sea: s.seaPreset,
      sky: s.skyPreset,
    };
    const seaNames = Object.fromEntries(Object.entries(SEA_STATES).map(([k, v]) => [v.label, k]));
    gui
      .add(presets, 'sea', seaNames)
      .name('Sea preset')
      .onChange((k: string) => {
        const p = SEA_STATES[k];
        s.seaPreset = k;
        s.sea = { ...p.state };
        s.skyPreset = p.sky;
        s.sky = { ...SKY_PRESETS[p.sky] };
        s.optics = p.optics;
        presets.sky = p.sky;
        this.applySettings();
        gui.controllersRecursive().forEach((c) => c.updateDisplay());
      });

    const phys = gui.addFolder('Sea state (physical)');
    const seaChanged = () => {
      s.seaPreset = 'custom';
      this.setSeaState(s.sea);
    };
    phys.add(s.sea, 'windSpeed10m', 0, 25, 0.1).name('Wind U10 (m/s)').onFinishChange(seaChanged);
    const dir = { deg: (s.sea.windDirectionRad * 180) / Math.PI };
    phys
      .add(dir, 'deg', -180, 180, 1)
      .name('Wind towards (°)')
      .onFinishChange((v: number) => {
        s.sea.windDirectionRad = (v * Math.PI) / 180;
        seaChanged();
      });
    phys.add(s.sea, 'fetchM', 1000, 500000, 1000).name('Fetch (m)').onFinishChange(seaChanged);
    phys.add(s.sea, 'depthM', 5, 1000, 1).name('Depth (m)').onFinishChange(seaChanged);
    phys.add(s.sea, 'swellHeightM', 0, 4, 0.05).name('Swell Hs (m)').onFinishChange(seaChanged);
    phys.add(s.sea, 'swellPeriodS', 5, 18, 0.1).name('Swell Tp (s)').onFinishChange(seaChanged);
    phys.add(s.sea, 'spreading', ['donelan-banner', 'mitsuyasu']).name('Spreading').onFinishChange(seaChanged);
    phys.add(s.sea, 'seed', 1, 99999, 1).name('Seed').onFinishChange(seaChanged);

    const art = gui.addFolder('Rendering (artistic / approximate)');
    art.add(s.sea, 'choppiness', 0, 1.6, 0.01).name('Choppiness λ').onChange(() => (this.cascades.uChoppiness.value = s.sea.choppiness)).onFinishChange(seaChanged);
    art.add(s, 'foamStrength', 0, 3, 0.05).name('Whitecap foam').onChange(() => this.applySettings());
    art.add(s, 'whitecapThreshold', 0.1, 1, 0.01).name('Whitecap J threshold').onChange(() => this.applySettings());
    art.add(s, 'whitecapDecayS', 0.5, 20, 0.1).name('Whitecap lifetime (s)').onChange(() => this.applySettings());
    art.add(s, 'sssStrength', 0, 3, 0.05).name('Crest transmission').onChange(() => this.applySettings());
    art.add(s, 'exposure', -3, 3, 0.05).name('Exposure comp. (EV)').onChange(() => this.applySettings());
    art.add(s, 'toneMapping', { 'Neutral (Khronos PBR, default)': 'neutral', 'AgX': 'agx', 'ACES Filmic': 'aces' }).name('Tone mapping').onChange(() => this.applySettings());
    art.add(s, 'sunIntensity', 0, 3, 0.01).name('Sun intensity ×').onChange(() => this.applySettings());
    art.add(s, 'skyIntensity', 0, 3, 0.01).name('Sky / environment ×').onChange(() => this.applySettings());
    art.add(s, 'haze', 0, 4, 0.05).name('Atmospheric haze ×').onChange(() => this.applySettings());
    art.add(s, 'optics', Object.fromEntries(Object.entries(WATER_OPTICS).map(([k, v]) => [v.name, k]))).name('Water type').onChange(() => this.applySettings());
    const dbg = { view: DEBUG_MODES[0] as string };
    art
      .add(dbg, 'view', DEBUG_MODES as unknown as string[])
      .name('Debug view')
      .onChange((v: string) => (this.ocean.handles.uniforms.debugMode.value = DEBUG_MODES.indexOf(v as (typeof DEBUG_MODES)[number])));

    const wk = gui.addFolder('Wake & interaction');
    const wakeApply = () => this.applySettings();
    wk.add(s.wake, 'mode', { 'Spectral linear potential flow (dispersive)': 'spectral', 'Baseline wave equation (non-dispersive)': 'baseline' }).name('Wake solver').onChange(wakeApply);
    wk.add(s.wake, 'damping', 0, 0.3, 0.005).name('Damping γ (1/s) [physical]').onChange(wakeApply);
    wk.add(s.wake, 'viscosity', 0, 0.02, 0.0005).name('Eddy viscosity ν (m²/s) [physical]').onChange(wakeApply);
    wk.add(s.wake, 'baselineSpeed', 0.5, 12, 0.1).name('Baseline c (m/s)').onChange(wakeApply);
    wk.add(s.wake, 'baselineDamping', 0, 1, 0.01).name('Baseline μ (1/s)').onChange(wakeApply);
    wk.add(s.wake, 'coupling').name('Boat feels wake').onChange(wakeApply);
    wk.add(s.wake, 'clickHead', 0, 1.5, 0.05).name('Click impulse head (m)').onChange(wakeApply);
    wk.add(this.wake, 'enabled').name('Hull forcing on');
    wk.close();

    const sky = gui.addFolder('Sky & sun');
    sky
      .add(presets, 'sky', Object.keys(SKY_PRESETS))
      .name('Sky preset')
      .onChange((k: string) => {
        s.skyPreset = k;
        s.sky = { ...SKY_PRESETS[k] };
        this.applySettings();
        sky.controllersRecursive().forEach((c) => c.updateDisplay());
      });
    sky.add(s.sky, 'sunElevationDeg', -4, 89, 0.1).name('Sun elevation (°)').onChange(() => this.applySettings());
    sky.add(s.sky, 'sunAzimuthDeg', 0, 360, 0.5).name('Sun azimuth (°)').onChange(() => this.applySettings());
    sky.add(s.sky, 'turbidity', 1, 20, 0.1).name('Turbidity').onChange(() => this.applySettings());
    sky.add(s.sky, 'cloudCoverage', 0, 1, 0.01).name('Cloud cover').onChange(() => this.applySettings());
    sky.close();

    const sim = gui.addFolder('Simulation');
    sim.add(this.clock, 'paused').name('Paused (P)').listen();
    sim.add(this.clock, 'timeScale', 0, 2, 0.01).name('Time scale');
    sim
      .add(s, 'quality', [...QUALITY_LEVELS])
      .name('Render quality')
      .listen()
      .onChange(() => {
        this.applyQuality();
        saveSettings(s);
      });
    sim.add(s, 'autoQuality').name('Adaptive quality (target 60 FPS)').onChange(() => saveSettings(s));
    sim.add({ reset: () => this.resetSimulation() }, 'reset').name('Reset simulation (R)');
    sim.add({ run: () => this.bench?.start('straight') }, 'run').name('Benchmark: straight run');
    sim.add({ run: () => this.bench?.start('sturn') }, 'run').name('Benchmark: S-turn');
    sim
      .add(
        {
          defaults: () => {
            if (!confirm('Restore all settings to defaults?')) return;
            this.settings = defaultSettings();
            saveSettings(this.settings);
            location.reload();
          },
        },
        'defaults',
      )
      .name('Restore defaults…');
    phys.close();
    if (window.innerWidth < 900) gui.close();
  }

  /**
   * Scripted commands for automated captures/benchmarks, e.g. "debug:1", "cam:orbit",
   * "sea:rough", "sky:sunset", "pause", "view:yaw,pitch,dist".
   */
  runCommand(cmd: string): void {
    for (const part of cmd.split(';')) {
      const [k, v = ''] = part.split(':');
      switch (k) {
        case 'debug':
          this.ocean.handles.uniforms.debugMode.value = Number(v);
          break;
        case 'cam':
          this.rig.setMode(v as CameraRig['mode']);
          break;
        case 'sea': {
          const p = SEA_STATES[v];
          if (p) {
            this.settings.sea = { ...p.state };
            this.settings.sky = { ...SKY_PRESETS[p.sky] };
            this.settings.optics = p.optics;
            this.applySettings();
          }
          break;
        }
        case 'sky':
          if (SKY_PRESETS[v]) {
            this.settings.sky = { ...SKY_PRESETS[v] };
            this.applySettings();
          }
          break;
        case 'optics':
          this.settings.optics = v;
          this.applySettings();
          break;
        case 'pause':
          this.clock.paused = true;
          break;
        case 'view': {
          const [yaw, pitch, dist] = v.split(',').map(Number);
          if (![yaw, pitch, dist].every(Number.isFinite)) break;
          this.rig.yaw = yaw;
          this.rig.pitch = pitch;
          this.rig.distance = dist;
          this.rig.holdUserView();
          break;
        }
        case 'throttle':
        case 'steer':
          if (this.boat) {
            this.boat.scripted ??= { lever: 0, steer: 0 };
            if (k === 'throttle') this.boat.scripted.lever = Number(v);
            else this.boat.scripted.steer = Number(v);
          }
          break;
        case 'manual':
          if (this.boat) this.boat.scripted = null;
          break;
        case 'deterministic':
          if (this.boat) this.boat.deterministic = v === '1';
          break;
        case 'ripple': {
          const [x, z] = v.split(',').map(Number);
          if (Number.isFinite(x) && Number.isFinite(z)) this.wake.addImpulse(x, z);
          break;
        }
        case 'wake':
          this.wake.enabled = v !== '0';
          break;
        case 'bench':
          this.bench?.start(v);
          break;
        case 'wakemode':
          this.settings.wake.mode = v === 'baseline' ? 'baseline' : 'spectral';
          this.applySettings();
          break;
        case 'sky-visible':
          this.env.background.visible = v !== '0';
          break;
        case 'lockstep':
          this.clock.lockstep = v === '1';
          break;
        case 'quality':
          if ((QUALITY_LEVELS as readonly string[]).includes(v)) {
            this.settings.quality = v as Settings['quality'];
            this.applyQuality();
          }
          break;
        case 'autoquality':
          this.settings.autoQuality = v === '1';
          break;
        case 'top':
          this.rig.setMode('top');
          this.rig.topHeight = Number(v) || 90;
          break;
        default:
          break;
      }
    }
  }

  showFatal(msg: string): void {
    const overlay = document.getElementById('overlay');
    const status = document.getElementById('overlay-status');
    if (overlay && status) {
      overlay.classList.remove('hidden');
      overlay.querySelector('.overlay-card')?.classList.add('error');
      status.textContent = msg;
    }
    this.renderer.setAnimationLoop(null);
  }
}
