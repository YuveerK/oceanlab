/**
 * Owns the GPU wake solver and connects it to the app: hull pressure forcing from the physics pose,
 * click impulses, window centre tracking, floating-origin rebase and reset. Also drives the vessel
 * foam / propeller wash field, which shares the wake's window centre and hull pose.
 */
import { Raycaster, Vector2, Vector3, type WebGPURenderer } from 'three/webgpu';
import { length, uniform, vec2 } from 'three/tsl';
import { DEFAULT_WAKE, HULL_SS, MAX_IMPULSES, WakeSolver, transomTaperCpu } from '../wake/WakeSolver';
import { TRACK_POINTS, TRACK_SPACING } from '../wake/BowWave';
import type { CoarseWakeLayer, NearWakeLayer } from '../wake/NearWake';
import { FoamHistory } from '../foam/FoamHistory';
import { FoamSolver, MAX_VORTICES } from '../foam/FoamSolver';
import type { LocalFieldInputs } from '../rendering/OceanMaterial';
import type { WakeQueryInputs } from '../physics/GpuWaterQuery';
import { makeWaterSample } from '../ocean/WaterSampler';
import { GRAVITY } from '../ocean/Spectrum';
import { hullBottomLocal } from '../physics/HullGeometry';
import { RHO_WATER } from '../physics/Hydrodynamics';
import { PROP_RADIUS } from '../physics/Propulsion';
import type { WakeSettings } from '../ui/Settings';
import type { App } from './App';
import type { BoatSystem } from './BoatSystem';

interface Impulse {
  x: number;
  z: number;
  head: number;
  sigma: number;
  remaining: number;
}

/** Far-wake layer and foam history update every N fixed steps (measured ≈ 2.3 ms/frame at full rate). */
const COARSE_EVERY = 2;

export class WakeSystem {
  readonly solver: WakeSolver;
  /** Nested fine near-field layer around the hull (see NearWake.ts). */
  readonly near: WakeSolver;
  readonly nearLayer: NearWakeLayer;
  /** Coarse far-wake layer and the far foam history (see FoamHistory.ts). */
  readonly coarse: WakeSolver;
  readonly coarseLayer: CoarseWakeLayer;
  readonly history: FoamHistory;
  /** Run the coarse far-wake continuation (quality setting). */
  coarseEnabled = true;
  private readonly uCoarseOn = uniform(1);
  /** Run the near-field layer (quality setting). */
  nearEnabled = true;
  private readonly uNearOn = uniform(1);
  /** Rendered (interpolated) boat pose for the ocean's hull water-exclusion mask. */
  readonly maskPos = uniform(new Vector3(0, -100, 0));
  readonly maskR = [uniform(new Vector3(1, 0, 0)), uniform(new Vector3(0, 1, 0)), uniform(new Vector3(0, 0, 1))] as const;

  /** Set the mask pose from the rendered boat (position + rotation matrix rows, local→world). */
  setMaskPose(x: number, y: number, z: number, e: ArrayLike<number>): void {
    // Matrix4.elements is column-major: row i = (e[i], e[i+4], e[i+8]).
    this.maskPos.value.set(x, y, z);
    for (let i = 0; i < 3; i++) this.maskR[i].value.set(e[i], e[i + 4], e[i + 8]);
  }
  readonly foam: FoamSolver;
  /** Foam drift as a fraction of U10 (≈ 3 %, wind-driven surface drift; tunable assumption). */
  driftFraction = 0.03;
  private readonly windDrift = new Vector2();
  readonly localInputs: LocalFieldInputs;
  readonly queryInputs: WakeQueryInputs;
  /** Click impulse: pressure head (m), Gaussian σ (m), duration (s). */
  clickHead = 0.35;
  clickSigma = 0.9;
  clickDuration = 0.12;
  enabled = true;
  /** Called when an impulse is added (e.g. to emit a splash). */
  onImpulse: ((x: number, z: number) => void) | null = null;
  private impulses: Impulse[] = [];
  private gainTime = 0;
  /** Smoothed hull vertical force expressed as an equivalent displaced volume F_y/(ρg), m³. */
  private loadVolume = 0;
  private readonly centerOffset = new Vector2();
  private lastHeading: number | null = null;
  /** Recorded boat path (world xz), newest first; [0] is the last fixed point, spaced TRACK_SPACING. */
  private readonly trackPts: Vector2[] = Array.from({ length: TRACK_POINTS }, () => new Vector2());
  private trackValid = false;
  private readonly vortexState = Array.from({ length: MAX_VORTICES }, () => ({ x: 0, z: 0, gamma0: 0, rc0: 0.3, age: 0 }));
  private transomPhase = 0;
  private propPhase = 0;
  private shedSide = 1;
  private propSide = 1;
  /** Bow-wave strength recorded when the boat passed each track point (aligned with trackPts). */
  private readonly trackAmp = new Float32Array(TRACK_POINTS);
  private readonly tmpSample = makeWaterSample();

  constructor(renderer: WebGPURenderer, depth: number) {
    this.solver = new WakeSolver(renderer, { ...DEFAULT_WAKE, depth });
    this.solver.clear();
    const s = this.solver;
    // Nested near field: same solver, 0.125 m cells over 64 m (divides the origin quantum), narrower
    // pressure filter, single hull sample per cell (cells already finer than the far layer's
    // 3×3 sub-samples). Driven by the far solver's forcing each step (syncNear).
    this.near = new WakeSolver(renderer, { ...DEFAULT_WAKE, depth, n: 256, size: 32, pressureFilter: 0.15, hullSubsamples: 1 });
    this.near.clear();
    this.nearLayer = { wakeTexture: this.near.wakeTexture, flowTexture: this.near.flowTexture, n: this.near.n, size: this.near.size, center: this.near.uCenter, on: this.uNearOn };
    this.foam = new FoamSolver(renderer, s, undefined, this.nearLayer);
    // Far-wake continuation: same solver at 2 m cells over 1024 m (resolves the far-field divergent
    // and transverse waves, which are tens of metres long at planing speed), same forcing.
    this.coarse = new WakeSolver(renderer, { ...DEFAULT_WAKE, depth, n: 512, size: 1024, pressureFilter: 1.0, hullSubsamples: 5 });
    this.coarse.clear();
    this.coarseLayer = { wakeTexture: this.coarse.wakeTexture, flowTexture: this.coarse.flowTexture, size: this.coarse.size, n: this.coarse.n, center: this.coarse.uCenter, on: this.uCoarseOn };
    this.history = new FoamHistory(renderer, {
      fineFoam: this.foam.texture, fineFields: this.foam.fieldTexture, fineSize: this.foam.size, fineN: this.foam.n, fineCenter: s.uCenter,
      flow: this.coarse.flowTexture, flowSize: this.coarse.size, flowN: this.coarse.n, flowCenter: this.coarse.uCenter,
    });
    this.history.clear();
    this.foam.clear();
    this.localInputs = {
      wakeTexture: s.wakeTexture,
      foamTexture: this.foam.texture,
      domainSize: uniform(s.size),
      domainCenter: s.uCenter,
      windowInner: s.uWindowInner,
      foamDomainSize: uniform(this.foam.size),
      foamDomainCenter: s.uCenter,
      detailTime: this.foam.uTime,
      detailBoatPosition: s.uBoatPos.xz,
      propPosition: this.foam.uPropPos,
      propDirection: this.foam.uJetDir,
      propMotion: this.foam.uPropMotion,
      propStrength: this.foam.uSurfaceStrength,
      propJetSpeed: this.foam.uJetDv,
      propAxis: this.foam.uDriveAxis,
      propReverse: this.foam.uReverseStrength,
      propBrake: this.foam.uBrake,
      bowWave: this.foam.bowInputs,
      near: this.nearLayer,
      coarse: this.coarseLayer,
      foamHistory: { texture: this.history.texture, size: this.history.size, n: this.history.n, center: this.history.uCenter },
      foamGridN: this.foam.n,
      wakeGridN: s.n,
      flowTexture: s.flowTexture,
      foamFieldTexture: this.foam.fieldTexture,
      foamUvTexture: this.foam.uvTexture,
      hullMask: { position: this.maskPos, r0: this.maskR[0], r1: this.maskR[1], r2: this.maskR[2] },
    };
    this.queryInputs = {
      ...this.localInputs,
      flowTexture: s.flowTexture,
      boatForward: vec2(s.uBoatR0.x, s.uBoatR2.x),
      boatSpeed: length(s.uBoatVel),
    };
  }

  attach(app: App, boat: BoatSystem | null): void {
    app.stepHooks.push((dt) => this.step(app, boat, dt));
    app.resetHooks.push(() => this.reset());
    app.rebaseHooks.push((dx, dz) => {
      this.solver.uCenter.value.x -= dx;
      this.solver.uCenter.value.y -= dz;
      this.near.uCenter.value.x -= dx;
      this.near.uCenter.value.y -= dz;
      this.coarse.uCenter.value.x -= dx;
      this.coarse.uCenter.value.y -= dz;
      this.history.uCenter.value.x -= dx;
      this.history.uCenter.value.y -= dz;
      for (const im of this.impulses) {
        im.x -= dx;
        im.z -= dz;
      }
      for (const p of this.trackPts) {
        p.x -= dx;
        p.y -= dz;
      }
      for (const v of this.vortexState) {
        v.x -= dx;
        v.z -= dz;
      }
    });
    app.rig.onClick = (nx, ny) => this.click(app, nx, ny);
    app.hudHooks.push(() => `<span class="k">Quality</span> ${app.settings.quality}${app.settings.autoQuality ? ' (adaptive)' : ''} · sim GPU memory ≈ ${app.gpuMemoryMB().toFixed(0)} MB (buffers/textures, estimate)`);
    app.hudHooks.push(() => {
      const s = this.solver;
      return `<span class="k">Wake</span> ${s.mode === 'spectral' ? 'spectral (dispersive)' : `baseline c=${s.uWaveSpeed.value.toFixed(1)} m/s (non-dispersive)`} ${s.n}² · ${s.size} m · dx ${s.dx.toFixed(2)} m · h ${s.uDepth.value.toFixed(0)} m · load ×${s.uHullGain.value.toFixed(2)} · near ${this.uNearOn.value > 0.5 ? `${this.near.n}² · ${this.near.size} m · dx ${this.near.dx.toFixed(3)} m` : 'off'}${this.enabled ? '' : ' (off)'}`;
    });
  }

  apply(w: WakeSettings): void {
    const s = this.solver;
    s.setMode(w.mode);
    s.uDamping.value = w.damping;
    s.uViscosity.value = w.viscosity;
    s.uWaveSpeed.value = w.baselineSpeed;
    s.uWaveDamping.value = w.baselineDamping;
    this.coarse.uDamping.value = w.damping;
    this.coarse.uViscosity.value = w.viscosity;
    const nr = this.near;
    nr.setMode(w.mode);
    nr.uDamping.value = w.damping;
    nr.uViscosity.value = w.viscosity;
    nr.uWaveSpeed.value = w.baselineSpeed;
    nr.uWaveDamping.value = w.baselineDamping;
    this.clickHead = w.clickHead;
  }

  setDepth(depth: number): void {
    this.solver.uDepth.value = depth;
    this.near.uDepth.value = depth;
    this.coarse.uDepth.value = depth;
  }

  reset(): void {
    this.solver.clear();
    this.near.clear();
    this.coarse.clear();
    this.history.clear();
    this.foam.clear();
    this.impulses = [];
    this.gainTime = 0;
    this.loadVolume = 0;
    this.centerOffset.set(0, 0);
    this.lastHeading = null;
    this.trackValid = false;
    for (const v of this.vortexState) v.gamma0 = 0;
    this.solver.uTurnRate.value = 0;
  }

  private readonly ray = new Raycaster();
  private readonly ndc = new Vector2();
  private readonly hit = new Vector3();

  /** Left-click ripple: intersect the view ray with the (approximate) water surface. */
  click(app: App, nx: number, ny: number): void {
    this.ndc.set(nx, ny);
    this.ray.setFromCamera(this.ndc, app.camera);
    const o = this.ray.ray.origin;
    const d = this.ray.ray.direction;
    if (d.y > -1e-3) return;
    let h = 0;
    for (let i = 0; i < 3; i++) {
      const t = (h - o.y) / d.y;
      this.hit.copy(o).addScaledVector(d, t);
      h = app.waterHeightApprox(this.hit.x, this.hit.z);
    }
    this.addImpulse(this.hit.x, this.hit.z);
  }

  /** Σ max(plane − hull bottom, 0)·dA over solver cells and HULL_SS² sub-samples: exact CPU mirror of the GPU prepare kernel. */
  private footprintVolume(px: number, py: number, pz: number, R: ArrayLike<number>): number {
    const s = this.solver;
    const dx = s.dx;
    const pl = s.uPlane.value;
    const ss = HULL_SS;
    let vol = 0;
    const i0x = Math.floor((px - 6) / dx);
    const i0z = Math.floor((pz - 6) / dx);
    const m = Math.ceil(12 / dx) + 1;
    for (let jz = 0; jz <= m; jz++) {
      for (let jx = 0; jx <= m; jx++) {
        const cx = (i0x + jx + 0.5) * dx - px;
        const cz = (i0z + jz + 0.5) * dx - pz;
        if (Math.abs(cx) >= 6 || Math.abs(cz) >= 6) continue;
        let cell = 0;
        for (let sx = 0; sx < ss; sx++) {
          for (let sz = 0; sz < ss; sz++) {
            const dxw = cx + ((sx + 0.5) / ss - 0.5) * dx;
            const dzw = cz + ((sz + 0.5) / ss - 0.5) * dx;
            let yw = py;
            let lxLast = 0;
            for (let it = 0; it < 2; it++) {
              const dy = yw - py;
              const lx = R[0] * dxw + R[3] * dy + R[6] * dzw;
              const lz = R[2] * dxw + R[5] * dy + R[8] * dzw;
              const ly = Math.min(hullBottomLocal(lx, lz), 1e4);
              yw = py + R[3] * lx + R[4] * ly + R[5] * lz;
              lxLast = lx;
            }
            const plane = pl.x + pl.y * dxw + pl.z * dzw;
            cell += Math.max(plane - yw, 0) * transomTaperCpu(lxLast);
          }
        }
        vol += cell / (ss * ss);
      }
    }
    return vol * dx * dx;
  }

  addImpulse(x: number, z: number, head = this.clickHead, sigma = this.clickSigma): void {
    if (this.impulses.length >= MAX_IMPULSES) this.impulses.shift();
    this.impulses.push({ x, z, head, sigma, remaining: this.clickDuration });
    this.onImpulse?.(x, z);
  }

  private step(app: App, boat: BoatSystem | null, dt: number): void {
    const s = this.solver;
    if (boat) {
      const ph = boat.physics;
      const t = ph.body.translation();
      const R = ph.state.R;
      s.uBoatPos.value.set(t.x, t.y, t.z);
      s.uBoatR0.value.set(R[0], R[1], R[2]);
      s.uBoatR1.value.set(R[3], R[4], R[5]);
      s.uBoatR2.value.set(R[6], R[7], R[8]);
      // Local water plane under the boat: the least-squares plane through the hull's own water
      // samples (BoatPhysics.waterPlane). A single centre sample of the sea misses the short waves
      // the hull rides on; in a 1 m sea it often lay below the planing hull (≈ 0.1 m draft), so the
      // footprint, hull load, waterline foam and transom churn all vanished ("load ×0.00").
      const w = app.sampler.sample(t.x + app.origin.x, t.z + app.origin.z, app.clock.simTime, this.tmpSample);
      // Below ~2 m/s the hull queries include the boat's own wake (the self-field mask only acts at
      // speed), so the hull-fit plane would feed the wake's response back into its own forcing: at rest
      // that loop made the idle boat heave until it was thrown clear of calm water. Blend from the
      // background-sea plane (CPU sampler) at rest to the hull-fit plane at speed, with the mask's ramp.
      const wp = ph.waterPlane;
      const lv = ph.body.linvel();
      const sp0 = Math.hypot(lv.x - w.velocity.x, lv.z - w.velocity.z);
      const m = Math.min(Math.max((sp0 - 2) / 4, 0), 1);
      const fit = m * m * (3 - 2 * m);
      const ny = Math.max(w.normal.y, 0.2);
      s.uPlane.value.set(
        w.height + (wp[0] - w.height) * fit,
        -w.normal.x / ny + (wp[1] + w.normal.x / ny) * fit,
        -w.normal.z / ny + (wp[2] + w.normal.z / ny) * fit,
      );
      this.gainTime += dt;
      // Normalise the injected load (Σ head·dA over the solver cells) to the hull's smoothed vertical
      // hydrodynamic force, so planing (dynamic) lift is carried and plane-fit errors cancel out.
      // 0.6 s smoothing: riding over waves briefly shrinks the footprint, and injecting the full load
      // into it at once stamped separate pulses (foam blobs) into the trail.
      this.loadVolume += (Math.max(ph.forces.force[1], 0) / (RHO_WATER * GRAVITY) - this.loadVolume) * (1 - Math.exp(-dt / 0.6));
      const geo = this.footprintVolume(t.x, t.y, t.z, R);
      // At planing speed most of the weight is carried by dynamic lift over a shallow footprint, so
      // the ratio is large (≈ 10–20); the cap only guards against a vanishing footprint. A cap of 8
      // starved the wake of roughly half the boat's load.
      const scale = geo > 1e-3 ? Math.min(this.loadVolume / geo, 30) : 0;
      const ramp = this.enabled ? Math.min(1, this.gainTime / 2) : 0;
      s.uHullGain.value = ramp * scale;
      // Window centre trails the boat along its velocity so most of the domain holds the wake.
      const v = ph.body.linvel();
      s.uBoatVel.value.set(v.x - w.velocity.x, v.z - w.velocity.z);
      const sp = Math.hypot(v.x - w.velocity.x, v.z - w.velocity.z);
      // Wave-making strength tracks speed; keeps Kelvin arms alive even when the hydrostatic
      // footprint shrinks under planing (which would otherwise drive uHullGain → 0).
      const contact = Math.min(1, ph.forces.wettedArea / 4);
      s.uWaveMake.value = ramp * contact * Math.min(Math.max((sp - 2) / 10, 0), 1);
      // Near-field bow-wave crest: grows with speed once the hull is moving, ~0.25 m when planing.
      const bw = Math.min(Math.max((sp - 3) / 9, 0), 1);
      // Heading rate from successive fixed steps, smoothed (bow-wave track curvature).
      const hd = ph.heading;
      if (this.lastHeading !== null) {
        let dh = hd - this.lastHeading;
        dh -= Math.round(dh / (2 * Math.PI)) * 2 * Math.PI;
        s.uTurnRate.value += (dh / dt - s.uTurnRate.value) * (1 - Math.exp(-dt / 0.5));
      }
      this.lastHeading = hd;
      // Bow-wave generation strength now (hull contact × speed), lightly smoothed (τ 0.1 s). It is
      // recorded along the track, so arms already made keep their strength when the hull leaves
      // the water: only the newest part near the bow fades while airborne (see BowWave).
      const bowNow = ramp * Math.min(1, ph.forces.wettedArea / 2.5) * bw * bw * (3 - 2 * bw) * 0.26;
      s.uBowWave.value += (bowNow - s.uBowWave.value) * (1 - Math.exp(-dt / 0.1));
      this.updateTrack(t.x, t.z, R, s.uBowWave.value);
      const worldSpeed = Math.hypot(v.x, v.z);
      const lead = Math.min(sp / 8, 1) * 0.22 * s.size;
      const tx = worldSpeed > 0.1 ? (-v.x / worldSpeed) * lead : 0;
      const tz = worldSpeed > 0.1 ? (-v.z / worldSpeed) * lead : 0;
      const k = 1 - Math.exp(-dt / 2.5);
      this.centerOffset.x += (tx - this.centerOffset.x) * k;
      this.centerOffset.y += (tz - this.centerOffset.y) * k;
      s.uCenter.value.set(t.x + this.centerOffset.x, t.z + this.centerOffset.y);
    } else {
      s.uHullGain.value = 0;
      s.uWaveMake.value = 0;
      s.uBowWave.value = 0;
      s.uBowWaveMax.value = 0;
      s.uBoatVel.value.set(0, 0);
      s.uCenter.value.set(app.target.position.x, app.target.position.z);
    }
    for (let i = 0; i < MAX_IMPULSES; i++) {
      const im = this.impulses[i];
      if (im && im.remaining > 0) s.impulses[i].set(im.x, im.z, im.head, im.sigma);
      else s.impulses[i].set(0, 0, 0, 1);
    }
    s.step(dt);
    this.stepNear(boat, dt);
    this.stepCoarse(dt);
    for (const im of this.impulses) im.remaining -= dt;
    this.impulses = this.impulses.filter((im) => im.remaining > 0);

    const sea = app.settings.sea;
    this.windDrift.set(Math.cos(sea.windDirectionRad), Math.sin(sea.windDirectionRad)).multiplyScalar(this.driftFraction * sea.windSpeed10m);
    this.foam.uDrift.value.copy(this.windDrift);
    if (boat) this.driveFoam(boat, dt);
    else this.foam.uJetStrength.value = this.foam.uWashStrength.value = 0;
    this.foam.step(dt, app.clock.simTime);
    // Far layers run every COARSE_EVERY steps with the accumulated dt (the spectral update is exact
    // for any step; at 35 kn the boat moves 0.6 m per 2 steps, well under the 2 m cells).
    // History runs on the off-step of the coarse solver, so the two far passes alternate frames
    // (even frame pacing) instead of stacking on one.
    if (this.coarseEnabled && this.uCoarseOn.value > 0.5 && !this.coarseDue) {
      this.history.uDrift.value.copy(this.windDrift);
      this.history.step(dt * COARSE_EVERY);
    }
  }

  /** Coarse layer: identical forcing; its window trails the boat by up to ~300 m (old wake). */
  private coarseCounter = 0;
  private coarseDue = false;
  private stepCoarse(dt: number): void {
    this.coarseCounter = (this.coarseCounter + 1) % COARSE_EVERY;
    this.coarseDue = this.coarseCounter === 0;
    if (!this.coarseDue) return;
    dt *= COARSE_EVERY;
    const s = this.solver;
    const c = this.coarse;
    const on = this.coarseEnabled && s.mode === 'spectral';
    if (on !== (this.uCoarseOn.value > 0.5)) {
      c.clear();
      this.history.clear();
      this.uCoarseOn.value = on ? 1 : 0;
    }
    if (!on) return;
    c.uBoatPos.value.copy(s.uBoatPos.value);
    c.uBoatR0.value.copy(s.uBoatR0.value);
    c.uBoatR1.value.copy(s.uBoatR1.value);
    c.uBoatR2.value.copy(s.uBoatR2.value);
    c.uPlane.value.copy(s.uPlane.value);
    c.uHullGain.value = s.uHullGain.value;
    c.uWaveMake.value = s.uWaveMake.value;
    c.uBoatVel.value.copy(s.uBoatVel.value);
    for (let i = 0; i < MAX_IMPULSES; i++) c.impulses[i].copy(s.impulses[i]);
    const v = s.uBoatVel.value;
    const sp = v.length();
    const lead = Math.min(sp / 8, 1) * 0.3 * c.size;
    const p = s.uBoatPos.value;
    const tx = sp > 0.1 ? p.x - (v.x / sp) * lead : p.x;
    const tz = sp > 0.1 ? p.z - (v.y / sp) * lead : p.z;
    const k = 1 - Math.exp(-dt / 6);
    c.uCenter.value.x += (tx - c.uCenter.value.x) * k;
    c.uCenter.value.y += (tz - c.uCenter.value.y) * k;
    this.history.uCenter.value.copy(c.uCenter.value);
    c.step(dt);
  }

  /**
   * Near field: identical forcing (hull pose, plane, load gain, wave-making, impulses) to the far
   * solver; the window trails the boat by up to 12 m so most of the 64 m domain holds the young wake.
   */
  private stepNear(boat: BoatSystem | null, dt: number): void {
    const s = this.solver;
    const nr = this.near;
    const on = this.nearEnabled && s.mode === 'spectral';
    if (on !== (this.uNearOn.value > 0.5)) {
      nr.clear();
      this.uNearOn.value = on ? 1 : 0;
    }
    if (!on) return;
    nr.uBoatPos.value.copy(s.uBoatPos.value);
    nr.uBoatR0.value.copy(s.uBoatR0.value);
    nr.uBoatR1.value.copy(s.uBoatR1.value);
    nr.uBoatR2.value.copy(s.uBoatR2.value);
    nr.uPlane.value.copy(s.uPlane.value);
    nr.uHullGain.value = s.uHullGain.value;
    nr.uWaveMake.value = s.uWaveMake.value;
    nr.uBoatVel.value.copy(s.uBoatVel.value);
    for (let i = 0; i < MAX_IMPULSES; i++) nr.impulses[i].copy(s.impulses[i]);
    const v = s.uBoatVel.value;
    const sp = v.length();
    const lead = Math.min(sp / 8, 1) * 5;
    const p = boat ? s.uBoatPos.value : null;
    if (p && sp > 0.1) nr.uCenter.value.set(p.x - (v.x / sp) * lead, p.z - (v.y / sp) * lead);
    else if (p) nr.uCenter.value.set(p.x, p.z);
    else nr.uCenter.value.copy(s.uCenter.value);
    nr.step(dt);
  }

  /**
   * Record the boat's path: a new fixed point each TRACK_SPACING metres travelled. Entry 0 of the
   * uniform is always the current position, so the newest segment grows continuously and the
   * pattern near the transom never jumps when a point is committed.
   */
  private updateTrack(x: number, z: number, R: ArrayLike<number>, amp: number): void {
    const pts = this.trackPts;
    const amps = this.trackAmp;
    if (!this.trackValid) {
      // Fresh start: a straight path behind the bow.
      const fx = R[0], fz = R[6];
      const l = Math.hypot(fx, fz) || 1;
      for (let k = 0; k < pts.length; k++) pts[k].set(x - (fx / l) * TRACK_SPACING * k, z - (fz / l) * TRACK_SPACING * k);
      amps.fill(amp);
      this.trackValid = true;
    }
    if (Math.hypot(x - pts[0].x, z - pts[0].y) >= TRACK_SPACING) {
      for (let k = pts.length - 1; k > 0; k--) {
        pts[k].copy(pts[k - 1]);
        amps[k] = amps[k - 1];
      }
      pts[0].set(x, z);
      amps[0] = amp;
    }
    const out = this.solver.track;
    out[0].set(x, z, 0, amp);
    let arc = Math.hypot(x - pts[0].x, z - pts[0].y);
    for (let k = 1; k < out.length; k++) {
      const p = pts[k - 1];
      out[k].set(p.x, p.y, arc, amps[k - 1]);
      if (k < pts.length) arc += Math.hypot(p.x - pts[k].x, p.y - pts[k].y);
    }
    let mx = amp;
    for (let k = 0; k < amps.length; k++) mx = Math.max(mx, amps[k]);
    this.solver.uBowWaveMax.value = mx;
  }

  /** Propeller disk area for the momentum-theory jet (≈ 14″ propeller). */
  propDiskArea = Math.PI * PROP_RADIUS * PROP_RADIUS;

  private driveFoam(boat: BoatSystem, dt: number): void {
    const ph = boat.physics;
    const pr = ph.propulsion;
    const R = ph.state.R;
    const nv = ph.pointCount - 1;
    const f = this.foam;
    f.uPropPos.value.set(ph.points[3 * nv], ph.points[3 * nv + 2]);
    // Thrust axis in the world (drive rotated by δ about the boat's vertical): local (cos δ, 0, −sin δ).
    const c = Math.cos(pr.steerAngle);
    const sn = -Math.sin(pr.steerAngle);
    let ax = R[0] * c + R[2] * sn;
    let az = R[6] * c + R[8] * sn;
    const al = Math.hypot(ax, az) || 1;
    ax /= al;
    az /= al;
    const T = pr.thrust;
    const sign = T >= 0 ? 1 : -1;
    f.uJetDir.value.set(-sign * ax, -sign * az);
    const v = ph.body.linvel();
    const advance = Math.max(0, sign * (v.x * ax + v.z * az));
    const dv = -advance + Math.sqrt(advance * advance + (2 * Math.abs(T)) / (RHO_WATER * this.propDiskArea));
    f.uJetDv.value = dv;
    f.uJetStrength.value = (Math.abs(T) / pr.params.maxThrustN) * pr.propImmersion;
    // Forward and astern wash are separate: on a shift the old wash fades (0.3 s) while the new one
    // builds, instead of the whole wash pattern flipping to the other side of the transom at once.
    const ahead = T > 0 ? f.uJetStrength.value : 0;
    const astern = T < 0 ? f.uJetStrength.value : 0;
    f.uSurfaceStrength.value += (ahead - f.uSurfaceStrength.value) * (1 - Math.exp(-dt / 0.3));
    f.uReverseStrength.value += (astern - f.uReverseStrength.value) * (1 - Math.exp(-dt / 0.3));
    f.uDriveAxis.value.set(ax, az);
    // Backing down: astern thrust while the hull still moves ahead (forward speed along the drive).
    const fwd = v.x * ax + v.z * az;
    const brakeTarget = (T < 0 ? Math.abs(T) / (pr.params.maxThrustN * pr.params.reverseFactor) : 0) * Math.min(1, Math.max(0, (fwd - 0.5) / 4)) * pr.propImmersion;
    f.uBrake.value += (brakeTarget - f.uBrake.value) * (1 - Math.exp(-dt / 0.2));
    f.uWashStrength.value += (f.uJetStrength.value - f.uWashStrength.value) * (1 - Math.exp(-dt / 0.7));
    f.uPropMotion.value.set(v.x, v.z);
    f.uHullSpeed.value = Math.hypot(v.x, v.z);
    this.shedVortices(boat, dt, Math.hypot(v.x, v.z), T);
  }

  /**
   * Coherent eddies (EMPIRICAL magnitudes, physically motivated structure):
   *  - transom: separated shear layers roll up alternately at the Kármán frequency f = St·U/B
   *    (St ≈ 0.21, B = 2 m transom beam), circulation Γ ≈ 0.3·U per vortex, opposite signs port/stbd;
   *  - propeller wash: alternate-signed eddies at the jet edges, Γ ∝ jet Δv, shed in proportion to
   *    thrust — independent of boat speed, so the wash churns when thrust is applied at rest.
   * Each vortex is fixed in the water, its Lamb–Oseen core grows as rc² = rc0² + 4 ν_t t (ν_t = 0.03)
   * and Γ decays with τ = 6 s. Induced velocity is added to foam transport (FoamSolver).
   */
  private shedVortices(boat: BoatSystem, dt: number, U: number, T: number): void {
    const ph = boat.physics;
    const R = ph.state.R;
    const p = ph.state.pos;
    const wet = Math.min(1, ph.forces.wettedArea / 2);
    const fShed = (0.21 * U) / 2.0;
    this.transomPhase += fShed * 2 * dt; // two vortices per period
    if (U > 2 && wet > 0.1 && this.transomPhase >= 1) {
      this.transomPhase -= 1;
      this.shedSide = -this.shedSide;
      const lx = -3.05;
      const lz = this.shedSide * 0.95;
      this.addVortex(p[0] + R[0] * lx + R[2] * lz, p[2] + R[6] * lx + R[8] * lz, -this.shedSide * 0.3 * U * wet, 0.35);
    }
    const f = this.foam;
    const jet = f.uJetDv.value * Math.min(1, Math.abs(T) / 1500);
    this.propPhase += (1.5 + jet * 0.4) * dt * Math.min(1, Math.abs(T) / 800);
    if (jet > 0.5 && this.propPhase >= 1) {
      this.propPhase -= 1;
      this.propSide = -this.propSide;
      const pp = f.uPropPos.value;
      const jd = f.uJetDir.value;
      const off = 0.25 * this.propSide;
      this.addVortex(pp.x + jd.x * 0.8 - jd.y * off, pp.y + jd.y * 0.8 + jd.x * off, this.propSide * 0.35 * jet, 0.25);
    }
    const out = f.vortices;
    for (let k = 0; k < out.length; k++) {
      const vx = this.vortexState[k];
      if (vx.gamma0 === 0) {
        out[k].set(0, 0, 0, 1);
        continue;
      }
      vx.age += dt;
      const gamma = vx.gamma0 * Math.exp(-vx.age / 6);
      if (Math.abs(gamma) < 0.05 || vx.age > 14) {
        vx.gamma0 = 0;
        out[k].set(0, 0, 0, 1);
        continue;
      }
      out[k].set(vx.x, vx.z, gamma, Math.sqrt(vx.rc0 * vx.rc0 + 4 * 0.03 * vx.age));
    }
  }

  private addVortex(x: number, z: number, gamma: number, rc0: number): void {
    // Reuse a free slot, else the oldest.
    let slot = this.vortexState.findIndex((v) => v.gamma0 === 0);
    if (slot < 0) slot = this.vortexState.reduce((best, v, i, a) => (v.age > a[best].age ? i : best), 0);
    Object.assign(this.vortexState[slot], { x, z, gamma0: gamma, rc0, age: 0 });
  }
}
