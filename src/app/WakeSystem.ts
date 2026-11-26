/**
 * Owns the GPU wake solver and connects it to the app: hull pressure forcing from the physics pose,
 * click impulses, window centre tracking, floating-origin rebase and reset. Also drives the vessel
 * foam / propeller wash field, which shares the wake's window centre and hull pose.
 */
import { Raycaster, Vector2, Vector3, type WebGPURenderer } from 'three/webgpu';
import { uniform } from 'three/tsl';
import { DEFAULT_WAKE, MAX_IMPULSES, WakeSolver } from '../wake/WakeSolver';
import { FoamSolver } from '../foam/FoamSolver';
import type { LocalFieldInputs } from '../rendering/OceanMaterial';
import type { WakeQueryInputs } from '../physics/GpuWaterQuery';
import { makeWaterSample } from '../ocean/WaterSampler';
import { GRAVITY } from '../ocean/Spectrum';
import { hullBottomLocal } from '../physics/HullGeometry';
import { RHO_WATER } from '../physics/Hydrodynamics';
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

export class WakeSystem {
  readonly solver: WakeSolver;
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
  private readonly tmpSample = makeWaterSample();

  constructor(renderer: WebGPURenderer, depth: number) {
    this.solver = new WakeSolver(renderer, { ...DEFAULT_WAKE, depth });
    this.solver.clear();
    const s = this.solver;
    this.foam = new FoamSolver(renderer, s);
    this.foam.clear();
    this.localInputs = {
      wakeTexture: s.wakeTexture,
      foamTexture: this.foam.texture,
      domainSize: uniform(s.size),
      domainCenter: s.uCenter,
      windowInner: s.uWindowInner,
      foamDomainSize: uniform(this.foam.size),
      foamDomainCenter: s.uCenter,
    };
    this.queryInputs = { ...this.localInputs, flowTexture: s.flowTexture };
  }

  attach(app: App, boat: BoatSystem | null): void {
    app.stepHooks.push((dt) => this.step(app, boat, dt));
    app.resetHooks.push(() => this.reset());
    app.rebaseHooks.push((dx, dz) => {
      this.solver.uCenter.value.x -= dx;
      this.solver.uCenter.value.y -= dz;
      for (const im of this.impulses) {
        im.x -= dx;
        im.z -= dz;
      }
    });
    app.rig.onClick = (nx, ny) => this.click(app, nx, ny);
    app.hudHooks.push(() => {
      const s = this.solver;
      return `<span class="k">Wake</span> ${s.mode === 'spectral' ? 'spectral (dispersive)' : `baseline c=${s.uWaveSpeed.value.toFixed(1)} m/s (non-dispersive)`} ${s.n}² · ${s.size} m · dx ${s.dx.toFixed(2)} m · h ${s.uDepth.value.toFixed(0)} m · load ×${s.uHullGain.value.toFixed(2)}${this.enabled ? '' : ' (off)'}`;
    });
  }

  apply(w: WakeSettings): void {
    const s = this.solver;
    s.setMode(w.mode);
    s.uDamping.value = w.damping;
    s.uViscosity.value = w.viscosity;
    s.uWaveSpeed.value = w.baselineSpeed;
    s.uWaveDamping.value = w.baselineDamping;
    this.clickHead = w.clickHead;
  }

  setDepth(depth: number): void {
    this.solver.uDepth.value = depth;
  }

  reset(): void {
    this.solver.clear();
    this.foam.clear();
    this.impulses = [];
    this.gainTime = 0;
    this.loadVolume = 0;
    this.centerOffset.set(0, 0);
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

  /** Σ max(plane − hull bottom, 0)·dA over solver cells: exact CPU mirror of the GPU prepare kernel. */
  private footprintVolume(px: number, py: number, pz: number, R: ArrayLike<number>): number {
    const s = this.solver;
    const dx = s.dx;
    const pl = s.uPlane.value;
    let vol = 0;
    const i0x = Math.floor((px - 4) / dx);
    const i0z = Math.floor((pz - 4) / dx);
    const m = Math.ceil(8 / dx) + 1;
    for (let jz = 0; jz <= m; jz++) {
      for (let jx = 0; jx <= m; jx++) {
        const dxw = (i0x + jx + 0.5) * dx - px;
        const dzw = (i0z + jz + 0.5) * dx - pz;
        if (Math.abs(dxw) >= 4 || Math.abs(dzw) >= 4) continue;
        let yw = py;
        for (let it = 0; it < 2; it++) {
          const dy = yw - py;
          const lx = R[0] * dxw + R[3] * dy + R[6] * dzw;
          const lz = R[2] * dxw + R[5] * dy + R[8] * dzw;
          const ly = Math.min(hullBottomLocal(lx, lz), 1e4);
          yw = py + R[3] * lx + R[4] * ly + R[5] * lz;
        }
        const plane = pl.x + pl.y * dxw + pl.z * dzw;
        vol += Math.max(plane - yw, 0);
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
      // Undisturbed local water plane under the boat (long waves dominate; CPU sampler suffices).
      const w = app.sampler.sample(t.x + app.origin.x, t.z + app.origin.z, app.clock.simTime, this.tmpSample);
      const ny = Math.max(w.normal.y, 0.2);
      s.uPlane.value.set(w.height, -w.normal.x / ny, -w.normal.z / ny);
      this.gainTime += dt;
      // Normalise the injected load (Σ head·dA over the solver cells) to the hull's smoothed vertical
      // hydrodynamic force, so planing (dynamic) lift is carried and plane-fit errors cancel out.
      this.loadVolume += (Math.max(ph.forces.force[1], 0) / (RHO_WATER * GRAVITY) - this.loadVolume) * (1 - Math.exp(-dt / 0.2));
      const geo = this.footprintVolume(t.x, t.y, t.z, R);
      const scale = geo > 1e-3 ? Math.min(this.loadVolume / geo, 20) : 0;
      const ramp = this.enabled ? Math.min(1, this.gainTime / 2) : 0;
      s.uHullGain.value = ramp * scale;
      // Window centre trails the boat along its velocity so most of the domain holds the wake.
      const v = ph.body.linvel();
      s.uBoatVel.value.set(v.x, v.z);
      const sp = Math.hypot(v.x, v.z);
      // Wave-making strength tracks speed; keeps Kelvin arms alive even when the hydrostatic
      // footprint shrinks under planing (which would otherwise drive uHullGain → 0).
      s.uWaveMake.value = ramp * Math.min(Math.max((sp - 1.5) / 7, 0), 1);
      const lead = Math.min(sp / 8, 1) * 0.22 * s.size;
      const tx = sp > 0.1 ? (-v.x / sp) * lead : 0;
      const tz = sp > 0.1 ? (-v.z / sp) * lead : 0;
      const k = 1 - Math.exp(-dt / 2.5);
      this.centerOffset.x += (tx - this.centerOffset.x) * k;
      this.centerOffset.y += (tz - this.centerOffset.y) * k;
      s.uCenter.value.set(t.x + this.centerOffset.x, t.z + this.centerOffset.y);
    } else {
      s.uHullGain.value = 0;
      s.uWaveMake.value = 0;
      s.uBoatVel.value.set(0, 0);
      s.uCenter.value.set(app.target.position.x, app.target.position.z);
    }
    for (let i = 0; i < MAX_IMPULSES; i++) {
      const im = this.impulses[i];
      if (im && im.remaining > 0) s.impulses[i].set(im.x, im.z, im.head, im.sigma);
      else s.impulses[i].set(0, 0, 0, 1);
    }
    s.step(dt);
    for (const im of this.impulses) im.remaining -= dt;
    this.impulses = this.impulses.filter((im) => im.remaining > 0);

    const sea = app.settings.sea;
    this.windDrift.set(Math.cos(sea.windDirectionRad), Math.sin(sea.windDirectionRad)).multiplyScalar(this.driftFraction * sea.windSpeed10m);
    this.foam.uDrift.value.copy(this.windDrift);
    if (boat) this.driveFoam(boat);
    else this.foam.uJetStrength.value = 0;
    this.foam.step(dt, app.clock.simTime);
  }

  /** Propeller disk area for the momentum-theory jet (≈ 14″ propeller). */
  propDiskArea = Math.PI * 0.178 * 0.178;

  private driveFoam(boat: BoatSystem): void {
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
    f.uHullSpeed.value = Math.hypot(v.x, v.z);
  }
}
