/**
 * Owns the GPU wake solver and connects it to the app: hull pressure forcing from the physics pose,
 * click impulses, window centre tracking, floating-origin rebase and reset.
 */
import { DataTexture, FloatType, RGBAFormat, Raycaster, Vector2, Vector3, type WebGPURenderer } from 'three/webgpu';
import { uniform } from 'three/tsl';
import { DEFAULT_WAKE, MAX_IMPULSES, WakeSolver } from '../wake/WakeSolver';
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
  readonly localInputs: LocalFieldInputs;
  readonly queryInputs: WakeQueryInputs;
  /** Click impulse: pressure head (m), Gaussian σ (m), duration (s). */
  clickHead = 0.35;
  clickSigma = 0.9;
  clickDuration = 0.12;
  enabled = true;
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
    // Vessel foam arrives with M4; until then the material reads an empty foam texture.
    const emptyFoam = new DataTexture(new Float32Array(4), 1, 1, RGBAFormat, FloatType);
    emptyFoam.needsUpdate = true;
    this.localInputs = {
      wakeTexture: s.wakeTexture,
      foamTexture: emptyFoam,
      domainSize: uniform(s.size),
      domainCenter: s.uCenter,
      windowInner: s.uWindowInner,
      foamDomainSize: uniform(s.size),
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
      s.uHullGain.value = this.enabled ? Math.min(1, this.gainTime / 2) * scale : 0;
      // Window centre trails the boat along its velocity so most of the domain holds the wake.
      const v = ph.body.linvel();
      const sp = Math.hypot(v.x, v.z);
      const lead = Math.min(sp / 8, 1) * 0.22 * s.size;
      const tx = sp > 0.1 ? (-v.x / sp) * lead : 0;
      const tz = sp > 0.1 ? (-v.z / sp) * lead : 0;
      const k = 1 - Math.exp(-dt / 2.5);
      this.centerOffset.x += (tx - this.centerOffset.x) * k;
      this.centerOffset.y += (tz - this.centerOffset.y) * k;
      s.uCenter.value.set(t.x + this.centerOffset.x, t.z + this.centerOffset.y);
    } else {
      s.uHullGain.value = 0;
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
  }
}
