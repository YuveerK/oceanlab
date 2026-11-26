/**
 * Wires the physical boat into the app: controls → fixed-step physics → interpolated render pose,
 * GPU water queries (submitted once per frame, consumed asynchronously), HUD and camera target.
 */
import RAPIER from '@dimforge/rapier3d-compat';
import { DirectionalLight, Quaternion, Vector3, type Object3D } from 'three/webgpu';
import { BoatPhysics } from '../physics/BoatPhysics';
import { GpuWaterQuery, type WakeQueryInputs } from '../physics/GpuWaterQuery';
import { CpuWater, GpuQueryWater, type WaterProvider } from '../physics/WaterProviders';
import { createBoatMesh } from '../rendering/BoatMesh';
import type { App } from './App';

let rapierReady: Promise<void> | null = null;
export function initRapier(): Promise<void> {
  rapierReady ??= RAPIER.init();
  return rapierReady;
}

export class BoatSystem {
  readonly physics: BoatPhysics;
  readonly mesh: Object3D;
  readonly query: GpuWaterQuery;
  readonly provider: GpuQueryWater;
  readonly cpuWater: CpuWater;
  readonly sun = new DirectionalLight(0xffffff, 1);
  private readonly outboard: Object3D | undefined;
  private readonly prevPos = new Vector3();
  private readonly curPos = new Vector3();
  private readonly prevQuat = new Quaternion();
  private readonly curQuat = new Quaternion();
  private readonly queryXZ: Float32Array;
  /** Use the deterministic CPU sampler instead of GPU queries (benchmarks/tests). */
  deterministic = false;

  constructor(private readonly app: App, wake: WakeQueryInputs | null) {
    this.cpuWater = new CpuWater(app.sampler, app.origin);
    this.query = new GpuWaterQuery(app.renderer, app.cascades, wake, 128);
    this.provider = new GpuQueryWater(this.query, this.cpuWater, app.origin);
    this.physics = new BoatPhysics(RAPIER, this.provider);
    this.queryXZ = new Float32Array(2 * this.physics.pointCount);
    this.mesh = createBoatMesh();
    this.outboard = this.mesh.getObjectByName('outboard');
    app.scene.add(this.mesh);
    app.scene.add(this.sun);
    app.scene.add(this.sun.target);
    this.capturePose();
    this.capturePose();

    app.stepHooks.push((dt, t) => this.step(dt, t));
    app.frameHooks.push(() => this.frame());
    app.resetHooks.push(() => this.reset());
    app.rebaseHooks.push((dx, dz) => {
      this.physics.rebase(dx, dz);
      this.prevPos.x -= dx;
      this.prevPos.z -= dz;
      this.curPos.x -= dx;
      this.curPos.z -= dz;
    });
    app.hudHooks.push(() => this.hudLine());
  }

  get water(): WaterProvider {
    return this.deterministic ? this.cpuWater : this.provider;
  }

  private capturePose(): void {
    this.prevPos.copy(this.curPos);
    this.prevQuat.copy(this.curQuat);
    const t = this.physics.body.translation();
    const q = this.physics.body.rotation();
    this.curPos.set(t.x, t.y, t.z);
    this.curQuat.set(q.x, q.y, q.z, q.w);
  }

  reset(): void {
    this.physics.reset(0, 0, 0);
    this.capturePose();
    this.capturePose();
  }

  /** Scripted controls (benchmarks, automated captures); null = keyboard. */
  scripted: { lever: number; steer: number } | null = null;

  private step(dt: number, t: number): void {
    const i = this.app.input;
    this.physics.water = this.water;
    this.physics.setTime(t);
    if (this.scripted) {
      this.physics.propulsion.lever = this.scripted.lever;
      this.physics.step(dt, { throttleUp: false, throttleDown: false, neutral: false, steer: this.scripted.steer });
    } else {
      this.physics.step(dt, {
        throttleUp: i.isDown('KeyW'),
        throttleDown: i.isDown('KeyS'),
        neutral: i.isDown('Space'),
        steer: (i.isDown('KeyD') ? 1 : 0) - (i.isDown('KeyA') ? 1 : 0),
      });
    }
    this.capturePose();
  }

  private readonly tmpPos = new Vector3();
  private readonly tmpQuat = new Quaternion();

  private frame(): void {
    const a = this.app.clock.paused ? 1 : this.app.clock.alpha;
    this.tmpPos.lerpVectors(this.prevPos, this.curPos, a);
    this.tmpQuat.slerpQuaternions(this.prevQuat, this.curQuat, a);
    this.mesh.position.copy(this.tmpPos);
    this.mesh.quaternion.copy(this.tmpQuat);
    if (this.outboard) this.outboard.rotation.y = this.physics.propulsion.steerAngle;
    const tgt = this.app.target;
    tgt.position.copy(this.tmpPos);
    tgt.heading = this.physics.heading;
    // Submit this frame's GPU water query at the current physics hull points.
    const p = this.physics.points;
    for (let k = 0; k < this.physics.pointCount; k++) {
      this.queryXZ[2 * k] = p[3 * k];
      this.queryXZ[2 * k + 1] = p[3 * k + 2];
    }
    if (!this.deterministic) this.query.submit(this.queryXZ, this.physics.pointCount, this.app.renderTime, this.app.origin.x, this.app.origin.z);
    // Sun light for the boat (same irradiance as the water BRDF).
    const env = this.app.env;
    const irr = env.sunIrradiance;
    const m = Math.max(irr.r, irr.g, irr.b, 1e-6);
    this.sun.color.setRGB(irr.r / m, irr.g / m, irr.b / m);
    this.sun.intensity = m;
    this.sun.position.copy(env.sunDirection).multiplyScalar(50).add(this.tmpPos);
    this.sun.target.position.copy(this.tmpPos);
    this.app.boatHud = {
      speedKn: this.physics.speed * 1.94384,
      throttle: this.physics.propulsion.throttle,
      headingDeg: (this.physics.heading * 180) / Math.PI,
    };
    this.app.waterQueryStatus = this.deterministic ? this.cpuWater.status() : this.provider.status();
  }

  private hudLine(): string {
    const ph = this.physics;
    const f = ph.forces;
    return `<span class="k">Hull</span> V ${f.displacedVolume.toFixed(2)} m³ · wet ${f.wettedArea.toFixed(1)} m² · pitch ${((ph.pitch * 180) / Math.PI).toFixed(1)}° · roll ${((-ph.roll * 180) / Math.PI).toFixed(1)}° · thrust ${(ph.propulsion.thrust / 1000).toFixed(1)} kN · helm ${((ph.propulsion.steerAngle * 180) / Math.PI).toFixed(0)}°`;
  }

  dispose(): void {
    this.query.dispose();
    this.physics.dispose();
  }
}
