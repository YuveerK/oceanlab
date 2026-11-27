/**
 * Wires the physical boat into the app: controls → fixed-step physics → interpolated render pose,
 * GPU water queries (submitted once per frame, consumed asynchronously), HUD and camera target.
 */
import RAPIER from '@dimforge/rapier3d-compat';
import { DirectionalLight, Matrix4, Quaternion, Vector3, type Mesh, type Object3D } from 'three/webgpu';
import { BoatPhysics } from '../physics/BoatPhysics';
import { GpuWaterQuery, type WakeQueryInputs } from '../physics/GpuWaterQuery';
import { CpuWater, GpuQueryWater, type WaterProvider } from '../physics/WaterProviders';
import { createBoatMesh, loadGltfBoat } from '../rendering/BoatMesh';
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
  private readonly propeller: Object3D | undefined;
  private readonly propellerBlur: Mesh | undefined;
  private readonly prevPos = new Vector3();
  private readonly curPos = new Vector3();
  private readonly prevQuat = new Quaternion();
  private readonly curQuat = new Quaternion();
  private readonly queryXZ: Float32Array;
  /**
   * Smoothed age (s) of the GPU water result when physics consumes it. Queries are submitted at
   * the hull points predicted this far ahead, so the result lands where the hull actually is.
   */
  private queryLead = 0.05;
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
    this.propeller = this.mesh.getObjectByName('propeller');
    this.propellerBlur = this.mesh.getObjectByName('propellerBlur') as Mesh | undefined;
    const params = new URLSearchParams(location.search);
    const boatUrl = params.get('boat');
    if (boatUrl) {
      // Optional GLTF hull: replaces the procedural visual once loaded; physics is unchanged.
      loadGltfBoat(boatUrl, Number(params.get('boatYaw') ?? 0))
        .then((model) => {
          for (const c of this.mesh.children) c.visible = false;
          this.mesh.add(model);
        })
        .catch((e) => console.warn(`GLTF boat ${boatUrl} failed to load; keeping the procedural hull.`, e));
    }
    app.scene.add(this.mesh);
    app.scene.add(this.sun);
    // Boat self-shadowing (cockpit, console, outboard). A tight ortho frustum around the hull keeps
    // the 2048² map sharp; the ocean's own shadowing of the boat is analytic (OceanMaterial).
    app.renderer.shadowMap.enabled = true;
    this.sun.castShadow = true;
    const sc = this.sun.shadow.camera;
    sc.left = -4.5;
    sc.right = 4.5;
    sc.top = 4.5;
    sc.bottom = -4.5;
    sc.near = 20;
    sc.far = 90;
    this.sun.shadow.mapSize.set(2048, 2048);
    this.sun.shadow.bias = -0.0004;
    this.sun.shadow.normalBias = 0.02;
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
    this.query.invalidate();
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
    const r = this.query.latest;
    if (r && !this.deterministic) {
      const age = Math.min(Math.max(this.physics.time - r.time, 0), 0.35);
      this.queryLead += (age - this.queryLead) * 0.1;
    }
  }

  private readonly tmpPos = new Vector3();
  private readonly maskMatrix = new Matrix4();
  private readonly tmpQuat = new Quaternion();

  private frame(): void {
    const a = this.app.clock.paused ? 1 : this.app.clock.alpha;
    this.tmpPos.lerpVectors(this.prevPos, this.curPos, a);
    this.tmpQuat.slerpQuaternions(this.prevQuat, this.curQuat, a);
    this.mesh.position.copy(this.tmpPos);
    this.mesh.quaternion.copy(this.tmpQuat);
    this.maskMatrix.makeRotationFromQuaternion(this.tmpQuat);
    this.app.wake.setMaskPose(this.tmpPos.x, this.tmpPos.y, this.tmpPos.z, this.maskMatrix.elements);
    if (this.outboard) this.outboard.rotation.y = this.physics.propulsion.steerAngle;
    if (this.propeller) {
      // Visual spin: real shaft speed (~40 rev/s at full power) is capped at 9 rev/s to avoid
      // stroboscopic wagon-wheel aliasing; the blur disc carries the impression of speed.
      const ps = this.physics.propulsion.propSpeed;
      const dtFrame = this.app.clock.paused ? 0 : this.app.clock.lockstep ? this.app.clock.step : Math.min(this.app.realDt, 0.05);
      this.propeller.rotation.x += Math.sign(ps) * Math.min(Math.abs(ps) * 40, 9) * 2 * Math.PI * dtFrame;
      const blurMat = this.propellerBlur?.material as { opacity: number } | undefined;
      if (blurMat) blurMat.opacity = Math.min(1, Math.max(0, (Math.abs(ps) - 0.15) / 0.5)) * 0.55;
    }
    const tgt = this.app.target;
    tgt.position.copy(this.tmpPos);
    tgt.heading = this.physics.heading;
    // Submit this frame's GPU water query at the hull points predicted `queryLead` ahead (rigid-body
    // velocity v + ω × r). At 35 kn the hull moves ≈ 1.3 m during a 70 ms readback; querying the
    // current points made every result fail the provider's 1.5 m distance check, so physics fell
    // back to the CPU spectral sampler (≈ 100 ms/frame with wind waves), which made frames slower
    // and readbacks older still. Prediction keeps the mismatch to the velocity-change error.
    const p = this.physics.points;
    const st = this.physics.state;
    const [vx, , vz] = st.linvel;
    const [, wy] = st.angvel;
    const lead = this.queryLead;
    for (let k = 0; k < this.physics.pointCount; k++) {
      const rx = p[3 * k] - st.com[0];
      const rz = p[3 * k + 2] - st.com[2];
      // Horizontal part of ω × r is dominated by yaw: (ωy·rz, −ωy·rx).
      this.queryXZ[2 * k] = p[3 * k] + (vx + wy * rz) * lead;
      this.queryXZ[2 * k + 1] = p[3 * k + 2] + (vz - wy * rx) * lead;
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
      gear: this.physics.propulsion.gearLabel,
      propSpeed: this.physics.propulsion.propSpeed,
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
