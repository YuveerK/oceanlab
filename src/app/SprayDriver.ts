/**
 * Spray emitters from the boat state (visual model; thresholds and rates are artistic tuning):
 *   - bow sheets: along the forward edge of the wetted footprint, scaled by speed and by bow
 *     slamming (downward bow velocity relative to the water surface);
 *   - rooster tail behind the outboard at planing speed and high thrust;
 *   - click splashes.
 * Particle sprites represent droplet clusters, not individual droplets.
 */
import { Vector3 } from 'three/webgpu';
import { Random } from '../core/Random';
import { SpraySystem } from '../spray/SpraySystem';
import { sideSprayVelocity } from '../spray/SprayKinematics';
import { chineHalfBreadth } from '../physics/HullGeometry';
import type { App } from './App';
import type { BoatSystem } from './BoatSystem';

const smooth = (a: number, b: number, x: number) => {
  const t = Math.min(Math.max((x - a) / (b - a), 0), 1);
  return t * t * (3 - 2 * t);
};

export class SprayDriver {
  readonly spray: SpraySystem;
  /** Bow spray particles per second at full intensity. */
  bowRate = 18000;
  roosterRate = 2600;
  /** Quality-preset multiplier on all emission rates. */
  rateScale = 1;
  /** Transom-corner (quarter) spray particles per second at full intensity. */
  quarterRate = 20000;
  private quarterAcc = 0;
  /** Backing-down transom spray particles per second at full intensity. */
  brakeRate = 7000;
  /** Breaking bow-wave crest sheets, particles per second at full intensity. */
  crestRate = 2200;
  private crestAcc = 0;
  /** Seeded (reset with the simulation) so deterministic captures repeat exactly. */
  private rng = new Random(0x5eed);
  private brakeAcc = 0;
  private bowAcc = 0;
  private roosterAcc = 0;
  private readonly o = new Vector3();
  private readonly a = new Vector3();
  private readonly v = new Vector3();

  constructor(
    private readonly app: App,
    private readonly boat: BoatSystem,
  ) {
    const foam = app.wake.foam;
    this.spray = new SpraySystem(app.renderer, app.cascades, app.wake.solver, app.wake.localInputs, 65536, { buffer: foam.deposit, n: foam.n, size: foam.size });
    this.spray.addTo(app.scene);
    // Not in the planar water reflection (layer 1, see App).
    this.spray.sprite.layers.set(1);
    app.stepHooks.push((dt) => this.step(dt));
    app.frameHooks.push(() => this.frame());
    app.resetHooks.push(() => {
      this.bowAcc = this.roosterAcc = this.quarterAcc = this.brakeAcc = this.crestAcc = 0;
      this.rng = new Random(0x5eed);
      this.spray.reset();
    });
    app.wake.onImpulse = (x, z) => this.splash(x, z);
    app.hudHooks.push(() => `<span class="k">Spray</span> ${this.spray.capacity.toLocaleString()} pool · ${this.spray.spawned.toLocaleString()} spawned`);
  }

  private local(R: ArrayLike<number>, p: ArrayLike<number>, lx: number, ly: number, lz: number, out: Vector3): Vector3 {
    return out.set(
      p[0] + R[0] * lx + R[1] * ly + R[2] * lz,
      p[1] + R[3] * lx + R[4] * ly + R[5] * lz,
      p[2] + R[6] * lx + R[7] * ly + R[8] * lz,
    );
  }

  private step(dt: number): void {
    const ph = this.boat.physics;
    const s = ph.state;
    const R = s.R;
    const U = ph.speed;
    const nv = ph.pointCount - 1;
    // Forward-most wetted hull vertex → bow contact station; also its slamming velocity.
    let bowX = -Infinity;
    let slam = 0;
    for (let i = 0; i < nv; i++) {
      const px = ph.points[3 * i];
      const py = ph.points[3 * i + 1];
      const pz = ph.points[3 * i + 2];
      if (ph.waterHeight[i] - py < -0.02) continue;
      const dx = px - s.pos[0];
      const dy = py - s.pos[1];
      const dz = pz - s.pos[2];
      const lx = R[0] * dx + R[3] * dy + R[6] * dz;
      if (lx > bowX) {
        bowX = lx;
        // Point velocity v + ω × r relative to the water's vertical velocity.
        const rx = px - s.com[0];
        const rz = pz - s.com[2];
        const w = s.angvel;
        const vy = s.linvel[1] + (w[2] * rx - w[0] * rz);
        slam = Math.max(0, -(vy - ph.waterVelocity[3 * i + 1]) - 0.4);
      }
    }
    const emitterVelocity = new Vector3(...s.linvel);
    const plane = this.app.wake.solver.uPlane.value;
    const waterY = (p: Vector3) => plane.x + plane.y * (p.x - s.pos[0]) + plane.z * (p.z - s.pos[2]);
    if (bowX > -2.5 && (U > 3 || slam > 0.4)) {
      const intensity = smooth(3.5, 13, U) * 0.7 + Math.min(slam / 2.5, 1.5);
      this.bowAcc += this.bowRate * this.rateScale * intensity * dt;
      const count = Math.floor(this.bowAcc);
      this.bowAcc -= count;
      if (count > 0) {
        for (const side of [1, -1]) {
          const x0 = Math.min(bowX, 2.6);
          // The spray root runs aft along the chine from the stagnation line; emit along ~2.6 m.
          const x1 = Math.max(x0 - 2.6, -2.4);
          this.local(R, s.pos, x0, 0, side * Math.max(0.15, chineHalfBreadth(x0) * 1.03), this.o);
          this.local(R, s.pos, x1, 0, side * chineHalfBreadth(x1) * 1.05, this.a);
          this.o.y = waterY(this.o) + 0.05;
          this.a.y = waterY(this.a) + 0.05;
          this.a.sub(this.o);
          this.v.set(...sideSprayVelocity(R, s.linvel, side, U, slam));
          this.spray.emit({ origin: this.o.clone(), axis: this.a.clone(), velocity: this.v.clone(), emitterVelocity, jitter: 0.025 * U + 0.2, count: count / 2, life: 0.95, size: 0.016, sheetFraction: 0.12, breakupS: 0.22 });
        }
      }
    }
    // Transom-corner spray: the flow along the bottom separates from the chines at the transom and
    // throws an outward/upward sheet that falls into the quarter waves (the white "wings" seen from
    // the stern of a planing boat). Emitted along the aft 0.8 m of each chine.
    const quarter = smooth(5, 14, U) * Math.min(1, ph.forces.wettedArea / 1.5);
    if (quarter > 0.01) {
      this.quarterAcc += this.quarterRate * this.rateScale * quarter * dt;
      const count = Math.floor(this.quarterAcc);
      this.quarterAcc -= count;
      if (count > 1) {
        for (const side of [1, -1]) {
          this.local(R, s.pos, -2.95, 0, side * chineHalfBreadth(-2.95) * 1.04, this.o);
          this.local(R, s.pos, -2.15, 0, side * chineHalfBreadth(-2.15) * 1.04, this.a);
          this.o.y = waterY(this.o) + 0.04;
          this.a.y = waterY(this.a) + 0.04;
          this.a.sub(this.o);
          const out = side * (0.12 * U + 1.0);
          this.v.set(
            s.linvel[0] * 0.7 + R[2] * out,
            0.09 * U + 1.0,
            s.linvel[2] * 0.7 + R[8] * out,
          );
          this.spray.emit({ origin: this.o.clone(), axis: this.a.clone(), velocity: this.v.clone(), emitterVelocity, jitter: 0.03 * U + 0.3, count: count / 2, life: 1.2, size: 0.02, sheetFraction: 0.15, breakupS: 0.35 });
        }
      }
    }
    // Backing down at speed: the reversed prop wash meets the headway at the transom and throws a
    // short, heavy spray burst up and out around the stern.
    const brake = this.app.wake.foam.uBrake.value;
    if (brake > 0.03) {
      this.brakeAcc += this.brakeRate * this.rateScale * brake * dt;
      const count = Math.floor(this.brakeAcc);
      this.brakeAcc -= count;
      if (count > 1) {
        this.local(R, s.pos, -3.05, 0, -0.9, this.o);
        this.local(R, s.pos, -3.05, 0, 0.9, this.a);
        this.o.y = waterY(this.o) + 0.05;
        this.a.y = waterY(this.a) + 0.05;
        this.a.sub(this.o);
        this.v.set(s.linvel[0] * 0.6, 1.6 + 2.2 * brake, s.linvel[2] * 0.6);
        this.spray.emit({ origin: this.o.clone(), axis: this.a.clone(), velocity: this.v.clone(), emitterVelocity, jitter: 1.3, count, life: 0.9, size: 0.02, sheetFraction: 0.12, breakupS: 0.3 });
      }
    }
    // Breaking crests of the bow-wave arms (curling quarter waves): the same crest geometry as
    // BowWave.ts (straight-track approximation), at stations where the echelon crest is high.
    // The crest tip detaches as a sheet moving outward with the crest (≈ U·sin of the arm angle)
    // and up; it is not attached to the boat after emission.
    const bowAmp = this.app.wake.solver.uBowWave.value;
    if (bowAmp > 0.08 && U > 6) {
      this.crestAcc += this.crestRate * this.rateScale * Math.min(1, (bowAmp - 0.08) / 0.15) * dt;
      const count = Math.floor(this.crestAcc);
      this.crestAcc -= count;
      if (count > 1) {
        const plane = smooth(4, 14, U);
        const tanT = Math.tan(0.33 + (0.19 - 0.33) * plane);
        const xb = 2.4 + (0.9 - 2.4) * plane;
        const sinA = Math.sin(Math.atan(tanT));
        for (const side of [1, -1]) {
          // Pick a station on an echelon crest maximum within the breaking zone (2–9 m aft of bow).
          // Any station in the breaking zone (continuous, so sheets never stack at fixed points).
          const st = 2.5 + this.rng.next() * 6.5;
          const zc = st * tanT + 0.95;
          this.local(R, s.pos, xb - st, 0, side * zc, this.o);
          this.local(R, s.pos, xb - st - 0.8, 0, side * (zc + 0.8 * tanT), this.a);
          this.o.y = waterY(this.o) + 0.12;
          this.a.y = waterY(this.a) + 0.12;
          this.a.sub(this.o);
          const out = side * U * sinA * 0.9;
          this.v.set(R[2] * out + s.linvel[0] * 0.15, 0.9 + 0.03 * U, R[8] * out + s.linvel[2] * 0.15);
          this.spray.emit({ origin: this.o.clone(), axis: this.a.clone(), velocity: this.v.clone(), jitter: 0.35, count: count / 2, life: 0.8, size: 0.016, sheetFraction: 0.08, breakupS: 0.35 });
        }
      }
    }
    const pr = ph.propulsion;
    const thrustFrac = Math.max(pr.thrust, 0) / pr.params.maxThrustN;
    const rooster = smooth(5, 13, U) * smooth(0.08, 0.35, thrustFrac) * pr.propImmersion;
    if (rooster > 0.01) {
      this.roosterAcc += this.roosterRate * this.rateScale * rooster * dt;
      const count = Math.floor(this.roosterAcc);
      this.roosterAcc -= count;
      if (count > 0) {
        this.o.set(ph.points[3 * nv], ph.waterHeight[nv] + 0.05, ph.points[3 * nv + 2]);
        this.a.set(R[2] * 0.45, 0, R[8] * 0.45);
        this.o.addScaledVector(this.a, -0.5);
        const jet = this.app.wake.foam.uJetDir.value;
        const jetSpeed = Math.max(2, this.app.wake.foam.uJetDv.value * 0.6);
        this.v.set(s.linvel[0] * 0.55 + jet.x * jetSpeed, 0.8 + 0.035 * U, s.linvel[2] * 0.55 + jet.y * jetSpeed);
        this.spray.emit({ origin: this.o.clone(), axis: this.a.clone(), velocity: this.v.clone(), emitterVelocity, jitter: 1.1, count, life: 0.8, size: 0.014 });
      }
    }
    const sea = this.app.settings.sea;
    // U10 is measured 10 m above the sea. Dense spray is emitted in the sheltered
    // surface layer; applying full U10 here swept both side sheets downwind immediately.
    this.spray.uWind.value.set(Math.cos(sea.windDirectionRad), 0, Math.sin(sea.windDirectionRad)).multiplyScalar(sea.windSpeed10m * 0.35);
    this.spray.step(dt);
  }

  splash(x: number, z: number): void {
    const h = this.app.waterHeightApprox(x, z);
    this.spray.emit({
      origin: new Vector3(x - 0.4, h + 0.05, z),
      axis: new Vector3(0.8, 0, 0),
      velocity: new Vector3(0, 3.2, 0),
      jitter: 1.4,
      count: 350,
      life: 1.6,
      size: 0.022,
    });
  }

  private frame(): void {
    const env = this.app.env;
    this.spray.uSunDir.value.copy(env.sunDirection);
    this.spray.uSunIrr.value.copy(env.sunIrradiance);
    const sky = env.skyIrradianceEstimate;
    this.spray.uSkyIrr.value.copy(sky);
  }
}
