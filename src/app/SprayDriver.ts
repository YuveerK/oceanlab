/**
 * Spray emitters from the boat state (visual model; thresholds and rates are artistic tuning):
 *   - bow sheets: along the forward edge of the wetted footprint, scaled by speed and by bow
 *     slamming (downward bow velocity relative to the water surface);
 *   - rooster tail behind the outboard at planing speed and high thrust;
 *   - click splashes.
 * Particle sprites represent droplet clusters, not individual droplets.
 */
import { Vector3 } from 'three/webgpu';
import { SpraySystem } from '../spray/SpraySystem';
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
  bowRate = 7000;
  roosterRate = 4000;
  private bowAcc = 0;
  private roosterAcc = 0;
  private readonly o = new Vector3();
  private readonly a = new Vector3();
  private readonly v = new Vector3();

  constructor(
    private readonly app: App,
    private readonly boat: BoatSystem,
  ) {
    this.spray = new SpraySystem(app.renderer, app.cascades, app.wake.solver);
    this.spray.addTo(app.scene);
    app.stepHooks.push((dt) => this.step(dt));
    app.frameHooks.push(() => this.frame());
    app.resetHooks.push(() => this.spray.reset());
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
    const fwdX = R[0];
    const fwdZ = R[6];
    const waterY = this.app.wake.solver.uPlane.value.x;
    if (bowX > -2.5 && U > 3) {
      const intensity = smooth(3.5, 13, U) * 0.7 + Math.min(slam / 2.5, 1.5);
      this.bowAcc += this.bowRate * intensity * dt;
      const count = Math.floor(this.bowAcc);
      this.bowAcc -= count;
      if (count > 0) {
        for (const side of [1, -1]) {
          const x0 = Math.min(bowX, 2.6);
          const x1 = x0 - 1.4;
          this.local(R, s.pos, x0, 0, side * 0.15, this.o);
          this.local(R, s.pos, x1, 0, side * chineHalfBreadth(x1) * 1.05, this.a);
          this.o.y = waterY + 0.05;
          this.a.y = waterY + 0.05;
          this.a.sub(this.o);
          // Outward lateral (starboard = +z local → world R·(0,0,1)).
          const ox = R[2] * side;
          const oz = R[8] * side;
          this.v.set(fwdX * 0.45 * U + ox * (0.3 * U + 1.5), 0.16 * U + 1.0 + 1.2 * slam, fwdZ * 0.45 * U + oz * (0.3 * U + 1.5));
          this.spray.emit({ origin: this.o.clone(), axis: this.a.clone(), velocity: this.v.clone(), jitter: 0.06 * U + 0.4, count: count / 2, life: 1.8, size: 0.032 });
        }
      }
    }
    const pr = ph.propulsion;
    const thrustFrac = Math.max(pr.thrust, 0) / pr.params.maxThrustN;
    const rooster = smooth(7, 15, U) * smooth(0.3, 0.8, thrustFrac) * pr.propImmersion;
    if (rooster > 0.01) {
      this.roosterAcc += this.roosterRate * rooster * dt;
      const count = Math.floor(this.roosterAcc);
      this.roosterAcc -= count;
      if (count > 0) {
        this.o.set(ph.points[3 * nv], waterY + 0.05, ph.points[3 * nv + 2]);
        this.a.set(R[2] * 0.3, 0, R[8] * 0.3);
        this.o.addScaledVector(this.a, -0.5);
        this.v.set(fwdX * 0.3 * U, 2.5 + 0.18 * U, fwdZ * 0.3 * U);
        this.spray.emit({ origin: this.o.clone(), axis: this.a.clone(), velocity: this.v.clone(), jitter: 0.8, count, life: 1.6, size: 0.045 });
      }
    }
    const sea = this.app.settings.sea;
    this.spray.uWind.value.set(Math.cos(sea.windDirectionRad), 0, Math.sin(sea.windDirectionRad)).multiplyScalar(sea.windSpeed10m);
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
      size: 0.06,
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
