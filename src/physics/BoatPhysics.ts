/**
 * 6-DOF powerboat: Rapier dynamic rigid body + hull pressure integration + outboard drive.
 * Per fixed step (1/60 s, two Rapier substeps of 1/120 s for the stiff dynamic-pressure terms):
 *   sample water at every hull vertex and the propeller → hull forces (Hydrodynamics) →
 *   drive forces (Propulsion) → reset/apply force & torque → world.step().
 * Gravity is applied by Rapier only; buoyancy comes solely from the pressure integral.
 */
import type RAPIER_NS from '@dimforge/rapier3d-compat';
import { buildPanelMesh, type PanelMesh } from './HullGeometry';
import {
  computeHullForces,
  DEFAULT_HYDRO,
  makeHullForces,
  quatToMatrix,
  transformPoint,
  type BodyState,
  type HullForces,
  type HydroParams,
} from './Hydrodynamics';
import { DEFAULT_PROPULSION, Propulsion, type ControlInput } from './Propulsion';
import type { WaterProvider } from './WaterProviders';

type Rapier = typeof RAPIER_NS;

export interface BoatConfig {
  mass: number;
  /** Centre of mass in the hull frame. */
  com: [number, number, number];
  /** Principal inertia (roll about x, yaw about y, pitch about z), kg m². */
  inertia: [number, number, number];
  hydro: HydroParams;
  substeps: number;
  airDragArea: number;
  /** Empirical roll damping c0 (N·m·s) + c1·U (N·m·s per m/s). */
  rollDamping: [number, number];
}

export const DEFAULT_BOAT: BoatConfig = {
  mass: 1500,
  // Over the hydrostatic LCB (−0.80 m, tests/unit/hull.test.ts) so the boat floats near level.
  // Height ≈ chine level (engine, fuel and crew low in an open outboard boat); with a higher CoM
  // the panel model heels outward in turns, unlike real planing V-hulls.
  com: [-0.75, 0.33, 0],
  // Radii of gyration ≈ 0.35·B (roll) and 0.25·L (pitch, yaw).
  inertia: [1500 * 0.77 ** 2, 1500 * 1.5 ** 2, 1500 * 1.5 ** 2],
  hydro: DEFAULT_HYDRO,
  substeps: 2,
  airDragArea: 0.7 * 2.4,
  rollDamping: [2500, 700],
};

export class BoatPhysics {
  readonly mesh: PanelMesh;
  readonly world: RAPIER_NS.World;
  readonly body: RAPIER_NS.RigidBody;
  readonly propulsion = new Propulsion(DEFAULT_PROPULSION);
  readonly forces: HullForces = makeHullForces();
  readonly state: BodyState = {
    R: new Float64Array(9),
    pos: [0, 0, 0],
    com: [0, 0, 0],
    linvel: [0, 0, 0],
    angvel: [0, 0, 0],
  };
  /** World positions of hull vertices + propeller (last entry), xyz. */
  readonly points: Float64Array;
  readonly pointCount: number;
  readonly waterHeight: Float64Array;
  readonly waterVelocity: Float64Array;
  private readonly hullVerts: Float64Array;
  private readonly drive: [number, number] = [0, 0];
  /** Total force on the body last substep (N, world), for diagnostics. */
  readonly lastForce: [number, number, number] = [0, 0, 0];
  propDepth = 0;
  time = 0;

  constructor(
    R: Rapier,
    public water: WaterProvider,
    readonly config: BoatConfig = DEFAULT_BOAT,
  ) {
    this.mesh = buildPanelMesh();
    const nv = this.mesh.vertices.length / 3;
    this.pointCount = nv + 1;
    this.points = new Float64Array(3 * this.pointCount);
    this.hullVerts = this.points.subarray(0, 3 * nv);
    this.waterHeight = new Float64Array(this.pointCount);
    this.waterVelocity = new Float64Array(3 * this.pointCount);
    this.world = new R.World({ x: 0, y: -9.81, z: 0 });
    this.world.timestep = 1 / 60 / config.substeps;
    const desc = R.RigidBodyDesc.dynamic()
      .setCanSleep(false)
      .setAdditionalMassProperties(
        config.mass,
        { x: config.com[0], y: config.com[1], z: config.com[2] },
        { x: config.inertia[0], y: config.inertia[1], z: config.inertia[2] },
        { x: 0, y: 0, z: 0, w: 1 },
      );
    this.body = this.world.createRigidBody(desc);
    const hull = R.ColliderDesc.convexHull(this.mesh.vertices);
    if (hull) this.world.createCollider(hull.setDensity(0).setFriction(0.4), this.body);
    this.reset(0, 0, 0);
  }

  reset(x: number, z: number, heading: number): void {
    this.body.setTranslation({ x, y: -0.3, z }, true);
    const h = -heading / 2; // heading measured from +x toward +z = rotation about −y
    this.body.setRotation({ x: 0, y: Math.sin(h), z: 0, w: Math.cos(h) }, true);
    this.body.setLinvel({ x: 0, y: 0, z: 0 }, true);
    this.body.setAngvel({ x: 0, y: 0, z: 0 }, true);
    this.propulsion.reset();
    this.readState();
  }

  /** Shift for floating-origin rebasing. */
  rebase(dx: number, dz: number): void {
    const t = this.body.translation();
    this.body.setTranslation({ x: t.x - dx, y: t.y, z: t.z - dz }, true);
    this.readState();
  }

  private readState(): void {
    const t = this.body.translation();
    const q = this.body.rotation();
    const v = this.body.linvel();
    const w = this.body.angvel();
    const c = this.body.worldCom();
    const s = this.state;
    quatToMatrix(q.x, q.y, q.z, q.w, s.R);
    s.pos[0] = t.x;
    s.pos[1] = t.y;
    s.pos[2] = t.z;
    s.com[0] = c.x;
    s.com[1] = c.y;
    s.com[2] = c.z;
    s.linvel[0] = v.x;
    s.linvel[1] = v.y;
    s.linvel[2] = v.z;
    s.angvel[0] = w.x;
    s.angvel[1] = w.y;
    s.angvel[2] = w.z;
    const mv = this.mesh.vertices;
    const nv = mv.length / 3;
    for (let i = 0; i < nv; i++) transformPoint(s, mv[3 * i], mv[3 * i + 1], mv[3 * i + 2], this.points, 3 * i);
    const pl = this.propulsion.params.propLocal;
    transformPoint(s, pl[0], pl[1], pl[2], this.points, 3 * nv);
  }

  step(dt: number, controls: ControlInput): void {
    this.propulsion.updateControls(controls, dt);
    const sub = this.config.substeps;
    const h = dt / sub;
    for (let k = 0; k < sub; k++) {
      this.time += h;
      this.water.sample(this.points, this.pointCount, this.time, this.waterHeight, this.waterVelocity);
      const f = computeHullForces(this.mesh.indices, this.hullVerts, { height: this.waterHeight, velocity: this.waterVelocity }, this.state, this.config.hydro, this.forces);
      const F = [f.force[0], f.force[1], f.force[2]];
      const T = [f.torque[0], f.torque[1], f.torque[2]];
      this.addDrive(F, T);
      this.addAirDrag(F);
      this.addRollDamping(T, f.wettedArea);
      this.body.resetForces(true);
      this.body.resetTorques(true);
      this.body.addForce({ x: F[0], y: F[1], z: F[2] }, true);
      this.body.addTorque({ x: T[0], y: T[1], z: T[2] }, true);
      this.lastForce[0] = F[0];
      this.lastForce[1] = F[1];
      this.lastForce[2] = F[2];
      this.world.step();
      this.readState();
    }
  }

  /** Time origin for water sampling (simulation time at the start of the next step). */
  setTime(t: number): void {
    this.time = t;
  }

  private addDrive(F: number[], T: number[]): void {
    const s = this.state;
    const R = s.R;
    const nv = this.mesh.vertices.length / 3;
    const px = this.points[3 * nv];
    const py = this.points[3 * nv + 1];
    const pz = this.points[3 * nv + 2];
    this.propDepth = this.waterHeight[nv] - py;
    // Point velocity relative to water, in the boat frame.
    const lx = px - s.com[0], ly = py - s.com[1], lz = pz - s.com[2];
    const [wx, wy, wz] = s.angvel;
    const vx = s.linvel[0] + wy * lz - wz * ly - this.waterVelocity[3 * nv];
    const vy = s.linvel[1] + wz * lx - wx * lz - this.waterVelocity[3 * nv + 1];
    const vz = s.linvel[2] + wx * ly - wy * lx - this.waterVelocity[3 * nv + 2];
    // Boat-frame components: local = Rᵀ v
    const bx = R[0] * vx + R[3] * vy + R[6] * vz;
    const bz = R[2] * vx + R[5] * vy + R[8] * vz;
    const st = this.propulsion.steerAngle;
    const c = Math.cos(st);
    const sn = Math.sin(st);
    const uA = bx * c - bz * sn;
    const uL = bx * sn + bz * c;
    const [fxT, fzT] = this.propulsion.driveForce(uA, this.propDepth, this.drive);
    // Gearcase side force acts along the drive's lateral axis l = (sin δ, cos δ).
    const side = this.propulsion.skegForce(uA, uL, this.propulsion.propImmersion);
    this.applyBodyForce(fxT, fzT, lx, ly, lz, F, T);
    // The gearcase side force is applied at CoM height (yaw authority kept, roll moment omitted):
    // the panel model lacks the roll damping of a real planing hull and the full moment arm
    // drives an unphysical roll–yaw oscillation (tests/unit/boat.diag.test.ts). Documented limitation.
    const dy = this.config.com[1] - this.propulsion.params.propLocal[1];
    this.applyBodyForce(side * sn, side * c, lx + R[1] * dy, ly + R[4] * dy, lz + R[7] * dy, F, T);
  }

  /** Add a boat-frame horizontal force (fxB, 0, fzB) at world lever arm l (from the CoM). */
  private applyBodyForce(fxB: number, fzB: number, lx: number, ly: number, lz: number, F: number[], T: number[]): void {
    const R = this.state.R;
    const fx = R[0] * fxB + R[2] * fzB;
    const fy = R[3] * fxB + R[5] * fzB;
    const fz = R[6] * fxB + R[8] * fzB;
    F[0] += fx;
    F[1] += fy;
    F[2] += fz;
    T[0] += ly * fz - lz * fy;
    T[1] += lz * fx - lx * fz;
    T[2] += lx * fy - ly * fx;
  }

  /**
   * EMPIRICAL roll damping about the boat's longitudinal axis: c = (c0 + c1·U)·wetFraction.
   * Represents lift-based and eddy roll damping of a planing V-hull that the quasi-static panel
   * model under-predicts (without it, hard turns develop a roll–yaw limit cycle).
   */
  private addRollDamping(T: number[], wettedArea: number): void {
    const R = this.state.R;
    const ax = R[0], ay = R[3], az = R[6]; // boat x axis in world
    const w = this.state.angvel;
    const p = w[0] * ax + w[1] * ay + w[2] * az;
    const wet = Math.min(1, wettedArea / 6);
    const c = (this.config.rollDamping[0] + this.config.rollDamping[1] * this.speed) * wet;
    T[0] -= c * p * ax;
    T[1] -= c * p * ay;
    T[2] -= c * p * az;
  }

  private addAirDrag(F: number[]): void {
    const v = this.state.linvel;
    const sp = Math.hypot(v[0], v[2]);
    const k = -0.5 * 1.225 * this.config.airDragArea * sp;
    F[0] += k * v[0];
    F[2] += k * v[2];
  }

  get speed(): number {
    return Math.hypot(this.state.linvel[0], this.state.linvel[2]);
  }

  /** Heading (rad) of the bow: forward = (cos h, 0, sin h). */
  get heading(): number {
    return Math.atan2(this.state.R[6], this.state.R[0]);
  }

  /** Bow-up pitch (rad). */
  get pitch(): number {
    return Math.asin(Math.min(Math.max(this.state.R[3], -1), 1));
  }

  /** Roll (rad), positive when the starboard side is up. */
  get roll(): number {
    return Math.atan2(this.state.R[5], this.state.R[4]);
  }

  dispose(): void {
    this.world.free();
  }
}
