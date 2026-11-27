/**
 * Outboard propulsion and steering (empirical tuning parameters, not a specific engine).
 *   - Throttle/shift lever (−1 … +1): W/S move it, Space returns it to neutral. A dog-clutch gearbox
 *     sits between lever and propeller: the engine must be at idle to shift, and passing through
 *     neutral takes `shiftDelayS` while the propeller spins down before it reverses.
 *   - Brake-to-stop driver assist: S while moving ahead (or W while moving astern) swings the lever
 *     quickly toward the opposite gear; when the boat stops the lever is held at neutral, and keeping
 *     the key held for `reverseHoldS` continues into the opposite direction.
 *   - Propeller speed follows the engine with rotational inertia (visual blades, wash strength).
 *   - Thrust: T = T_max·throttle·(1 − u_a/U_prop) (bollard-to-free-running falloff), reverse at
 *     45 % efficiency; scaled by propeller immersion (ventilation when the prop leaves the water).
 *   - Steering: the whole drive rotates by δ (±30°, rate limited); thrust is applied at the
 *     propeller, so yaw authority scales with thrust, as for a real outboard.
 *   - Lower-unit (skeg) side force: thin-foil lift ½ρ A C_Lα α |v|² with stall clamp, which gives
 *     directional stability and some steering when coasting.
 */
export interface PropulsionParams {
  maxThrustN: number;
  reverseFactor: number;
  propSpeedMs: number;
  maxSteerRad: number;
  steerRateRad: number;
  throttleRampPerS: number;
  leverRatePerS: number;
  /** Lever rate when the key opposes the boat's motion (pulling back to brake). */
  brakeLeverRatePerS: number;
  /** Engine spool-down rate (throttle per second); spool-up is `throttleRampPerS`. */
  throttleDownPerS: number;
  /** Time in neutral while the propeller stops before the opposite gear engages (s). */
  shiftDelayS: number;
  /** Key hold at rest before the brake assist lets the lever continue into the opposite gear (s). */
  reverseHoldS: number;
  /** Speed below which the brake assist considers the boat stopped (m/s). */
  stopSpeedMs: number;
  skegArea: number;
  skegLiftSlope: number;
  /** Propeller position, boat local frame. */
  propLocal: [number, number, number];
}

export const DEFAULT_PROPULSION: PropulsionParams = {
  maxThrustN: 10_000,
  reverseFactor: 0.45,
  propSpeedMs: 24,
  maxSteerRad: (30 * Math.PI) / 180,
  steerRateRad: (75 * Math.PI) / 180,
  throttleRampPerS: 0.9,
  leverRatePerS: 0.6,
  brakeLeverRatePerS: 2.5,
  throttleDownPerS: 2.5,
  shiftDelayS: 0.35,
  reverseHoldS: 0.7,
  stopSpeedMs: 0.3,
  skegArea: 0.04,
  skegLiftSlope: 3.5,
  propLocal: [-3.52, -0.32, 0],
};

/** Submerged area of a vertical propeller disk (14-inch diameter). */
export const PROP_RADIUS = 0.178;
export function propellerImmersion(depth: number, radius = PROP_RADIUS): number {
  const d = Math.min(1, Math.max(-1, depth / radius));
  return (Math.acos(-d) + d * Math.sqrt(Math.max(0, 1 - d * d))) / Math.PI;
}

export interface ControlInput {
  throttleUp: boolean;
  throttleDown: boolean;
  neutral: boolean;
  /** −1 (port) … +1 (starboard). */
  steer: number;
  /** Water-relative boat speed along its bow (m/s, + ahead); enables the brake-to-stop assist. */
  speedAhead?: number;
}

export type Gear = -1 | 0 | 1;

export class Propulsion {
  lever = 0;
  throttle = 0;
  steerAngle = 0;
  /** Last applied thrust magnitude (N, signed) for HUD / wash emitters. */
  thrust = 0;
  propImmersion = 1;
  /** Engaged gear: 1 ahead, 0 neutral, −1 astern. */
  gear: Gear = 0;
  /** Normalised propeller speed (−1 … 1, signed by rotation direction), with inertia. */
  propSpeed = 0;
  /** Engine power fraction 0 … 1 (delivered throttle magnitude). */
  private power = 0;
  private shiftTimer = 0;
  /** Brake assist: the key that brought the boat to rest, and how long it has been held since. */
  private stopHold = 0;
  private stopLatched = false;

  constructor(public params: PropulsionParams = DEFAULT_PROPULSION) {}

  reset(): void {
    this.lever = 0;
    this.throttle = 0;
    this.steerAngle = 0;
    this.thrust = 0;
    this.propImmersion = 0;
    this.gear = 0;
    this.propSpeed = 0;
    this.power = 0;
    this.shiftTimer = 0;
    this.stopHold = 0;
    this.stopLatched = false;
  }

  /** Short gear label for the HUD. */
  get gearLabel(): string {
    return this.gear > 0 ? 'F' : this.gear < 0 ? 'R' : 'N';
  }

  updateControls(c: ControlInput, dt: number): void {
    const p = this.params;
    this.updateLever(c, dt);
    // Gearbox: engage the gear the lever asks for, only at idle and after the neutral pause.
    const want: Gear = this.lever > 0.02 ? 1 : this.lever < -0.02 ? -1 : 0;
    if (want !== this.gear) {
      if (this.gear !== 0) {
        if (this.power < 0.05) {
          this.gear = 0;
          this.shiftTimer = p.shiftDelayS;
        }
      } else if (this.shiftTimer <= 0) {
        this.gear = want;
      }
    }
    this.shiftTimer = Math.max(0, this.shiftTimer - dt);
    const powerTarget = want === this.gear && this.gear !== 0 ? Math.abs(this.lever) : 0;
    const dp = powerTarget - this.power;
    this.power += dp > 0 ? Math.min(dp, p.throttleRampPerS * dt) : Math.max(dp, -p.throttleDownPerS * dt);
    this.throttle = this.gear * this.power;
    // Propeller speed: idle in gear, stopped in neutral; first-order spool (τ ≈ 0.25 s).
    const rpmTarget = this.gear * (0.12 + 0.88 * this.power);
    this.propSpeed += (rpmTarget - this.propSpeed) * (1 - Math.exp(-dt / 0.25));
    const target = Math.min(Math.max(c.steer, -1), 1) * p.maxSteerRad;
    const ds = target - this.steerAngle;
    const maxS = p.steerRateRad * dt;
    this.steerAngle += Math.min(Math.max(ds, -maxS), maxS);
  }

  /** Lever input with the brake-to-stop assist (see file header). */
  private updateLever(c: ControlInput, dt: number): void {
    const p = this.params;
    if (c.neutral) {
      this.lever = 0;
      this.stopLatched = false;
      return;
    }
    const dir = c.throttleUp && !c.throttleDown ? 1 : c.throttleDown && !c.throttleUp ? -1 : 0;
    if (dir === 0) {
      this.stopLatched = false;
      this.stopHold = 0;
      return;
    }
    const v = c.speedAhead;
    if (v === undefined) {
      this.lever = Math.min(1, Math.max(-1, this.lever + dir * p.leverRatePerS * dt));
      return;
    }
    const opposing = dir * v < -p.stopSpeedMs;
    if (opposing) {
      // Braking: swing quickly toward the opposite gear, easing off as the boat slows (full astern
      // above ~1.5 m/s) so the engine is near idle when the boat comes to rest.
      const limit = Math.min(1, Math.max(0.25, Math.abs(v) / 1.5));
      const target = dir * limit;
      const step = p.brakeLeverRatePerS * dt;
      this.lever += Math.min(Math.max(target - this.lever, -step), step);
      this.stopLatched = true;
      this.stopHold = 0;
      return;
    }
    if (this.stopLatched) {
      // The boat has stopped under this key: hold neutral, then continue after reverseHoldS.
      this.lever = 0;
      this.stopHold += dt;
      if (this.stopHold < p.reverseHoldS) return;
      this.stopLatched = false;
    }
    this.lever = Math.min(1, Math.max(-1, this.lever + dir * p.leverRatePerS * dt));
  }

  /**
   * Thrust in the boat frame. `uAxial` is the water-relative velocity of the lower unit along the
   * drive axis (m/s); `propDepth` is the propeller depth below the local surface (m).
   * Returns [fx, fz] in the boat frame (x forward, z starboard).
   */
  driveForce(uAxial: number, propDepth: number, out: [number, number]): [number, number] {
    const p = this.params;
    const imm = propellerImmersion(propDepth);
    this.propImmersion = imm;
    let t: number;
    if (this.throttle >= 0) t = p.maxThrustN * this.throttle * Math.max(0, 1 - Math.max(uAxial, 0) / p.propSpeedMs);
    else t = p.maxThrustN * p.reverseFactor * this.throttle * Math.max(0, 1 + Math.min(uAxial, 0) / (0.5 * p.propSpeedMs));
    t *= imm;
    this.thrust = t;
    const c = Math.cos(this.steerAngle);
    const s = Math.sin(this.steerAngle);
    // Drive axis a = (c, −s) in the boat frame: steering is by thrust vectoring.
    out[0] = t * c;
    out[1] = -t * s;
    return out;
  }

  /**
   * Fixed skeg side force in the boat frame (directional stability): thin-foil lift opposing the
   * lateral flow at the stern, stall-limited. `ux`, `uz` are boat-frame water-relative velocity.
   */
  skegForce(ux: number, uz: number, immersion: number): number {
    const p = this.params;
    const alpha = Math.min(Math.max(Math.atan2(uz, Math.max(Math.abs(ux), 0.5)), -0.2), 0.2);
    return -0.5 * 1025 * p.skegArea * p.skegLiftSlope * alpha * (ux * ux + uz * uz) * Math.min(1, immersion);
  }
}
