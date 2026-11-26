/**
 * Outboard propulsion and steering (empirical tuning parameters, not a specific engine).
 *   - Throttle lever: W/S move the lever (−1 … +1), Space returns it to neutral; the engine's
 *     delivered throttle follows the lever with a finite ramp rate.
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
  skegArea: 0.04,
  skegLiftSlope: 3.5,
  propLocal: [-3.52, -0.32, 0],
};

export interface ControlInput {
  throttleUp: boolean;
  throttleDown: boolean;
  neutral: boolean;
  /** −1 (port) … +1 (starboard). */
  steer: number;
}

export class Propulsion {
  lever = 0;
  throttle = 0;
  steerAngle = 0;
  /** Last applied thrust magnitude (N, signed) for HUD / wash emitters. */
  thrust = 0;
  propImmersion = 1;

  constructor(public params: PropulsionParams = DEFAULT_PROPULSION) {}

  reset(): void {
    this.lever = 0;
    this.throttle = 0;
    this.steerAngle = 0;
    this.thrust = 0;
  }

  updateControls(c: ControlInput, dt: number): void {
    const p = this.params;
    if (c.neutral) this.lever = 0;
    if (c.throttleUp) this.lever = Math.min(1, this.lever + p.leverRatePerS * dt);
    if (c.throttleDown) this.lever = Math.max(-1, this.lever - p.leverRatePerS * dt);
    const d = this.lever - this.throttle;
    const maxD = p.throttleRampPerS * dt;
    this.throttle += Math.min(Math.max(d, -maxD), maxD);
    const target = Math.min(Math.max(c.steer, -1), 1) * p.maxSteerRad;
    const ds = target - this.steerAngle;
    const maxS = p.steerRateRad * dt;
    this.steerAngle += Math.min(Math.max(ds, -maxS), maxS);
  }

  /**
   * Thrust in the boat frame. `uAxial` is the water-relative velocity of the lower unit along the
   * drive axis (m/s); `propDepth` is the propeller depth below the local surface (m).
   * Returns [fx, fz] in the boat frame (x forward, z starboard).
   */
  driveForce(uAxial: number, propDepth: number, out: [number, number]): [number, number] {
    const p = this.params;
    const imm = Math.min(Math.max((propDepth + 0.05) / 0.3, 0), 1);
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
