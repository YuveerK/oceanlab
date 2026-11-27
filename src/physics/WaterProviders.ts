/**
 * Water sample providers for rigid-body physics.
 *   - FlatWater: η = 0 (tests, calm-water checks).
 *   - CpuWater: WaterSampler (top spectral modes; deterministic but captures only part of the
 *     variance — see WaterSampler docs). Used before the first GPU result and in deterministic mode.
 *   - GpuQueryWater: newest GpuWaterQuery result, extrapolated to the physics time/position:
 *       η(x, t) ≈ η_q + ∂η/∂t (t − t_q) + ∇η · (x − x_q)
 *     Falls back to CpuWater when no result exists or it is older than `maxAge`.
 */
import { makeWaterSample, type WaterSampler } from '../ocean/WaterSampler';
import { QUERY_STRIDE, type GpuWaterQuery } from './GpuWaterQuery';

export interface WaterProvider {
  readonly name: string;
  /** Sample `count` world points (xyz interleaved) at time t. Writes height[i] and velocity[3i..]. */
  sample(points: Float64Array, count: number, t: number, height: Float64Array, velocity: Float64Array): void;
  /** Short status string for the HUD. */
  status(): string;
}

export class FlatWater implements WaterProvider {
  readonly name = 'flat';
  sample(_p: Float64Array, count: number, _t: number, height: Float64Array, velocity: Float64Array): void {
    height.fill(0, 0, count);
    velocity.fill(0, 0, 3 * count);
  }
  status(): string {
    return 'flat';
  }
}

export class CpuWater implements WaterProvider {
  readonly name = 'cpu';
  private readonly tmp = makeWaterSample();
  constructor(
    private readonly sampler: WaterSampler,
    private readonly origin: { x: number; z: number },
  ) {}
  sample(p: Float64Array, count: number, t: number, height: Float64Array, velocity: Float64Array): void {
    for (let i = 0; i < count; i++) {
      const s = this.sampler.sample(p[3 * i] + this.origin.x, p[3 * i + 2] + this.origin.z, t, this.tmp);
      height[i] = s.height;
      velocity[3 * i] = s.velocity.x;
      velocity[3 * i + 1] = s.velocity.y;
      velocity[3 * i + 2] = s.velocity.z;
    }
  }
  status(): string {
    return `CPU (${(this.sampler.capturedVarianceFraction * 100).toFixed(0)}% of variance)`;
  }
}

export class GpuQueryWater implements WaterProvider {
  readonly name = 'gpu';
  /** Results are queried at predicted positions (BoatSystem) and extrapolated in time with ∂η/∂t,
   * so they stay usable for long-period waves well beyond one readback. */
  maxAge = 0.4;
  private lastMode: 'gpu' | 'fallback' = 'fallback';
  private lastAge = 0;
  constructor(
    private readonly query: GpuWaterQuery,
    private readonly fallback: WaterProvider,
    private readonly origin: { x: number; z: number },
  ) {}

  sample(p: Float64Array, count: number, t: number, height: Float64Array, velocity: Float64Array): void {
    const r = this.query.latest;
    if (!r || r.count < count || t - r.time > this.maxAge || t - r.time < -0.05) {
      this.lastMode = 'fallback';
      this.fallback.sample(p, count, t, height, velocity);
      return;
    }
    this.lastMode = 'gpu';
    const dt = t - r.time;
    this.lastAge = dt;
    // Query positions were in the scene frame of r.origin; convert to the current frame.
    const ox = r.originX - this.origin.x;
    const oz = r.originZ - this.origin.z;
    const d = r.data;
    // A displaced hull needs fresh water, not heights from its old location.
    // Fall back for the complete hull to avoid discontinuities between panels.
    for (let i = 0; i < count; i++) {
      const dx = p[3 * i] - (r.positions[2 * i] + ox);
      const dz = p[3 * i + 2] - (r.positions[2 * i + 1] + oz);
      const o = QUERY_STRIDE * i;
      let valid = true;
      for (let j = 0; j < QUERY_STRIDE; j++) valid &&= Number.isFinite(d[o + j]);
      if (dx * dx + dz * dz > 2.25 || !valid) {
        this.lastMode = 'fallback';
        this.fallback.sample(p, count, t, height, velocity);
        return;
      }
    }
    for (let i = 0; i < count; i++) {
      const o = QUERY_STRIDE * i;
      const dx = p[3 * i] - (r.positions[2 * i] + ox);
      const dz = p[3 * i + 2] - (r.positions[2 * i + 1] + oz);
      const eta = d[o];
      const sx = d[o + 1];
      const sz = d[o + 2];
      const et = d[o + 3];
      height[i] = eta + et * dt + sx * dx + sz * dz;
      velocity[3 * i] = d[o + 4];
      velocity[3 * i + 1] = d[o + 7];
      velocity[3 * i + 2] = d[o + 5];
    }
  }

  status(): string {
    const q = this.query;
    return this.lastMode === 'gpu'
      ? `GPU (age ${(this.lastAge * 1000).toFixed(0)} ms, readback ${q.latest?.latencyMs.toFixed(1) ?? '?'} ms)`
      : `CPU fallback (${this.fallback.status()})`;
  }
}
