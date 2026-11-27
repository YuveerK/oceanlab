import { describe, expect, it, vi } from 'vitest';
import { FlatWater, GpuQueryWater } from '../../src/physics/WaterProviders';
import { GpuWaterQuery, type WaterQueryResult } from '../../src/physics/GpuWaterQuery';

function fixture() {
  const result: WaterQueryResult = {
    time: 10, originX: 0, originZ: 0, count: 2, latencyMs: 10,
    positions: new Float32Array([2, 3, 4, 5]),
    // height, world slopes, height rate, horizontal velocity, wake, vertical velocity
    data: new Float32Array([1, 0.2, -0.1, 0.5, 2, 3, 0, 0.8, 2, 0.1, 0.3, -0.5, 1, 2, 0, -0.7]),
  };
  const query = { latest: result } as GpuWaterQuery;
  const fallback = new FlatWater();
  const sample = vi.spyOn(fallback, 'sample');
  const origin = { x: 0, z: 0 };
  const provider = new GpuQueryWater(query, fallback, origin);
  const points = new Float64Array([2.5, -1, 3, 4, -1, 5]);
  const height = new Float64Array(2);
  const velocity = new Float64Array(6);
  return { result, query, origin, provider, points, height, velocity, sample };
}

describe('water query prediction', () => {
  it('extrapolates height in world space without treating height rate as orbital velocity', () => {
    const f = fixture();
    f.provider.sample(f.points, 2, 10.02, f.height, f.velocity);
    expect(f.height[0]).toBeCloseTo(1.11);
    expect(f.velocity[1]).toBeCloseTo(0.8);
    expect(f.velocity[4]).toBeCloseTo(-0.7);
    expect(f.sample).not.toHaveBeenCalled();
  });

  it('preserves samples across a floating-origin rebase', () => {
    const f = fixture();
    f.origin.x = 1024;
    f.origin.z = -1024;
    for (let i = 0; i < 2; i++) {
      f.points[3 * i] -= 1024;
      f.points[3 * i + 2] += 1024;
    }
    f.provider.sample(f.points, 2, 10.02, f.height, f.velocity);
    expect(f.height[0]).toBeCloseTo(1.11);
    expect(f.sample).not.toHaveBeenCalled();
  });

  it.each(['teleport', 'stale', 'future', 'invalid', 'missing'] as const)('uses fresh fallback water for the entire hull after %s data', (reason) => {
    const f = fixture();
    let time = 10.02;
    if (reason === 'teleport') f.points[3] += 10;
    if (reason === 'stale') time = 11;
    if (reason === 'future') time = 0;
    if (reason === 'invalid') f.result.data[9] = NaN;
    if (reason === 'missing') f.query.latest = null;
    f.provider.sample(f.points, 2, time, f.height, f.velocity);
    expect(f.sample).toHaveBeenCalledOnce();
    expect([...f.height, ...f.velocity]).toEqual(Array(8).fill(0));
  });

});
