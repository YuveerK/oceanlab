import { describe, expect, it } from 'vitest';
import { sideSprayVelocity } from '../../src/spray/SprayKinematics';
import { quatToMatrix } from '../../src/physics/Hydrodynamics';

describe('side spray follows the hull frame', () => {
  it.each([0, Math.PI / 2, Math.PI, -Math.PI / 2])('emits opposite outward sheets at heading %s', (heading) => {
    const R = quatToMatrix(0, -Math.sin(heading / 2), 0, Math.cos(heading / 2), new Float64Array(9));
    const velocity: [number, number, number] = [16 * Math.cos(heading), 0, 16 * Math.sin(heading)];
    const port = sideSprayVelocity(R, velocity, -1, 16, 0);
    const starboard = sideSprayVelocity(R, velocity, 1, 16, 0);
    const transverse = (v: number[]) => v[0] * R[2] + v[2] * R[8];
    expect(transverse(port)).toBeLessThan(-2);
    expect(transverse(starboard)).toBeGreaterThan(2);
    expect(transverse(port)).toBeCloseTo(-transverse(starboard));
    expect(port[1]).toBeCloseTo(starboard[1]);
  });
});
