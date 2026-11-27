/**
 * Dense spray inherits hull motion and separates along the local port/starboard axis. At 35 kn the
 * sheet leaves at ≈ 3.5 m/s outward and ≈ 2.5 m/s upward, rising ~0.3 m: the visible spray "wings"
 * of a planing hull (artistic magnitudes, order of the spray-root jet speed × sin of deadrise).
 */
export function sideSprayVelocity(
  rotation: ArrayLike<number>,
  velocity: readonly [number, number, number],
  side: number,
  speed: number,
  slam: number,
): [number, number, number] {
  const outward = side * (0.16 * speed + 0.6);
  return [
    velocity[0] * 0.72 + rotation[2] * outward,
    0.1 * speed + 0.6 + Math.min(Math.max(slam, 0), 3) * 0.65,
    velocity[2] * 0.72 + rotation[8] * outward,
  ];
}
