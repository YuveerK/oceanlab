import { beforeAll, it } from 'vitest';
import RAPIER from '@dimforge/rapier3d-compat';
import { BoatPhysics, DEFAULT_BOAT } from '../../src/physics/BoatPhysics';
import { FlatWater } from '../../src/physics/WaterProviders';
import { DEFAULT_PROPULSION } from '../../src/physics/Propulsion';

beforeAll(async () => {
  await RAPIER.init();
});
const DT = 1 / 60;
const deg = (r: number) => ((r * 180) / Math.PI).toFixed(1);

/** Manual diagnostic (BOAT_DIAG=1): roll/yaw histories in turns for parameter variants. */
it.skipIf(!process.env.BOAT_DIAG)('diagnostic: turn stability variants', () => {
  const variants: Array<[string, (b: BoatPhysics) => void]> = [
    ['baseline', () => {}],
    ['no skeg', (b) => (b.propulsion.params = { ...DEFAULT_PROPULSION, skegArea: 0 })],
    ['com y 0.30', (b) => ((b as unknown as { config: typeof DEFAULT_BOAT }).config.com[1] = 0.3)],
  ];
  for (const [label, mod] of variants) {
    const b = new BoatPhysics(RAPIER, new FlatWater(), { ...DEFAULT_BOAT, com: [...DEFAULT_BOAT.com] as [number, number, number] });
    mod(b);
    if (label.startsWith('com')) b.body.setAdditionalMassProperties(1500, { x: -0.75, y: 0.3, z: 0 }, { x: DEFAULT_BOAT.inertia[0], y: DEFAULT_BOAT.inertia[1], z: DEFAULT_BOAT.inertia[2] }, { x: 0, y: 0, z: 0, w: 1 }, true);
    for (let i = 0; i < 180; i++) b.step(DT, { throttleUp: false, throttleDown: false, neutral: false, steer: 0 });
    const h: string[] = [];
    for (let i = 0; i < 20 * 60; i++) {
      const t = i * DT;
      b.step(DT, { throttleUp: t < 12, throttleDown: false, neutral: false, steer: t > 12 ? 0.4 : 0 });
      if (t > 11.5 && i % 30 === 0) h.push(`${t.toFixed(1)} ${(b.speed * 1.944).toFixed(0)}kn r${deg(b.roll)} yr${deg(b.state.angvel[1])}`);
    }
    console.log(`${label}: ${h.join(' | ')}`);
    b.dispose();
  }
});
