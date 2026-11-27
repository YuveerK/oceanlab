import { describe, expect, it } from 'vitest';
import { PROP_RADIUS, Propulsion, propellerImmersion } from '../../src/physics/Propulsion';

describe('propeller water contact', () => {
  it('uses submerged disk area through the waterline', () => {
    expect(propellerImmersion(-PROP_RADIUS)).toBe(0);
    expect(propellerImmersion(0)).toBeCloseTo(0.5);
    expect(propellerImmersion(PROP_RADIUS)).toBe(1);
    for (const d of [0.01, 0.08, 0.16]) {
      expect(propellerImmersion(d) + propellerImmersion(-d)).toBeCloseTo(1);
    }
  });

  it('loses thrust when airborne and recovers progressively on re-entry', () => {
    const p = new Propulsion();
    const out: [number, number] = [0, 0];
    p.throttle = 1;
    expect(p.driveForce(0, -0.2, out)[0]).toBe(0);
    expect(p.driveForce(0, 0, out)[0]).toBeCloseTo(p.params.maxThrustN / 2);
    expect(p.driveForce(0, 0.2, out)[0]).toBeCloseTo(p.params.maxThrustN);
  });
});

describe('gearbox and brake-to-stop controls', () => {
  const keys = { throttleUp: false, throttleDown: false, neutral: false, steer: 0 };
  const DT = 1 / 60;

  it('only shifts at idle and pauses in neutral before reversing the propeller', () => {
    const p = new Propulsion();
    p.lever = 1;
    for (let i = 0; i < 120; i++) p.updateControls(keys, DT);
    expect(p.gear).toBe(1);
    expect(p.throttle).toBeCloseTo(1);
    p.lever = -1;
    let sawNeutral = 0;
    let reversedAt = -1;
    for (let i = 0; i < 120; i++) {
      p.updateControls(keys, DT);
      if (p.gear === 0) sawNeutral += DT;
      if (p.gear === -1 && reversedAt < 0) reversedAt = i * DT;
      // Never in gear with the engine above idle across a direction change.
      if (p.gear === -1 && reversedAt === i * DT) expect(Math.abs(p.throttle)).toBeLessThan(0.05);
    }
    expect(sawNeutral).toBeGreaterThanOrEqual(p.params.shiftDelayS - DT);
    expect(reversedAt).toBeGreaterThan(0.3);
    expect(p.propSpeed).toBeLessThan(0);
  });

  it('S brakes to neutral at rest, then reverses only while still held', () => {
    const p = new Propulsion();
    p.lever = 1;
    for (let i = 0; i < 120; i++) p.updateControls({ ...keys, speedAhead: 15 }, DT);
    // Braking from speed: lever swings to full astern quickly.
    for (let i = 0; i < 30; i++) p.updateControls({ ...keys, throttleDown: true, speedAhead: 15 }, DT);
    expect(p.lever).toBeLessThan(-0.2);
    // Boat has stopped: the lever is held at neutral...
    p.updateControls({ ...keys, throttleDown: true, speedAhead: 0 }, DT);
    expect(p.lever).toBe(0);
    for (let i = 0; i < 20; i++) p.updateControls({ ...keys, throttleDown: true, speedAhead: 0 }, DT);
    expect(p.lever).toBe(0);
    // ...until the key has been held for reverseHoldS, then it continues into reverse.
    for (let i = 0; i < 60; i++) p.updateControls({ ...keys, throttleDown: true, speedAhead: 0 }, DT);
    expect(p.lever).toBeLessThan(0);
  });
});
