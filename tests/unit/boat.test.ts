import { beforeAll, describe, expect, it } from 'vitest';
import RAPIER from '@dimforge/rapier3d-compat';
import { BoatPhysics } from '../../src/physics/BoatPhysics';
import { CpuWater, FlatWater, type WaterProvider } from '../../src/physics/WaterProviders';
import { WaterSampler } from '../../src/ocean/WaterSampler';
import { DEFAULT_CASCADES, buildCascadeSpectrum } from '../../src/ocean/Spectrum';
import { SEA_STATES } from '../../src/presets/SeaStates';
import { RHO_WATER } from '../../src/physics/Hydrodynamics';

beforeAll(async () => {
  await RAPIER.init();
});

const idle = { throttleUp: false, throttleDown: false, neutral: false, steer: 0 };
const DT = 1 / 60;

function run(b: BoatPhysics, seconds: number, c = idle, each?: (t: number) => void) {
  const n = Math.round(seconds / DT);
  for (let i = 0; i < n; i++) {
    b.step(DT, c);
    each?.(i * DT);
  }
}

describe('boat rigid body on flat water (Rapier)', () => {
  it('integrates the requested elapsed time when airborne, with no water forces or thrust', () => {
    for (const dt of [1 / 30, 1 / 60, 1 / 120]) {
      const b = new BoatPhysics(RAPIER, new FlatWater());
      b.body.setTranslation({ x: 0, y: 20, z: 0 }, true);
      for (let i = 0; i < Math.round(0.5 / dt); i++) b.step(dt, { ...idle, throttleUp: true });
      expect(b.state.linvel[1]).toBeCloseTo(-9.81 * 0.5, 3);
      expect(b.forces.wettedArea).toBe(0);
      expect(b.propulsion.thrust).toBe(0);
      expect(b.time).toBeCloseTo(0.5);
      b.reset(0, 0, 0);
      expect(b.time).toBe(0);
      b.dispose();
    }
  });

  it('settles at hydrostatic equilibrium: displaced volume → m/ρ, level, at rest', () => {
    const b = new BoatPhysics(RAPIER, new FlatWater());
    run(b, 20);
    const vol = b.forces.displacedVolume;
    const target = b.config.mass / RHO_WATER;
    console.log(
      `settled: V=${vol.toFixed(4)} m³ (target ${target.toFixed(4)}), y=${b.state.pos[1].toFixed(3)}, pitch=${((b.pitch * 180) / Math.PI).toFixed(2)}°, roll=${((b.roll * 180) / Math.PI).toFixed(2)}°, |v|=${Math.hypot(...b.state.linvel).toExponential(2)}`,
    );
    expect(Math.abs(vol - target) / target).toBeLessThan(0.02);
    expect(Math.abs(b.roll)).toBeLessThan(0.01);
    expect(Math.abs(b.pitch)).toBeLessThan((3 * Math.PI) / 180);
    expect(Math.hypot(...b.state.linvel)).toBeLessThan(0.01);
    b.dispose();
  });

  it('rights itself from a 25° heel and heave/roll oscillations decay', () => {
    const b = new BoatPhysics(RAPIER, new FlatWater());
    run(b, 10);
    const h = (25 * Math.PI) / 180;
    b.body.setRotation({ x: Math.sin(h / 2), y: 0, z: 0, w: Math.cos(h / 2) }, true);
    let maxLate = 0;
    run(b, 15, idle, (t) => {
      if (t > 10) maxLate = Math.max(maxLate, Math.abs(b.roll));
    });
    console.log(`roll after 10–15 s: max ${((maxLate * 180) / Math.PI).toFixed(3)}°`);
    expect(maxLate).toBeLessThan((1 * Math.PI) / 180);
    b.dispose();
  });

  it('accelerates under full throttle, reaches a bounded top speed, and planes (rises)', () => {
    const b = new BoatPhysics(RAPIER, new FlatWater());
    run(b, 5);
    const y0 = b.state.pos[1];
    const full = { ...idle, throttleUp: true };
    const speeds: string[] = [];
    run(b, 40, full, (t) => {
      if (Math.abs(t % 5) < DT / 2) speeds.push(`${t.toFixed(0)}s:${(b.speed * 1.944).toFixed(1)}kn`);
    });
    const kn = b.speed * 1.944;
    console.log(`speed history ${speeds.join(' ')}; final pitch ${((b.pitch * 180) / Math.PI).toFixed(2)}°, rise ${(b.state.pos[1] - y0).toFixed(3)} m, V=${b.forces.displacedVolume.toFixed(3)}`);
    expect(kn).toBeGreaterThan(15);
    expect(kn).toBeLessThan(55);
    expect(b.state.pos[1] - y0).toBeGreaterThan(0.02);
    expect(Number.isFinite(b.state.pos[0])).toBe(true);
    b.dispose();
  });

  it('turns to starboard with D (heading increases toward +z) and coasts down when throttle is cut', () => {
    const b = new BoatPhysics(RAPIER, new FlatWater());
    run(b, 3);
    run(b, 15, { ...idle, throttleUp: true });
    const h0 = b.heading;
    const rolls: string[] = [];
    run(b, 4, { ...idle, steer: 1 }, (t) => {
      if (Math.abs(t % 0.5) < DT / 2) rolls.push(((b.roll * 180) / Math.PI).toFixed(0));
    });
    console.log(`roll during turn (starboard-up positive): ${rolls.join(' ')}`);
    const dh = b.heading - h0;
    console.log(`turn: Δheading ${((dh * 180) / Math.PI).toFixed(1)}° in 4 s at ~${(b.speed * 1.944).toFixed(1)} kn, roll ${((b.roll * 180) / Math.PI).toFixed(1)}°`);
    expect(dh).toBeGreaterThan(0.3);
    // Planing V-hulls bank into the turn (starboard down → negative roll here), boundedly.
    expect(b.roll).toBeLessThan(0);
    expect(Math.abs(b.roll)).toBeLessThan((25 * Math.PI) / 180);
    const v0 = b.speed;
    run(b, 20, { ...idle, neutral: true });
    expect(b.speed).toBeLessThan(v0 * 0.3);
    b.dispose();
  });
});

describe('boat response to travelling waves', () => {
  it('heaves with a long swell while staying bounded and in water contact', () => {
    const amplitude = 0.35;
    const omega = 2 * Math.PI / 6;
    const k = omega * omega / 9.81;
    const water: WaterProvider = {
      name: 'analytic swell', status: () => 'analytic swell',
      sample(points, count, time, height, velocity) {
        for (let i = 0; i < count; i++) {
          const phase = k * points[3 * i] - omega * time;
          height[i] = amplitude * Math.cos(phase);
          velocity[3 * i] = amplitude * omega * Math.cos(phase);
          velocity[3 * i + 1] = amplitude * omega * Math.sin(phase);
          velocity[3 * i + 2] = 0;
        }
      },
    };
    const b = new BoatPhysics(RAPIER, water);
    let minY = Infinity, maxY = -Infinity, maxRoll = 0, maxPitch = 0;
    let squaredDraftError = 0, samples = 0;
    run(b, 30, idle, (t) => {
      if (t < 12) return;
      const y = b.state.pos[1];
      minY = Math.min(minY, y);
      maxY = Math.max(maxY, y);
      maxRoll = Math.max(maxRoll, Math.abs(b.roll));
      maxPitch = Math.max(maxPitch, Math.abs(b.pitch));
      const surface = amplitude * Math.cos(k * b.state.pos[0] - omega * b.time);
      squaredDraftError += (surface - y - 0.3) ** 2;
      samples++;
    });
    expect(maxY - minY).toBeGreaterThan(0.45);
    expect(maxY - minY).toBeLessThan(1.1);
    expect(Math.sqrt(squaredDraftError / samples)).toBeLessThan(0.15);
    expect(maxRoll).toBeLessThan(0.05);
    expect(maxPitch).toBeLessThan(0.2);
    b.dispose();
  });
});

describe('planing in short wind waves', () => {
  it('stays in water contact at full throttle in a gentle sea (no hopping)', { timeout: 120_000 }, () => {
    const sampler = new WaterSampler();
    sampler.setSpectra(DEFAULT_CASCADES.map((_, c) => buildCascadeSpectrum(SEA_STATES.gentle.state, c)));
    const b = new BoatPhysics(RAPIER, new CpuWater(sampler, { x: 0, z: 0 }));
    b.propulsion.lever = 1;
    let airborne = 0;
    let samples = 0;
    for (let i = 0; i < 22 * 60; i++) {
      b.setTime(i * DT);
      b.step(DT, idle);
      if (i * DT < 10) continue;
      samples++;
      if (b.forces.wettedArea < 0.3) airborne++;
    }
    // Before the hull-scale wave filter this was ≈ 7 % of steps clear of the water.
    expect(b.speed * 1.944).toBeGreaterThan(25);
    expect(airborne / samples).toBeLessThan(0.01);
    b.dispose();
  });
});
