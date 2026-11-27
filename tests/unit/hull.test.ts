import { describe, expect, it } from 'vitest';
import { buildPanelMesh, meshVolume } from '../../src/physics/HullGeometry';
import {
  computeHullForces,
  DEFAULT_HYDRO,
  makeHullForces,
  quatToMatrix,
  RHO_WATER,
  GRAVITY_ACC,
  transformPoint,
  type BodyState,
} from '../../src/physics/Hydrodynamics';

const mesh = buildPanelMesh();
const nv = mesh.vertices.length / 3;
const MASS = 1500;

function state(y: number, heelRad = 0, pitchRad = 0, com: [number, number, number] = [0, 0, 0]): BodyState {
  // heel about x (roll), pitch about z
  const qRoll = [Math.sin(heelRad / 2), 0, 0, Math.cos(heelRad / 2)];
  const qPitch = [0, 0, Math.sin(pitchRad / 2), Math.cos(pitchRad / 2)];
  // q = qPitch * qRoll
  const [ax, ay, az, aw] = qPitch;
  const [bx, by, bz, bw] = qRoll;
  const q = [aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw, aw * bw - ax * bx - ay * by - az * bz];
  const R = quatToMatrix(q[0], q[1], q[2], q[3], new Float64Array(9));
  const s: BodyState = { R, pos: [0, y, 0], com: [0, 0, 0], linvel: [0, 0, 0], angvel: [0, 0, 0] };
  const c = new Float64Array(3);
  transformPoint(s, com[0], com[1], com[2], c, 0);
  s.com = [c[0], c[1], c[2]];
  return s;
}

function forces(s: BodyState) {
  const wv = new Float64Array(3 * nv);
  for (let i = 0; i < nv; i++) transformPoint(s, mesh.vertices[3 * i], mesh.vertices[3 * i + 1], mesh.vertices[3 * i + 2], wv, 3 * i);
  const water = { height: new Float64Array(nv), velocity: new Float64Array(3 * nv) };
  return computeHullForces(mesh.indices, wv, water, s, DEFAULT_HYDRO, makeHullForces());
}

function equilibriumY(): number {
  let lo = -1.5;
  let hi = 0.5;
  for (let i = 0; i < 60; i++) {
    const mid = (lo + hi) / 2;
    const v = forces(state(mid)).displacedVolume;
    if (v > MASS / RHO_WATER) lo = mid;
    else hi = mid;
  }
  return (lo + hi) / 2;
}

describe('hull geometry and hydrostatics', () => {
  it('partially wet panels use flow interpolated at their submerged centroid', () => {
    const s = state(0);
    s.linvel = [3, -1, 0.5];
    const indices = new Uint16Array([0, 1, 2]);
    const original = new Float64Array([0, -1, 0, 2, 1, 0, 0, 1, 2]);
    const clipped = new Float64Array([0, -1, 0, 1, 0, 0, 0, 0, 1]);
    const height = new Float64Array(3);
    const a = computeHullForces(indices, original, { height, velocity: new Float64Array([0, 0, 0, 2, 0, 0, 0, 0, 2]) }, s, DEFAULT_HYDRO, makeHullForces());
    const b = computeHullForces(indices, clipped, { height, velocity: new Float64Array([0, 0, 0, 1, 0, 0, 0, 0, 1]) }, s, DEFAULT_HYDRO, makeHullForces());
    for (let i = 0; i < 3; i++) {
      expect(a.force[i]).toBeCloseTo(b.force[i], 6);
      expect(a.torque[i]).toBeCloseTo(b.torque[i], 6);
    }
  });

  it('hydrodynamic forces depend on relative motion, not the world reference frame', () => {
    const s = state(-0.3, 0.1, 0.04);
    const vertices = new Float64Array(3 * nv);
    for (let i = 0; i < nv; i++) transformPoint(s, mesh.vertices[3 * i], mesh.vertices[3 * i + 1], mesh.vertices[3 * i + 2], vertices, 3 * i);
    const water = { height: new Float64Array(nv), velocity: new Float64Array(3 * nv) };
    s.linvel = [8, -0.2, 1];
    const a = computeHullForces(mesh.indices, vertices, water, s, DEFAULT_HYDRO, makeHullForces());
    const current = [5, 0.1, -2];
    s.linvel = s.linvel.map((v, i) => v + current[i]) as [number, number, number];
    for (let i = 0; i < nv; i++) water.velocity.set(current, 3 * i);
    const b = computeHullForces(mesh.indices, vertices, water, s, DEFAULT_HYDRO, makeHullForces());
    for (let i = 0; i < 3; i++) {
      expect(b.force[i]).toBeCloseTo(a.force[i], 6);
      expect(b.torque[i]).toBeCloseTo(a.torque[i], 6);
    }
  });

  it('panel mesh is closed and outward oriented (positive enclosed volume, matches fully-submerged buoyancy)', () => {
    const vol = meshVolume(mesh);
    expect(vol).toBeGreaterThan(4);
    expect(vol).toBeLessThan(12);
    // Fully submerged: pressure integral must equal ρ g V_total (Archimedes) to rounding.
    const f = forces(state(-5));
    expect(f.displacedVolume).toBeCloseTo(vol, 6);
    expect(Math.abs(f.hydrostatic[0]) + Math.abs(f.hydrostatic[2])).toBeLessThan(1e-6 * RHO_WATER * GRAVITY_ACC * vol);
    console.log(`hull enclosed volume ${vol.toFixed(3)} m³, reserve buoyancy ${(vol / (MASS / RHO_WATER)).toFixed(2)}×`);
  });

  it('floats at a plausible draft for 1500 kg (displaced volume = m/ρ ≈ 1.46 m³)', () => {
    const y = equilibriumY();
    const f = forces(state(y));
    expect(f.displacedVolume).toBeCloseTo(MASS / RHO_WATER, 3);
    const draft = -y; // keel at transom is local y = 0
    expect(draft).toBeGreaterThan(0.15);
    expect(draft).toBeLessThan(0.5);
    // Longitudinal centre of buoyancy (x of the vertical force line).
    const lcb = f.torque[2] / f.hydrostatic[1];
    console.log(`equilibrium draft ${draft.toFixed(3)} m, wetted area ${f.wettedArea.toFixed(2)} m², LCB x = ${lcb.toFixed(3)} m`);
    expect(lcb).toBeGreaterThan(-1.5);
    expect(lcb).toBeLessThan(0.5);
  });

  it('heel and pitch produce restoring moments about a CoM placed over the centre of buoyancy', () => {
    const y = equilibriumY();
    const f0 = forces(state(y));
    const lcb = f0.torque[2] / f0.hydrostatic[1];
    const com: [number, number, number] = [lcb, 0.45, 0];
    for (const heel of [5, 15, 30]) {
      const h = (heel * Math.PI) / 180;
      const f = forces(state(y, h, 0, com));
      // Positive heel (rotation about +x) must produce a negative x-torque (restoring).
      expect(f.torque[0]).toBeLessThan(0);
      const gz = -f.torque[0] / f.hydrostatic[1];
      console.log(`heel ${heel}°: righting arm GZ ≈ ${gz.toFixed(3)} m`);
    }
    const p = (4 * Math.PI) / 180;
    const fp = forces(state(y, 0, p, com));
    expect(fp.torque[2]).toBeLessThan(0);
    const fm = forces(state(y, 0, -p, com));
    expect(fm.torque[2]).toBeGreaterThan(0);
  });

  it('dynamic pressure lifts a planing bottom moving forward with bow-up trim', () => {
    const y = equilibriumY();
    const s = state(y + 0.12, 0, (3 * Math.PI) / 180);
    s.linvel = [12, 0, 0];
    const f = forces(s);
    const statics = forces(state(y + 0.12, 0, (3 * Math.PI) / 180));
    const lift = f.force[1] - statics.force[1];
    const drag = -f.force[0];
    console.log(`12 m/s, 3° trim: dynamic lift ${(lift / 1000).toFixed(2)} kN, drag ${(drag / 1000).toFixed(2)} kN`);
    expect(lift).toBeGreaterThan(0);
    expect(drag).toBeGreaterThan(0);
  });
});
