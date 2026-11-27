/**
 * Hull–water force model (pure functions; unit-tested without Rapier).
 *
 * Hydrostatics ([R3] Arc Blanc ch. 4; Kerner 2015 "Water interaction model for boats in video
 * games"): every hull triangle is clipped against the sampled water surface using per-vertex
 * immersion h_i = η(x_i,z_i) − y_i. On each submerged sub-triangle the hydrostatic pressure
 * p = ρ g h is linear, so its force −∫p n dA = −ρ g h̄ A n and its exact centre of pressure
 * r_cp = (Σp Σr + Σ p_i r_i) / (4 Σp) are evaluated in closed form. On a closed mesh this
 * integrates to ρ g V_submerged (Archimedes) with the correct righting moments.
 *
 * Hydrodynamics (EMPIRICAL, tuned, documented in docs/implementation-status.md):
 *   - pressure on panels advancing into the water: p = ρ (½ C_p |v_rel| v_n + c_rad v_n), the
 *     quadratic term reproduces the order of magnitude of Savitsky planing lift for small trim
 *     (C_L/τ ≈ 1.25) and gives emergent dynamic lift/trim; the linear term is a radiation-like
 *     damping (≈ 25 % of critical heave damping at rest).
 *   - retreating panels: linear term plus a weak suction ½ C_s |v| v_n.
 *   - skin friction: ITTC-1957 C_F with a roughness allowance, along the tangential velocity.
 * No added mass, no spray resistance, no green water. Not CFD.
 */

export const RHO_WATER = 1025;
export const GRAVITY_ACC = 9.81;
const NU_WATER = 1.19e-6;

export interface HydroParams {
  pressureCoeff: number;
  suctionCoeff: number;
  radiationSpeed: number;
  frictionRefLength: number;
  roughnessAllowance: number;
  /** Clamp for dynamic pressure (Pa) to keep slamming bounded. */
  maxDynamicPressure: number;
}

export const DEFAULT_HYDRO: HydroParams = {
  pressureCoeff: 1.25,
  suctionCoeff: 0.02,
  radiationSpeed: 0.8,
  frictionRefLength: 5.4,
  roughnessAllowance: 0.0004,
  maxDynamicPressure: 2.5e5,
};

/** Rigid-body kinematic state in world (scene) coordinates. */
export interface BodyState {
  /** Rotation matrix (row-major 3×3) local → world. */
  R: Float64Array;
  /** Body origin in world. */
  pos: [number, number, number];
  /** Centre of mass in world. */
  com: [number, number, number];
  linvel: [number, number, number];
  angvel: [number, number, number];
}

/** Per-vertex water samples (world). */
export interface VertexWater {
  height: Float64Array;
  /** Water particle velocity (vx, vy, vz) per vertex. */
  velocity: Float64Array;
}

export interface HullForces {
  force: [number, number, number];
  torque: [number, number, number];
  hydrostatic: [number, number, number];
  displacedVolume: number;
  wettedArea: number;
  /** Area-weighted submerged centroid (world), for diagnostics/wake sources. */
  submergedCentroid: [number, number, number];
}

export function makeHullForces(): HullForces {
  return {
    force: [0, 0, 0],
    torque: [0, 0, 0],
    hydrostatic: [0, 0, 0],
    displacedVolume: 0,
    wettedArea: 0,
    submergedCentroid: [0, 0, 0],
  };
}

export function transformPoint(s: BodyState, x: number, y: number, z: number, out: Float64Array, o: number): void {
  const R = s.R;
  out[o] = s.pos[0] + R[0] * x + R[1] * y + R[2] * z;
  out[o + 1] = s.pos[1] + R[3] * x + R[4] * y + R[5] * z;
  out[o + 2] = s.pos[2] + R[6] * x + R[7] * y + R[8] * z;
}

export function ittcFriction(speed: number, length: number): number {
  const re = Math.max((speed * length) / NU_WATER, 1e5);
  const l = Math.log10(re) - 2;
  return 0.075 / (l * l);
}

// Scratch
const sub = new Float64Array(4 * 4); // up to 4 clipped vertices (x,y,z,h)
const subVelocity = new Float64Array(4 * 3);

/**
 * Compute total force and torque (about the CoM) on the hull.
 * `worldVerts` are the hull vertices already transformed to world (xyz per vertex).
 */
export function computeHullForces(
  indices: Uint16Array,
  worldVerts: Float64Array,
  water: VertexWater,
  body: BodyState,
  params: HydroParams,
  out: HullForces,
): HullForces {
  out.force.fill(0);
  out.torque.fill(0);
  out.hydrostatic.fill(0);
  out.displacedVolume = 0;
  out.wettedArea = 0;
  out.submergedCentroid.fill(0);
  const rho = RHO_WATER;
  const g = GRAVITY_ACC;
  const [cx, cy, cz] = body.com;
  const [vx0, vy0, vz0] = body.linvel;
  const [wx, wy, wz] = body.angvel;
  let cxs = 0;
  let cys = 0;
  let czs = 0;

  for (let t = 0; t < indices.length; t += 3) {
    const ia = indices[t];
    const ib = indices[t + 1];
    const ic = indices[t + 2];
    const ha = water.height[ia] - worldVerts[3 * ia + 1];
    const hb = water.height[ib] - worldVerts[3 * ib + 1];
    const hc = water.height[ic] - worldVerts[3 * ic + 1];
    if (ha <= 0 && hb <= 0 && hc <= 0) continue;
    // Clip polygon (a,b,c) to h > 0 (Sutherland–Hodgman against one plane).
    let n = 0;
    const ids = [ia, ib, ic];
    const hs = [ha, hb, hc];
    for (let k = 0; k < 3; k++) {
      const i0 = ids[k];
      const i1 = ids[(k + 1) % 3];
      const h0 = hs[k];
      const h1 = hs[(k + 1) % 3];
      if (h0 > 0) {
        sub[4 * n] = worldVerts[3 * i0];
        sub[4 * n + 1] = worldVerts[3 * i0 + 1];
        sub[4 * n + 2] = worldVerts[3 * i0 + 2];
        sub[4 * n + 3] = h0;
        for (let j = 0; j < 3; j++) subVelocity[3 * n + j] = water.velocity[3 * i0 + j];
        n++;
      }
      if (h0 > 0 !== h1 > 0) {
        const f = h0 / (h0 - h1);
        sub[4 * n] = worldVerts[3 * i0] + f * (worldVerts[3 * i1] - worldVerts[3 * i0]);
        sub[4 * n + 1] = worldVerts[3 * i0 + 1] + f * (worldVerts[3 * i1 + 1] - worldVerts[3 * i0 + 1]);
        sub[4 * n + 2] = worldVerts[3 * i0 + 2] + f * (worldVerts[3 * i1 + 2] - worldVerts[3 * i0 + 2]);
        sub[4 * n + 3] = 0;
        for (let j = 0; j < 3; j++) {
          subVelocity[3 * n + j] = water.velocity[3 * i0 + j] + f * (water.velocity[3 * i1 + j] - water.velocity[3 * i0 + j]);
        }
        n++;
      }
    }
    // Fan-triangulate the clipped polygon (3 or 4 vertices).
    for (let k = 1; k + 1 < n; k++) {
      const a = 0;
      const b = k;
      const c = k + 1;
      // Interpolate flow at the WET centroid, not across the original dry panel.
      const uwx = (subVelocity[3 * a] + subVelocity[3 * b] + subVelocity[3 * c]) / 3;
      const uwy = (subVelocity[3 * a + 1] + subVelocity[3 * b + 1] + subVelocity[3 * c + 1]) / 3;
      const uwz = (subVelocity[3 * a + 2] + subVelocity[3 * b + 2] + subVelocity[3 * c + 2]) / 3;
      const ax = sub[4 * a], ay = sub[4 * a + 1], az = sub[4 * a + 2], pa = sub[4 * a + 3];
      const bx = sub[4 * b], by = sub[4 * b + 1], bz = sub[4 * b + 2], pb = sub[4 * b + 3];
      const qx = sub[4 * c], qy = sub[4 * c + 1], qz = sub[4 * c + 2], pc = sub[4 * c + 3];
      const e1x = bx - ax, e1y = by - ay, e1z = bz - az;
      const e2x = qx - ax, e2y = qy - ay, e2z = qz - az;
      let nx = e1y * e2z - e1z * e2y;
      let ny = e1z * e2x - e1x * e2z;
      let nz = e1x * e2y - e1y * e2x;
      const twoA = Math.hypot(nx, ny, nz);
      if (twoA < 1e-10) continue;
      const area = 0.5 * twoA;
      nx /= twoA;
      ny /= twoA;
      nz /= twoA;
      // --- hydrostatics (exact for linear pressure)
      const sumP = pa + pb + pc;
      const hbar = sumP / 3;
      const fs = -rho * g * hbar * area;
      const fx = fs * nx, fy = fs * ny, fz = fs * nz;
      let rx: number, ry: number, rz: number;
      if (sumP > 1e-9) {
        const sx = ax + bx + qx, sy = ay + by + qy, sz = az + bz + qz;
        rx = (sumP * sx + pa * ax + pb * bx + pc * qx) / (4 * sumP);
        ry = (sumP * sy + pa * ay + pb * by + pc * qy) / (4 * sumP);
        rz = (sumP * sz + pa * az + pb * bz + pc * qz) / (4 * sumP);
      } else {
        rx = (ax + bx + qx) / 3;
        ry = (ay + by + qy) / 3;
        rz = (az + bz + qz) / 3;
      }
      // Volume contribution (divergence theorem with the water surface as the closing lid: ρ g V = F_y sum).
      out.hydrostatic[0] += fx;
      out.hydrostatic[1] += fy;
      out.hydrostatic[2] += fz;
      // --- hydrodynamics at the centroid
      const gx = (ax + bx + qx) / 3, gy = (ay + by + qy) / 3, gz = (az + bz + qz) / 3;
      const lx = gx - cx, ly = gy - cy, lz = gz - cz;
      const pvx = vx0 + wy * lz - wz * ly;
      const pvy = vy0 + wz * lx - wx * lz;
      const pvz = vz0 + wx * ly - wy * lx;
      const vrx = pvx - uwx, vry = pvy - uwy, vrz = pvz - uwz;
      const vn = vrx * nx + vry * ny + vrz * nz;
      const vmag = Math.hypot(vrx, vry, vrz);
      let pdyn: number;
      if (vn > 0) {
        pdyn = rho * (params.radiationSpeed * vn + 0.5 * params.pressureCoeff * vmag * vn);
      } else {
        // Retreating faces: flow separates at speed (ventilated transom), so the radiation-like
        // term fades out with speed and only a weak suction remains.
        pdyn = rho * vn * (params.radiationSpeed / (1 + 0.25 * vmag * vmag) + 0.5 * params.suctionCoeff * vmag);
      }
      pdyn = Math.min(Math.max(pdyn, -0.3 * params.maxDynamicPressure), params.maxDynamicPressure);
      const fd = -pdyn * area;
      // Skin friction along the tangential relative velocity.
      const vtx = vrx - vn * nx, vty = vry - vn * ny, vtz = vrz - vn * nz;
      const vt = Math.hypot(vtx, vty, vtz);
      // Reynolds number must use water-relative speed, including wave/current motion.
      const cf = ittcFriction(vt, params.frictionRefLength) + params.roughnessAllowance;
      const ff = -0.5 * rho * cf * vt * area;
      const Fx = fx + fd * nx + ff * vtx;
      const Fy = fy + fd * ny + ff * vty;
      const Fz = fz + fd * nz + ff * vtz;
      out.force[0] += Fx;
      out.force[1] += Fy;
      out.force[2] += Fz;
      // Torque: hydrostatic at the centre of pressure, the rest at the centroid.
      const hx = rx - cx, hy = ry - cy, hz = rz - cz;
      out.torque[0] += hy * fz - hz * fy + ly * (Fz - fz) - lz * (Fy - fy);
      out.torque[1] += hz * fx - hx * fz + lz * (Fx - fx) - lx * (Fz - fz);
      out.torque[2] += hx * fy - hy * fx + lx * (Fy - fy) - ly * (Fx - fx);
      out.wettedArea += area;
      cxs += gx * area;
      cys += gy * area;
      czs += gz * area;
    }
  }
  out.displacedVolume = out.hydrostatic[1] / (rho * g);
  if (out.wettedArea > 0) {
    out.submergedCentroid[0] = cxs / out.wettedArea;
    out.submergedCentroid[1] = cys / out.wettedArea;
    out.submergedCentroid[2] = czs / out.wettedArea;
  }
  return out;
}

/** Row-major rotation matrix from a unit quaternion. */
export function quatToMatrix(qx: number, qy: number, qz: number, qw: number, R: Float64Array): Float64Array {
  R[0] = 1 - 2 * (qy * qy + qz * qz);
  R[1] = 2 * (qx * qy - qz * qw);
  R[2] = 2 * (qx * qz + qy * qw);
  R[3] = 2 * (qx * qy + qz * qw);
  R[4] = 1 - 2 * (qx * qx + qz * qz);
  R[5] = 2 * (qy * qz - qx * qw);
  R[6] = 2 * (qx * qz - qy * qw);
  R[7] = 2 * (qy * qz + qx * qw);
  R[8] = 1 - 2 * (qx * qx + qy * qy);
  return R;
}
