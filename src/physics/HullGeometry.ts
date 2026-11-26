/**
 * Procedural 6 m planing powerboat hull (V-bottom with hard chines, flared topsides, transom).
 * Local frame: +x forward (bow), +y up, +z starboard; y = 0 at the keel at the transom.
 * A single analytic definition produces both the closed physics panel mesh (for pressure
 * integration) and the finer render mesh, so the sampled hull matches what is drawn.
 */

export const HULL_LENGTH = 6.0;
export const HULL_BEAM = 2.2;
const X_STERN = -3.0;
const X_BOW = 3.0;

function smooth(e0: number, e1: number, x: number): number {
  const t = Math.min(Math.max((x - e0) / (e1 - e0), 0), 1);
  return t * t * (3 - 2 * t);
}

/** Keel height above the transom keel point (bow rocker). */
export function keelY(x: number): number {
  return x < 0.8 ? 0 : 0.55 * ((x - 0.8) / 2.2) ** 2;
}
/** Chine half-breadth. */
export function chineHalfBreadth(x: number): number {
  return x < 0.3 ? 0.98 : 0.98 * Math.sqrt(Math.max(0, 1 - ((x - 0.3) / 2.7) ** 2));
}
/** Deadrise angle (rad): 18° aft (typical modified-V), increasing toward the bow. */
export function deadrise(x: number): number {
  return ((18 + 24 * smooth(0.3, 3.0, x)) * Math.PI) / 180;
}
export function chineY(x: number): number {
  return keelY(x) + chineHalfBreadth(x) * Math.tan(deadrise(x));
}
export function gunwaleHalfBreadth(x: number): number {
  return x < 0.3 ? 1.1 : 1.1 * Math.sqrt(Math.max(0, 1 - ((x - 0.3) / 2.7) ** 2));
}
export function sheerY(x: number): number {
  return 0.95 + 0.3 * smooth(-1, 3, x);
}

/** Cross-section points from port gunwale → port chine → keel → stbd chine → stbd gunwale. */
export function section(x: number): Array<[number, number, number]> {
  const yk = keelY(x);
  const bc = chineHalfBreadth(x);
  const yc = chineY(x);
  const bg = gunwaleHalfBreadth(x);
  const ys = sheerY(x);
  return [
    [x, ys, -bg],
    [x, yc, -bc],
    [x, yk, 0],
    [x, yc, bc],
    [x, ys, bg],
  ];
}

export interface PanelMesh {
  /** xyz per vertex (local frame). */
  vertices: Float32Array;
  /** Triangle vertex indices, outward winding (counter-clockwise seen from outside). */
  indices: Uint16Array;
}

/**
 * Closed triangle mesh: bottom + topsides + transom + deck. Stations are denser toward the bow,
 * where the shape changes fastest. Watertight so that the pressure integral equals ρgV exactly.
 */
export function buildPanelMesh(stations: number[] = [-3, -2.25, -1.5, -0.75, 0, 0.75, 1.4, 2.0, 2.5, 2.85, 3.0]): PanelMesh {
  const verts: number[] = [];
  const idx: number[] = [];
  const per = 5;
  for (const x of stations) for (const p of section(x)) verts.push(...p);
  const v = (s: number, j: number) => s * per + j;
  const tri = (a: number, b: number, c: number, inside: [number, number, number]) => {
    // Orient outward: normal must point away from an interior reference point.
    const A = [verts[3 * a], verts[3 * a + 1], verts[3 * a + 2]];
    const B = [verts[3 * b], verts[3 * b + 1], verts[3 * b + 2]];
    const C = [verts[3 * c], verts[3 * c + 1], verts[3 * c + 2]];
    const e1 = [B[0] - A[0], B[1] - A[1], B[2] - A[2]];
    const e2 = [C[0] - A[0], C[1] - A[1], C[2] - A[2]];
    const nx = e1[1] * e2[2] - e1[2] * e2[1];
    const ny = e1[2] * e2[0] - e1[0] * e2[2];
    const nz = e1[0] * e2[1] - e1[1] * e2[0];
    const area2 = Math.hypot(nx, ny, nz);
    if (area2 < 1e-9) return; // degenerate at the stem
    const cx = (A[0] + B[0] + C[0]) / 3 - inside[0];
    const cy = (A[1] + B[1] + C[1]) / 3 - inside[1];
    const cz = (A[2] + B[2] + C[2]) / 3 - inside[2];
    if (nx * cx + ny * cy + nz * cz >= 0) idx.push(a, b, c);
    else idx.push(a, c, b);
  };
  const insideAt = (x: number): [number, number, number] => [x, (chineY(x) + sheerY(x)) * 0.5, 0];
  for (let s = 0; s + 1 < stations.length; s++) {
    const xm = (stations[s] + stations[s + 1]) / 2;
    const inside = insideAt(Math.min(xm, 2.6));
    for (let j = 0; j < per - 1; j++) {
      // Mirror the quad diagonal across the centreline so port and starboard are symmetric.
      if (j < 2) {
        tri(v(s, j), v(s + 1, j), v(s + 1, j + 1), inside);
        tri(v(s, j), v(s + 1, j + 1), v(s, j + 1), inside);
      } else {
        tri(v(s, j), v(s + 1, j), v(s, j + 1), inside);
        tri(v(s + 1, j), v(s + 1, j + 1), v(s, j + 1), inside);
      }
    }
    // Deck (closes the volume between the gunwales).
    tri(v(s, 0), v(s + 1, 0), v(s + 1, 4), [xm, -1, 0]);
    tri(v(s, 0), v(s + 1, 4), v(s, 4), [xm, -1, 0]);
  }
  // Transom: fan over the stern section polygon.
  const t0 = insideAt(X_STERN);
  const tInside: [number, number, number] = [t0[0] + 1, t0[1], 0];
  for (const [a, b, c] of [
    [0, 1, 2],
    [0, 2, 4],
    [2, 3, 4],
  ]) {
    tri(v(0, a), v(0, b), v(0, c), tInside);
  }
  return { vertices: new Float32Array(verts), indices: new Uint16Array(idx) };
}

/** Enclosed volume via the divergence theorem (validation of closure/orientation). */
export function meshVolume(m: PanelMesh): number {
  let vol = 0;
  const p = m.vertices;
  for (let t = 0; t < m.indices.length; t += 3) {
    const a = 3 * m.indices[t];
    const b = 3 * m.indices[t + 1];
    const c = 3 * m.indices[t + 2];
    vol +=
      (p[a] * (p[b + 1] * p[c + 2] - p[b + 2] * p[c + 1]) -
        p[a + 1] * (p[b] * p[c + 2] - p[b + 2] * p[c]) +
        p[a + 2] * (p[b] * p[c + 1] - p[b + 1] * p[c])) /
      6;
  }
  return vol;
}

export const HULL_X_RANGE: [number, number] = [X_STERN, X_BOW];

/** Underside height of the hull at local (x, z), or +Infinity outside the planform (mirrored in WakeSolver TSL). */
export function hullBottomLocal(x: number, z: number): number {
  const bg = gunwaleHalfBreadth(x);
  const a = Math.abs(z);
  if (x <= X_STERN || x >= X_BOW || a >= bg) return Infinity;
  const yk = keelY(x);
  const bc = chineHalfBreadth(x);
  const yc = chineY(x);
  if (a < bc) return yk + ((yc - yk) * a) / Math.max(bc, 1e-4);
  return yc + ((sheerY(x) - yc) * (a - bc)) / Math.max(bg - bc, 1e-4);
}
