import { describe, expect, it } from 'vitest';
import { CdlodSelector, DEFAULT_CDLOD, morphVertex, type SelectedNode } from '../../src/ocean/CdlodSelector';
import { Random } from '../../src/core/Random';

const G = 32;
const cellsOf = (n: SelectedNode) => (n.half ? G / 2 : G);
const spacingOf = (n: SelectedNode) => n.size / cellsOf(n);

/** Morphed positions of all vertices of `n` lying on the segment [a,b] along a constant coordinate. */
function edgeVertices(n: SelectedNode, axis: 'x' | 'z', value: number, cam: [number, number, number]): Array<[number, number]> {
  const cells = cellsOf(n);
  const sp = spacingOf(n);
  const out: Array<[number, number]> = [];
  for (let i = 0; i <= cells; i++) {
    const gx = axis === 'x' ? Math.round((value - n.x) / sp) : i;
    const gz = axis === 'z' ? Math.round((value - n.z) / sp) : i;
    out.push(morphVertex(n, cells, gx, gz, ...cam));
  }
  return out;
}

describe('CDLOD selection', () => {
  it('covers the ground plane without overlap near the camera', () => {
    const sel = new CdlodSelector(DEFAULT_CDLOD);
    const nodes = sel.select(13.7, 4, -51.2);
    // Area check over a 2 km square around the camera.
    let area = 0;
    for (const n of nodes) {
      const x0 = Math.max(n.x, -1000), x1 = Math.min(n.x + n.size, 1000);
      const z0 = Math.max(n.z, -1000), z1 = Math.min(n.z + n.size, 1000);
      if (x1 > x0 && z1 > z0) area += (x1 - x0) * (z1 - z0);
    }
    expect(area).toBeCloseTo(2000 * 2000, 0);
  });

  it('finest vertex spacing at the camera is leafSize / G', () => {
    const sel = new CdlodSelector(DEFAULT_CDLOD);
    const nodes = sel.select(0.3, 2, 0.3);
    const under = nodes.find((n) => n.x <= 0.3 && n.x + n.size > 0.3 && n.z <= 0.3 && n.z + n.size > 0.3)!;
    expect(spacingOf(under)).toBeCloseTo(DEFAULT_CDLOD.leafSize / G, 9);
  });

  it('is crack-free: shared edges between neighbours produce identical morphed vertex sets', () => {
    const rng = new Random(5);
    for (let trial = 0; trial < 12; trial++) {
      const cam: [number, number, number] = [rng.range(-300, 300), rng.range(1, 60), rng.range(-300, 300)];
      const sel = new CdlodSelector(DEFAULT_CDLOD);
      const nodes = sel.select(...cam).filter((n) => Math.abs(n.x - cam[0]) < 1500 && Math.abs(n.z - cam[2]) < 1500);
      for (const a of nodes) {
        for (const b of nodes) {
          if (spacingOf(a) >= spacingOf(b)) continue; // a finer than b
          // Shared vertical edge (x = const) or horizontal edge (z = const)?
          for (const axis of ['x', 'z'] as const) {
            const aLo = axis === 'x' ? a.x : a.z, aHi = aLo + a.size;
            const bLo = axis === 'x' ? b.x : b.z, bHi = bLo + b.size;
            const shared = aHi === bLo ? aHi : aLo === bHi ? aLo : null;
            if (shared === null) continue;
            const oLo = Math.max(axis === 'x' ? a.z : a.x, axis === 'x' ? b.z : b.x);
            const oHi = Math.min((axis === 'x' ? a.z : a.x) + a.size, (axis === 'x' ? b.z : b.x) + b.size);
            if (oHi <= oLo) continue;
            const along = axis === 'x' ? 1 : 0;
            const fine = edgeVertices(a, axis, shared, cam).filter((p) => p[along] >= oLo - 1e-9 && p[along] <= oHi + 1e-9);
            const coarse = edgeVertices(b, axis, shared, cam).map((p) => p[along]);
            // Every morphed fine vertex must coincide with a coarse vertex.
            for (const p of fine) {
              const hit = coarse.some((c) => Math.abs(c - p[along]) < 1e-6);
              if (!hit) throw new Error(`crack: cam ${cam.map((v) => v.toFixed(1))} fine L${a.level}${a.half ? 'h' : ''} coarse L${b.level}${b.half ? 'h' : ''} at ${p}`);
            }
            // Spacing ratio between neighbours is at most 2.
            expect(spacingOf(b) / spacingOf(a)).toBeLessThanOrEqual(2 + 1e-9);
          }
        }
      }
    }
  });
});
