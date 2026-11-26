/**
 * CDLOD quadtree selection (Strugar 2009, "Continuous Distance-Dependent Level of Detail").
 *
 * Nodes are fixed in world space (no vertex swimming). Each selected node carries its morph
 * range; the vertex shader morphs odd grid vertices onto the next-coarser grid as the vertex
 * approaches the end of its level's range, so the border with a coarser neighbour is crack-free.
 *
 * Crack-freedom condition (derived in docs/architecture.md, verified in tests): a level-l node
 * shares a border with a level-(l+1) node only at distances ≥ r_l (fine side fully morphed) and
 * ≤ r_l + √2·S_l, which must be ≤ morphStart_{l+1} = m · r_{l+1} = 2 m r_l. With r_l = c·S_l
 * this needs c ≥ √2 / (2m − 1): c ≥ 2.83 for m = 0.75. Default c = 3.
 *
 * A child outside its own range is drawn as a quarter of its parent ("half" patch, G/2 cells at
 * the parent's spacing), exactly as in Strugar's algorithm.
 */
export interface CdlodParams {
  /** Finest node size, m. Vertex spacing = leafSize / gridCells. */
  leafSize: number;
  /** Number of LOD levels. */
  levels: number;
  /** r_l = rangeFactor · S_l. */
  rangeFactor: number;
  /** morphStart = morphStartRatio · r_l. */
  morphStartRatio: number;
  /** Roots per side at the top level, centred on the camera. */
  rootGrid: number;
  /** Max wave amplitude used for node bounding boxes, m. */
  maxAmplitude: number;
}

export const DEFAULT_CDLOD: CdlodParams = {
  leafSize: 8,
  levels: 12,
  rangeFactor: 3,
  morphStartRatio: 0.75,
  rootGrid: 4,
  maxAmplitude: 12,
};

export interface SelectedNode {
  x: number;
  z: number;
  size: number;
  level: number;
  /** true: quarter patch drawn with half the grid cells at the parent's spacing. */
  half: boolean;
  morphStart: number;
  morphEnd: number;
}

export type FrustumTest = (minX: number, minY: number, minZ: number, maxX: number, maxY: number, maxZ: number) => boolean;

export class CdlodSelector {
  readonly ranges: number[] = [];
  readonly selected: SelectedNode[] = [];
  private pool: SelectedNode[] = [];
  private cx = 0;
  private cy = 0;
  private cz = 0;
  private frustum: FrustumTest | null = null;

  constructor(readonly params: CdlodParams = DEFAULT_CDLOD) {
    for (let l = 0; l < params.levels; l++) this.ranges.push(params.rangeFactor * params.leafSize * 2 ** l);
    // Top level never morphs further.
    this.ranges[params.levels - 1] = Number.POSITIVE_INFINITY;
  }

  nodeSize(level: number): number {
    return this.params.leafSize * 2 ** level;
  }

  select(camX: number, camY: number, camZ: number, frustum: FrustumTest | null = null): SelectedNode[] {
    for (const n of this.selected) this.pool.push(n);
    this.selected.length = 0;
    this.cx = camX;
    this.cy = camY;
    this.cz = camZ;
    this.frustum = frustum;
    const top = this.params.levels - 1;
    const rootSize = this.nodeSize(top);
    const g = this.params.rootGrid;
    const ox = Math.floor(camX / rootSize) - Math.floor(g / 2) + 1;
    const oz = Math.floor(camZ / rootSize) - Math.floor(g / 2) + 1;
    for (let j = 0; j < g; j++) {
      for (let i = 0; i < g; i++) {
        const x = (ox + i - (g % 2 === 0 ? 1 : 0)) * rootSize;
        const z = (oz + j - (g % 2 === 0 ? 1 : 0)) * rootSize;
        this.visit(x, z, top);
      }
    }
    return this.selected;
  }

  private distToBox(x: number, z: number, size: number): number {
    const a = this.params.maxAmplitude;
    const dx = Math.max(x - this.cx, 0, this.cx - (x + size));
    const dz = Math.max(z - this.cz, 0, this.cz - (z + size));
    const dy = Math.max(-a - this.cy, 0, this.cy - a);
    return Math.hypot(dx, dy, dz);
  }

  private inFrustum(x: number, z: number, size: number): boolean {
    if (!this.frustum) return true;
    const a = this.params.maxAmplitude;
    return this.frustum(x - a, -a, z - a, x + size + a, a, z + size + a);
  }

  /** Returns false when the node is outside its own range (the parent must cover it). */
  private visit(x: number, z: number, level: number): boolean {
    const size = this.nodeSize(level);
    const d = this.distToBox(x, z, size);
    if (d > this.ranges[level]) return false;
    if (!this.inFrustum(x, z, size)) return true;
    if (level === 0 || d > this.ranges[level - 1]) {
      this.add(x, z, size, level, false);
      return true;
    }
    const h = size / 2;
    for (const [ix, iz] of [[0, 0], [1, 0], [0, 1], [1, 1]] as const) {
      const cxn = x + ix * h;
      const czn = z + iz * h;
      if (!this.visit(cxn, czn, level - 1)) {
        if (this.inFrustum(cxn, czn, h)) this.add(cxn, czn, h, level, true);
      }
    }
    return true;
  }

  private add(x: number, z: number, size: number, level: number, half: boolean): void {
    const n = this.pool.pop() ?? ({} as SelectedNode);
    const r = this.ranges[level];
    n.x = x;
    n.z = z;
    n.size = size;
    n.level = level;
    n.half = half;
    n.morphEnd = Number.isFinite(r) ? r : 1e12;
    n.morphStart = Number.isFinite(r) ? r * this.params.morphStartRatio : 1e12 - 1;
    this.selected.push(n);
  }
}

/**
 * Morph distance metric. Must equal the selection metric restricted to a point: the vertical
 * gap is measured to the ±maxAmplitude slab, otherwise the crack-freedom bound does not hold.
 */
export function morphDistance(dx: number, camY: number, dz: number, maxAmplitude: number): number {
  return Math.hypot(dx, Math.max(Math.abs(camY) - maxAmplitude, 0), dz);
}

/** CPU mirror of the vertex-shader morph (used by tests). gx, gz are integer grid indices. */
export function morphVertex(
  node: SelectedNode,
  cells: number,
  gx: number,
  gz: number,
  camX: number,
  camY: number,
  camZ: number,
  maxAmplitude = DEFAULT_CDLOD.maxAmplitude,
): [number, number] {
  const spacing = node.size / cells;
  let x = node.x + gx * spacing;
  let z = node.z + gz * spacing;
  const d = morphDistance(x - camX, camY, z - camZ, maxAmplitude);
  const k = Math.min(Math.max((d - node.morphStart) / (node.morphEnd - node.morphStart), 0), 1);
  x -= (gx % 2) * spacing * k;
  z -= (gz % 2) * spacing * k;
  return [x, z];
}
