/**
 * Procedural render model generated from the same analytic hull as the physics panel mesh
 * (HullGeometry): finer stations, smooth normals, painted bottom/boot stripe, deck, console,
 * windscreen and an outboard. No external assets.
 */
import {
  BoxGeometry,
  BufferAttribute,
  BufferGeometry,
  CylinderGeometry,
  Group,
  Mesh,
  MeshPhysicalNodeMaterial,
  MeshStandardNodeMaterial,
  Color,
  DoubleSide,
  Object3D,
} from 'three/webgpu';
import { chineHalfBreadth, chineY, gunwaleHalfBreadth, keelY, sheerY } from '../physics/HullGeometry';

const STATIONS = 48;
const BOTTOM_DIV = 6;
const SIDE_DIV = 6;

function hullGeometry(): { hull: BufferGeometry; deck: BufferGeometry; transom: BufferGeometry } {
  // Cross-section polyline from port gunwale over the keel to the starboard gunwale.
  const ring = (x: number): Array<[number, number, number, number]> => {
    const yk = keelY(x);
    const bc = chineHalfBreadth(x);
    const yc = chineY(x);
    const bg = gunwaleHalfBreadth(x);
    const ys = sheerY(x);
    const pts: Array<[number, number, number, number]> = []; // x,y,z, paint (0 bottom, 1 topside)
    for (let i = 0; i <= SIDE_DIV; i++) {
      const t = i / SIDE_DIV;
      const flare = Math.sin(t * Math.PI) * 0.03;
      pts.push([x, ys + (yc - ys) * t, -(bg + (bc - bg) * t + flare), 1]);
    }
    for (let i = 1; i <= BOTTOM_DIV; i++) {
      const t = i / BOTTOM_DIV;
      // Slightly convex bottom panels between chine and keel.
      const bulge = Math.sin(t * Math.PI) * 0.015;
      pts.push([x, yc + (yk - yc) * t - bulge, -bc * (1 - t), 0]);
    }
    const n = pts.length;
    for (let i = n - 2; i >= 0; i--) pts.push([pts[i][0], pts[i][1], -pts[i][2], pts[i][3]]);
    return pts;
  };
  const xs: number[] = [];
  for (let s = 0; s <= STATIONS; s++) {
    const t = s / STATIONS;
    xs.push(-3 + 6 * t);
  }
  const rings = xs.map(ring);
  const per = rings[0].length;
  const pos: number[] = [];
  const col: number[] = [];
  const idx: number[] = [];
  const bottomPaint = new Color(0x1d2c3c);
  const topPaint = new Color(0xeef1f2);
  const stripe = new Color(0x0e4a7a);
  for (const r of rings) {
    for (const [x, y, z, paint] of r) {
      pos.push(x, y, z);
      // Boot stripe just above the chine.
      const c = paint === 0 ? bottomPaint : y - chineY(x) < 0.09 ? stripe : topPaint;
      col.push(c.r, c.g, c.b);
    }
  }
  for (let s = 0; s < rings.length - 1; s++) {
    for (let j = 0; j < per - 1; j++) {
      const a = s * per + j;
      const b = (s + 1) * per + j;
      idx.push(a, a + 1, b, b, a + 1, b + 1);
    }
  }
  const hull = new BufferGeometry();
  hull.setAttribute('position', new BufferAttribute(new Float32Array(pos), 3));
  hull.setAttribute('color', new BufferAttribute(new Float32Array(col), 3));
  hull.setIndex(idx);
  hull.computeVertexNormals();

  // Deck: strip between gunwales, slightly below the sheer.
  const dpos: number[] = [];
  const didx: number[] = [];
  xs.forEach((x, s) => {
    const bg = gunwaleHalfBreadth(x) - 0.05;
    const y = sheerY(x) - 0.25;
    dpos.push(x, y, -bg, x, y, bg);
    if (s > 0) {
      const a = 2 * (s - 1);
      didx.push(a, a + 2, a + 1, a + 1, a + 2, a + 3);
    }
  });
  const deck = new BufferGeometry();
  deck.setAttribute('position', new BufferAttribute(new Float32Array(dpos), 3));
  deck.setIndex(didx);
  deck.computeVertexNormals();

  // Transom polygon (fan from the centre).
  const r0 = ring(-3);
  const tpos: number[] = [-3, (keelY(-3) + sheerY(-3)) / 2, 0];
  for (const [x, y, z] of r0) tpos.push(x, y, z);
  const tidx: number[] = [];
  for (let i = 1; i < r0.length; i++) tidx.push(0, i + 1, i);
  tidx.push(0, 1, r0.length);
  const transom = new BufferGeometry();
  transom.setAttribute('position', new BufferAttribute(new Float32Array(tpos), 3));
  transom.setIndex(tidx);
  transom.computeVertexNormals();
  return { hull, deck, transom };
}

export function createBoatMesh(): Object3D {
  const group = new Group();
  group.name = 'Boat';
  const { hull, deck, transom } = hullGeometry();
  const gel = new MeshPhysicalNodeMaterial({ vertexColors: true, roughness: 0.28, metalness: 0, clearcoat: 0.8, clearcoatRoughness: 0.12, side: DoubleSide });
  group.add(new Mesh(hull, gel));
  const transomMat = new MeshStandardNodeMaterial({ color: 0xe8ecee, roughness: 0.35, side: DoubleSide });
  group.add(new Mesh(transom, transomMat));
  const deckMat = new MeshStandardNodeMaterial({ color: 0xb9b2a4, roughness: 0.85, side: DoubleSide });
  group.add(new Mesh(deck, deckMat));

  // Centre console + windscreen + seat.
  const consoleMat = new MeshStandardNodeMaterial({ color: 0xf2f4f5, roughness: 0.4 });
  const cons = new Mesh(new BoxGeometry(0.75, 0.85, 0.8), consoleMat);
  cons.position.set(0.1, 0.72 + 0.42, 0);
  group.add(cons);
  const glass = new MeshPhysicalNodeMaterial({ color: 0x223040, roughness: 0.05, metalness: 0, transmission: 0, opacity: 0.55, transparent: true });
  const screen = new Mesh(new BoxGeometry(0.04, 0.35, 0.78), glass);
  screen.position.set(0.42, 1.68, 0);
  screen.rotation.z = -0.45;
  group.add(screen);
  const seat = new Mesh(new BoxGeometry(0.6, 0.45, 1.3), new MeshStandardNodeMaterial({ color: 0x2b3238, roughness: 0.7 }));
  seat.position.set(-0.9, 0.95, 0);
  group.add(seat);

  // Outboard: cowling, midsection and lower unit down to the propeller.
  // Steering pivot on the transom; rotated by the drive angle at render time.
  const outboard = new Group();
  outboard.name = 'outboard';
  outboard.position.set(-3.12, 0, 0);
  group.add(outboard);
  const engineMat = new MeshStandardNodeMaterial({ color: 0x1b1e22, roughness: 0.35, metalness: 0.1 });
  const cowl = new Mesh(new BoxGeometry(0.55, 0.6, 0.45), engineMat);
  cowl.position.set(-0.18, 1.15, 0);
  outboard.add(cowl);
  const mid = new Mesh(new BoxGeometry(0.22, 0.9, 0.16), engineMat);
  mid.position.set(-0.21, 0.45, 0);
  outboard.add(mid);
  const lower = new Mesh(new BoxGeometry(0.42, 0.12, 0.12), new MeshStandardNodeMaterial({ color: 0x23272b, roughness: 0.5 }));
  lower.position.set(-0.16, -0.28, 0);
  outboard.add(lower);
  const prop = new Mesh(new CylinderGeometry(0.17, 0.17, 0.05, 16), new MeshStandardNodeMaterial({ color: 0x9aa3aa, roughness: 0.25, metalness: 1 }));
  prop.rotation.z = Math.PI / 2;
  prop.position.set(-0.4, -0.32, 0);
  prop.name = 'propeller';
  outboard.add(prop);
  group.traverse((o) => {
    o.castShadow = false;
    o.receiveShadow = false;
  });
  return group;
}
