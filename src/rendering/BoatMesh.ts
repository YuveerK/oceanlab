/**
 * Procedural render model generated from the same analytic hull as the physics panel mesh
 * (HullGeometry): finer stations, smooth normals, painted bottom/boot stripe, deck, console,
 * windscreen and an outboard. No external assets.
 */
import { mx_noise_float, positionLocal } from 'three/tsl';
import { RoundedBoxGeometry } from 'three/examples/jsm/geometries/RoundedBoxGeometry.js';
import {
  Box3,
  CapsuleGeometry,
  CatmullRomCurve3,
  TorusGeometry,
  TubeGeometry,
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
  Vector3,
} from 'three/webgpu';
import { chineHalfBreadth, chineY, gunwaleHalfBreadth, keelY, sheerY } from '../physics/HullGeometry';

const STATIONS = 96;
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
  // Original procedural centre-console runabout (no external assets). The hull surface uses the
  // same analytic functions as the hydrodynamic panel hull (HullGeometry), so the visual and
  // physical hulls coincide; the water-exclusion mask uses the same bottom.
  const group = new Group();
  group.name = 'Boat';
  const { hull, transom } = hullGeometry();

  // --- materials (PBR, environment-lit via scene.environment)
  const gel = new MeshPhysicalNodeMaterial({ vertexColors: true, roughness: 0.16, metalness: 0, clearcoat: 1, clearcoatRoughness: 0.05, side: DoubleSide });
  const gelWhite = new MeshPhysicalNodeMaterial({ color: 0xf3f4f2, roughness: 0.2, clearcoat: 0.9, clearcoatRoughness: 0.08 });
  const liner = new MeshPhysicalNodeMaterial({ color: 0xe9ebe8, roughness: 0.32, clearcoat: 0.5, clearcoatRoughness: 0.2, side: DoubleSide });
  // Non-skid deck: fine moulded texture expressed as roughness/brightness variation.
  const nonSkid = new MeshStandardNodeMaterial({ color: 0xdcdad3, side: DoubleSide });
  nonSkid.roughnessNode = mx_noise_float(positionLocal.mul(38)).mul(0.12).add(0.78);
  const vinyl = new MeshPhysicalNodeMaterial({ color: 0xe6e1d6, roughness: 0.55, sheen: 0.4, sheenRoughness: 0.6, sheenColor: 0xffffff });
  const vinylAccent = new MeshStandardNodeMaterial({ color: 0x23364a, roughness: 0.6 });
  const steel = new MeshStandardNodeMaterial({ color: 0xd8dde2, roughness: 0.14, metalness: 1 });
  const rubber = new MeshStandardNodeMaterial({ color: 0x2a2d31, roughness: 0.7 });
  const dash = new MeshStandardNodeMaterial({ color: 0x1b1f24, roughness: 0.45 });
  const glass = new MeshPhysicalNodeMaterial({ color: 0x5f7c86, roughness: 0.02, metalness: 0, ior: 1.5, transparent: true, opacity: 0.32, side: DoubleSide, depthWrite: false });
  const engineMat = new MeshPhysicalNodeMaterial({ color: 0x1c1f23, roughness: 0.22, metalness: 0.2, clearcoat: 1, clearcoatRoughness: 0.06 });
  const engineLower = new MeshPhysicalNodeMaterial({ color: 0x24282d, roughness: 0.3, metalness: 0.3, clearcoat: 0.6 });

  group.add(new Mesh(hull, gel));
  group.add(new Mesh(transom, gelWhite));

  // --- cockpit: sole, liner walls, gunwale caps, foredeck
  const SOLE_Y = 0.62;
  const BOW_DECK_X = 1.35;
  const xsA: number[] = [];
  for (let i = 0; i <= 64; i++) xsA.push(-2.95 + (BOW_DECK_X + 2.95) * (i / 64));
  const strip = (pts: Array<[number, number, number]>, rows: number): BufferGeometry => {
    const g = new BufferGeometry();
    const idx: number[] = [];
    const cols = pts.length / rows;
    for (let r = 0; r < rows - 1; r++) {
      for (let c = 0; c < cols - 1; c++) {
        const a = r * cols + c;
        idx.push(a, a + cols, a + 1, a + 1, a + cols, a + cols + 1);
      }
    }
    g.setAttribute('position', new BufferAttribute(new Float32Array(pts.flat()), 3));
    g.setIndex(idx);
    g.computeVertexNormals();
    return g;
  };
  const inset = (x: number) => Math.max(gunwaleHalfBreadth(x) - 0.12, 0.05);
  // Sole (cockpit floor).
  const sole: Array<[number, number, number]> = [];
  for (const side of [-1, 1]) for (const x of xsA) sole.push([x, SOLE_Y, side * inset(x)]);
  group.add(new Mesh(strip(sole, 2), nonSkid));
  // Liner walls (sole up to the gunwale cap), both sides.
  for (const side of [-1, 1]) {
    const w: Array<[number, number, number]> = [];
    for (const y of [SOLE_Y, 0]) for (const x of xsA) w.push([x, y === 0 ? sheerY(x) - 0.02 : SOLE_Y, side * inset(x)]);
    group.add(new Mesh(strip(w, 2), liner));
    // Gunwale cap: from the liner top out to the hull sheer.
    const cap: Array<[number, number, number]> = [];
    for (const k of [0, 1]) for (const x of xsA) cap.push([x, sheerY(x) - (k === 0 ? 0.02 : 0), side * (k === 0 ? inset(x) : gunwaleHalfBreadth(x))]);
    group.add(new Mesh(strip(cap, 2), gelWhite));
  }
  // Foredeck: closed bow from the cockpit bulkhead to the stem, gently crowned.
  const fd: Array<[number, number, number]> = [];
  const fdx: number[] = [];
  for (let i = 0; i <= 32; i++) fdx.push(BOW_DECK_X + (2.98 - BOW_DECK_X) * (i / 32));
  const FDZ = 10;
  for (let j = 0; j <= FDZ; j++) {
    const t = j / FDZ * 2 - 1;
    for (const x of fdx) {
      const b = gunwaleHalfBreadth(x);
      fd.push([x, sheerY(x) + 0.05 * (1 - t * t) * Math.min(1, b / 0.5), t * b]);
    }
  }
  group.add(new Mesh(strip(fd, FDZ + 1), nonSkid));
  // Cockpit forward bulkhead.
  const bh: Array<[number, number, number]> = [];
  for (const y of [SOLE_Y, sheerY(BOW_DECK_X) + 0.04]) for (let j = 0; j <= 8; j++) bh.push([BOW_DECK_X, y, (j / 8 * 2 - 1) * inset(BOW_DECK_X)]);
  group.add(new Mesh(strip(bh, 2), liner));
  // Transom inner face + splash well.
  const tw: Array<[number, number, number]> = [];
  for (const y of [SOLE_Y, sheerY(-2.95)]) for (let j = 0; j <= 8; j++) tw.push([-2.95, y, (j / 8 * 2 - 1) * inset(-2.95)]);
  group.add(new Mesh(strip(tw, 2), liner));

  // --- rubrail along the sheer (both sides, meeting at the stem)
  const railPts: Vector3[] = [];
  for (let i = 0; i <= 40; i++) {
    const x = -3.0 + 5.98 * (i / 40);
    railPts.push(new Vector3(x, sheerY(x) - 0.015, -gunwaleHalfBreadth(x) - 0.012));
  }
  for (let i = 40; i >= 0; i--) {
    const x = -3.0 + 5.98 * (i / 40);
    railPts.push(new Vector3(x, sheerY(x) - 0.015, gunwaleHalfBreadth(x) + 0.012));
  }
  group.add(new Mesh(new TubeGeometry(new CatmullRomCurve3(railPts), 200, 0.028, 8, false), rubber));

  // --- centre console, dash, wheel, windscreen
  const CX = 0.1;
  const cons = new Mesh(new RoundedBoxGeometry(0.72, 0.98, 0.78, 4, 0.07), gelWhite);
  cons.position.set(CX, SOLE_Y + 0.49, 0);
  group.add(cons);
  const dashPanel = new Mesh(new RoundedBoxGeometry(0.34, 0.04, 0.66, 2, 0.015), dash);
  dashPanel.position.set(CX - 0.12, SOLE_Y + 1.0, 0);
  dashPanel.rotation.z = 0.5;
  group.add(dashPanel);
  const wheel = new Mesh(new TorusGeometry(0.17, 0.014, 10, 36), steel);
  wheel.position.set(CX - 0.4, SOLE_Y + 0.98, 0.08);
  wheel.rotation.y = Math.PI / 2;
  wheel.rotation.x = 0.0;
  wheel.rotation.z = 0;
  const wheelPivot = new Group();
  wheelPivot.add(wheel);
  wheelPivot.rotation.z = -0.45;
  group.add(wheelPivot);
  const lever = new Mesh(new CylinderGeometry(0.012, 0.012, 0.2, 8), steel);
  lever.position.set(CX - 0.3, SOLE_Y + 1.03, -0.24);
  lever.rotation.z = 0.5;
  group.add(lever);
  // Curved, raked windscreen (a 95° sector of an open cylinder) with a stainless frame.
  const screenGeo = new CylinderGeometry(0.62, 0.62, 0.36, 32, 1, true, -0.83, 1.66);
  const screen = new Mesh(screenGeo, glass);
  const screenPivot = new Group();
  screenPivot.position.set(CX - 0.42, SOLE_Y + 1.16, 0);
  screen.rotation.y = Math.PI / 2;
  screenPivot.rotation.z = -0.38;
  screenPivot.add(screen);
  const frame = new Mesh(new TorusGeometry(0.62, 0.012, 6, 32, 1.66), steel);
  frame.rotation.x = Math.PI / 2;
  frame.rotation.z = Math.PI / 2 - 0.83;
  frame.position.y = 0.18;
  screenPivot.add(frame);
  group.add(screenPivot);

  // --- leaning post / helm seat and stern bench
  const seatBase = new Mesh(new RoundedBoxGeometry(0.5, 0.62, 0.9, 3, 0.05), gelWhite);
  seatBase.position.set(-0.85, SOLE_Y + 0.31, 0);
  group.add(seatBase);
  const seatCushion = new Mesh(new RoundedBoxGeometry(0.56, 0.12, 0.96, 4, 0.05), vinyl);
  seatCushion.position.set(-0.85, SOLE_Y + 0.68, 0);
  group.add(seatCushion);
  const seatBack = new Mesh(new RoundedBoxGeometry(0.1, 0.42, 0.92, 4, 0.04), vinyl);
  seatBack.position.set(-1.12, SOLE_Y + 0.95, 0);
  seatBack.rotation.z = 0.18;
  group.add(seatBack);
  const piping = new Mesh(new RoundedBoxGeometry(0.58, 0.025, 0.98, 2, 0.01), vinylAccent);
  piping.position.set(-0.85, SOLE_Y + 0.62, 0);
  group.add(piping);
  const bench = new Mesh(new RoundedBoxGeometry(0.45, 0.4, 1.7, 3, 0.05), gelWhite);
  bench.position.set(-2.68, SOLE_Y + 0.2, 0);
  group.add(bench);
  const benchCushion = new Mesh(new RoundedBoxGeometry(0.47, 0.11, 1.68, 4, 0.05), vinyl);
  benchCushion.position.set(-2.68, SOLE_Y + 0.46, 0);
  group.add(benchCushion);
  // Bow casting cushion on the foredeck.
  const bowCushion = new Mesh(new RoundedBoxGeometry(0.9, 0.08, 1.2, 4, 0.04), vinyl);
  bowCushion.position.set(1.9, sheerY(1.9) + 0.09, 0);
  group.add(bowCushion);

  // --- bow rail with stanchions, cleats, navigation light
  for (const side of [-1, 1]) {
    const pts: Vector3[] = [];
    for (let i = 0; i <= 16; i++) {
      const x = 0.7 + (2.85 - 0.7) * (i / 16);
      pts.push(new Vector3(x, sheerY(x) + 0.42, side * Math.max(gunwaleHalfBreadth(x) - 0.07, 0.02)));
    }
    group.add(new Mesh(new TubeGeometry(new CatmullRomCurve3(pts), 48, 0.016, 8, false), steel));
    for (const x of [0.75, 1.5, 2.2]) {
      const st = new Mesh(new CylinderGeometry(0.012, 0.012, 0.42, 8), steel);
      st.position.set(x, sheerY(x) + 0.21, side * (gunwaleHalfBreadth(x) - 0.07));
      group.add(st);
    }
    for (const x of [-2.75, 2.45]) {
      const cleat = new Mesh(new RoundedBoxGeometry(0.16, 0.035, 0.035, 2, 0.012), steel);
      cleat.position.set(x, sheerY(x) + 0.02, side * (gunwaleHalfBreadth(x) - 0.06));
      group.add(cleat);
    }
  }
  const nav = new Mesh(new CylinderGeometry(0.035, 0.045, 0.06, 12), new MeshStandardNodeMaterial({ color: 0xb02020, roughness: 0.3, emissive: 0x200000 }));
  nav.position.set(2.75, sheerY(2.75) + 0.07, 0);
  group.add(nav);

  // --- outboard: shaped cowling, tapered midsection, anti-ventilation plate, gearcase, skeg
  // Steering pivot on the transom; rotated by the drive angle at render time.
  const outboard = new Group();
  outboard.name = 'outboard';
  outboard.position.set(-3.12, 0, 0);
  group.add(outboard);
  const bracket = new Mesh(new RoundedBoxGeometry(0.16, 0.3, 0.34, 2, 0.03), engineLower);
  bracket.position.set(0.05, 0.82, 0);
  outboard.add(bracket);
  const cowl = new Mesh(new RoundedBoxGeometry(0.62, 0.58, 0.46, 5, 0.16), engineMat);
  cowl.position.set(-0.2, 1.17, 0);
  cowl.scale.set(1, 1, 1);
  outboard.add(cowl);
  const cowlTop = new Mesh(new RoundedBoxGeometry(0.5, 0.12, 0.38, 4, 0.06), engineMat);
  cowlTop.position.set(-0.22, 1.47, 0);
  outboard.add(cowlTop);
  const cowlBand = new Mesh(new RoundedBoxGeometry(0.64, 0.03, 0.48, 2, 0.012), steel);
  cowlBand.position.set(-0.2, 0.92, 0);
  outboard.add(cowlBand);
  const mid = new Mesh(new RoundedBoxGeometry(0.28, 0.86, 0.17, 3, 0.07), engineLower);
  mid.position.set(-0.22, 0.45, 0);
  outboard.add(mid);
  const plate = new Mesh(new RoundedBoxGeometry(0.56, 0.018, 0.3, 2, 0.008), engineLower);
  plate.position.set(-0.24, -0.16, 0);
  outboard.add(plate);
  const lower = new Mesh(new RoundedBoxGeometry(0.2, 0.2, 0.1, 3, 0.04), engineLower);
  lower.position.set(-0.2, -0.24, 0);
  outboard.add(lower);
  const torpedo = new Mesh(new CapsuleGeometry(0.055, 0.34, 6, 12), engineLower);
  torpedo.rotation.z = Math.PI / 2;
  torpedo.position.set(-0.2, -0.32, 0);
  outboard.add(torpedo);
  const skeg = new Mesh(new RoundedBoxGeometry(0.16, 0.16, 0.014, 2, 0.006), engineLower);
  skeg.position.set(-0.18, -0.42, 0);
  outboard.add(skeg);
  // Propeller: hub + 3 pitched blades spinning about the drive (x) axis, plus a translucent blur disc
  // that fades in at speed (a real prop turns ~40 rev/s, beyond what the frame rate can show).
  const prop = new Group();
  prop.position.set(-0.4, -0.32, 0);
  prop.name = 'propeller';
  outboard.add(prop);
  const bladeMat = new MeshStandardNodeMaterial({ color: 0xa9b1b8, roughness: 0.22, metalness: 1, side: DoubleSide });
  const hub = new Mesh(new CylinderGeometry(0.045, 0.04, 0.11, 12), bladeMat);
  hub.rotation.z = Math.PI / 2;
  prop.add(hub);
  for (let k = 0; k < 3; k++) {
    const arm = new Group();
    arm.rotation.x = (k * 2 * Math.PI) / 3;
    const blade = new Mesh(new BoxGeometry(0.012, 0.13, 0.075), bladeMat);
    blade.position.set(0, 0.105, 0);
    blade.rotation.y = 0.45; // blade pitch
    arm.add(blade);
    prop.add(arm);
  }
  const blurMat = new MeshStandardNodeMaterial({ color: 0xa9b1b8, roughness: 0.4, metalness: 0.6, transparent: true, opacity: 0, depthWrite: false, side: DoubleSide });
  const blur = new Mesh(new CylinderGeometry(0.178, 0.178, 0.01, 24), blurMat);
  blur.rotation.z = Math.PI / 2;
  blur.name = 'propellerBlur';
  prop.add(blur);

  group.traverse((o) => {
    const m = o as Mesh;
    if (!m.isMesh) return;
    const transparent = (m.material as { transparent?: boolean }).transparent;
    m.castShadow = !transparent;
    m.receiveShadow = !transparent;
  });
  return group;
}

/**
 * Optional photoreal hull: load a GLTF/GLB speedboat (`?boat=<url>`, `?boatYaw=<deg>` if its bow is
 * not along +X) and fit it to the hydrodynamic hull so the visual and physical hulls agree: bow
 * along +X, overall length 6.0 m (the panel hull spans x ∈ [−3, 3]), centred across the beam and
 * keel at local y = 0. Physics, wake forcing and the water-exclusion mask keep using the analytic
 * hull, so a model with a very different hull form will not match its own waterline.
 * No model ships with the repository (licensing); see docs/asset-licenses.md.
 */
export async function loadGltfBoat(url: string, yawDeg = 0): Promise<Object3D> {
  const { GLTFLoader } = await import('three/examples/jsm/loaders/GLTFLoader.js');
  const gltf = await new GLTFLoader().loadAsync(url);
  const model = gltf.scene;
  model.rotation.y = (yawDeg * Math.PI) / 180;
  model.updateMatrixWorld(true);
  const box = new Box3().setFromObject(model);
  const size = box.getSize(new Vector3());
  const scale = 6.0 / Math.max(size.x, 1e-3);
  const wrap = new Group();
  wrap.name = 'gltfBoat';
  model.scale.multiplyScalar(scale);
  model.updateMatrixWorld(true);
  const b2 = new Box3().setFromObject(model);
  const c = b2.getCenter(new Vector3());
  model.position.sub(new Vector3(c.x, b2.min.y, c.z));
  model.traverse((o) => {
    const m = o as Mesh;
    if (m.isMesh) {
      m.castShadow = true;
      m.receiveShadow = true;
    }
  });
  wrap.add(model);
  return wrap;
}
