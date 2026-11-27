/**
 * Virtual camera for the planar water reflection that works with a reversed-Z depth buffer.
 *
 * three r187's `reflector()` builds an oblique near-plane projection (Lengyel 2005) assuming
 * standard depth, and the renderer then either recomputes the projection for reversed-Z (dropping
 * the oblique clip) or receives a matrix that is neither — the mirror pass renders nothing
 * (verified: reflection coverage 0 everywhere with reversedDepthBuffer, correct without it).
 *
 * This camera is handed to the reflector as its virtual camera. The reflector still positions and
 * orients it; just before rendering (the renderer calls updateMatrixWorld) the projection is rebuilt:
 * standard WebGPU perspective → oblique clip plane at the water plane (three's own formula) →
 * reversed-Z by z' = w − z (row 3 := row 4 − row 3; exactly three's reversed perspective for the
 * unclipped case). `_reversedDepth` is set so the renderer does not overwrite it.
 */
import { Matrix4, PerspectiveCamera, Plane, Vector3, Vector4 } from 'three/webgpu';

const _plane = new Plane();
const _q = new Vector4();
const _c = new Vector4();
const _std = new Matrix4();

export class MirrorCamera extends PerspectiveCamera {
  /** World-space mirror plane (normal up, at mean sea level). */
  readonly worldPlane = new Plane(new Vector3(0, 1, 0), 0);
  constructor(private readonly main: PerspectiveCamera, private readonly reversed: boolean) {
    super(main.fov, main.aspect, main.near, main.far);
    (this as unknown as { _reversedDepth: boolean })._reversedDepth = reversed;
  }

  override updateMatrixWorld(force?: boolean): void {
    super.updateMatrixWorld(force);
    if (!this.main) return; // during construction
    // Standard (non-reversed) WebGPU perspective from the main camera's frustum.
    const top = (this.near * Math.tan((Math.PI / 180) * 0.5 * this.main.fov)) / this.main.zoom;
    const h = 2 * top;
    const w = this.main.aspect * h;
    _std.makePerspective(-0.5 * w, 0.5 * w, top, -top, this.main.near, this.main.far, this.main.coordinateSystem, false);
    const e = _std.elements;
    // Oblique near plane = water plane in view space (three's ReflectorNode formula).
    this.matrixWorldInverse.copy(this.matrixWorld).invert();
    _plane.copy(this.worldPlane).applyMatrix4(this.matrixWorldInverse);
    _c.set(_plane.normal.x, _plane.normal.y, _plane.normal.z, _plane.constant);
    _q.set((Math.sign(_c.x) + e[8]) / e[0], (Math.sign(_c.y) + e[9]) / e[5], -1, (1 + e[10]) / e[14]);
    _c.multiplyScalar(1 / _c.dot(_q));
    e[2] = _c.x;
    e[6] = _c.y;
    e[10] = _c.z;
    e[14] = _c.w;
    if (this.reversed) {
      e[2] = e[3] - e[2];
      e[6] = e[7] - e[6];
      e[10] = e[11] - e[10];
      e[14] = e[15] - e[14];
    }
    this.projectionMatrix.copy(_std);
    this.projectionMatrixInverse.copy(_std).invert();
  }
}
