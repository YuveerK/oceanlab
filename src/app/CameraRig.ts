/**
 * Camera modes: follow (default), orbit, free fly, top-down. Mouse drag orbits / looks, wheel zooms.
 * The follow camera uses exponential smoothing with separate position and look-target damping and
 * is kept above the (approximate) water surface.
 */
import { MathUtils, PerspectiveCamera, Vector3 } from 'three/webgpu';
import type { Input } from './Input';

export type CameraMode = 'follow' | 'orbit' | 'free' | 'top';
export const CAMERA_MODES: CameraMode[] = ['follow', 'orbit', 'free', 'top'];

export interface CameraTarget {
  position: Vector3;
  /** Heading (rad) of the target's forward axis around +Y; forward = (cos h, 0, sin h). */
  heading: number;
}

const tmp = new Vector3();

export class CameraRig {
  mode: CameraMode = 'follow';
  /** Orbit/follow spherical parameters (relative to heading in follow mode). */
  yaw = Math.PI;
  pitch = 0.2;
  distance = 13;
  topHeight = 90;
  private readonly look = new Vector3();
  private initialised = false;
  private dragging = false;
  private lastX = 0;
  private lastY = 0;
  private dragDist = 0;
  private lastUserInput = -1e9;
  private time = 0;
  /** Free-camera orientation. */
  private freeYaw = 0;
  private freePitch = -0.1;
  /** Called with (ndcX, ndcY) when the user clicks without dragging. */
  onClick: ((ndcX: number, ndcY: number) => void) | null = null;
  waterHeight: ((x: number, z: number) => number) | null = null;

  constructor(
    readonly camera: PerspectiveCamera,
    private readonly dom: HTMLElement,
    private readonly input: Input,
  ) {
    dom.addEventListener('pointerdown', this.onDown);
    window.addEventListener('pointermove', this.onMove);
    window.addEventListener('pointerup', this.onUp);
    dom.addEventListener('wheel', this.onWheel, { passive: false });
    dom.addEventListener('contextmenu', (e) => e.preventDefault());
  }

  /** Treat the current yaw/pitch as user-chosen (suppresses follow auto-recentre). */
  holdUserView(): void {
    this.lastUserInput = Number.POSITIVE_INFINITY;
  }

  cycle(): void {
    const i = CAMERA_MODES.indexOf(this.mode);
    this.setMode(CAMERA_MODES[(i + 1) % CAMERA_MODES.length]);
  }

  setMode(m: CameraMode): void {
    if (m === 'free') {
      const dir = this.camera.getWorldDirection(tmp);
      this.freeYaw = Math.atan2(dir.z, dir.x);
      this.freePitch = Math.asin(MathUtils.clamp(dir.y, -1, 1));
    }
    this.mode = m;
  }

  private readonly onDown = (e: PointerEvent) => {
    this.dragging = true;
    this.lastX = e.clientX;
    this.lastY = e.clientY;
    this.dragDist = 0;
  };

  private readonly onMove = (e: PointerEvent) => {
    if (!this.dragging) return;
    const dx = e.clientX - this.lastX;
    const dy = e.clientY - this.lastY;
    this.lastX = e.clientX;
    this.lastY = e.clientY;
    this.dragDist += Math.abs(dx) + Math.abs(dy);
    if (this.dragDist < 4) return;
    this.lastUserInput = this.time;
    if (this.mode === 'free') {
      this.freeYaw += dx * 0.004;
      this.freePitch = MathUtils.clamp(this.freePitch - dy * 0.004, -1.45, 1.45);
    } else {
      this.yaw -= dx * 0.006;
      this.pitch = MathUtils.clamp(this.pitch + dy * 0.004, -0.05, 1.45);
    }
  };

  private readonly onUp = (e: PointerEvent) => {
    if (this.dragging && this.dragDist < 4 && e.button === 0 && e.target === this.dom && this.onClick) {
      const r = this.dom.getBoundingClientRect();
      this.onClick(((e.clientX - r.left) / r.width) * 2 - 1, -((e.clientY - r.top) / r.height) * 2 + 1);
    }
    this.dragging = false;
  };

  private readonly onWheel = (e: WheelEvent) => {
    e.preventDefault();
    const f = Math.exp(e.deltaY * 0.001);
    if (this.mode === 'top') this.topHeight = MathUtils.clamp(this.topHeight * f, 10, 2000);
    else this.distance = MathUtils.clamp(this.distance * f, 4, 400);
    this.lastUserInput = this.time;
  };

  update(dt: number, target: CameraTarget): void {
    this.time += dt;
    const cam = this.camera;
    const tp = target.position;
    if (this.mode === 'follow' || this.mode === 'orbit') {
      let yaw = this.yaw;
      if (this.mode === 'follow') {
        yaw += target.heading;
        // Recentre behind the boat a few seconds after the last mouse input.
        if (this.time - this.lastUserInput > 3) this.yaw += (Math.PI - this.yaw) * (1 - Math.exp(-dt * 0.8));
      }
      const cp = Math.cos(this.pitch);
      const desired = tmp.set(
        tp.x + Math.cos(yaw) * cp * this.distance,
        tp.y + 1.2 + Math.sin(this.pitch) * this.distance,
        tp.z + Math.sin(yaw) * cp * this.distance,
      );
      const kPos = this.mode === 'follow' ? 1 - Math.exp(-dt * 4) : 1;
      if (!this.initialised) cam.position.copy(desired);
      else cam.position.lerp(desired, kPos);
      const kLook = 1 - Math.exp(-dt * 10);
      const lookTarget = tmp.set(tp.x, tp.y + 1.0, tp.z);
      if (!this.initialised) this.look.copy(lookTarget);
      else this.look.lerp(lookTarget, kLook);
      this.keepAboveWater();
      cam.lookAt(this.look);
    } else if (this.mode === 'top') {
      cam.position.set(tp.x, tp.y + this.topHeight, tp.z + 0.001);
      cam.lookAt(tp.x, tp.y, tp.z);
    } else {
      const fast = this.input.isDown('ShiftLeft') || this.input.isDown('ShiftRight') ? 4 : 1;
      const speed = 12 * fast * dt;
      const fwd = tmp.set(Math.cos(this.freeYaw) * Math.cos(this.freePitch), Math.sin(this.freePitch), Math.sin(this.freeYaw) * Math.cos(this.freePitch));
      if (this.input.isDown('ArrowUp')) cam.position.addScaledVector(fwd, speed);
      if (this.input.isDown('ArrowDown')) cam.position.addScaledVector(fwd, -speed);
      const right = new Vector3(-Math.sin(this.freeYaw), 0, Math.cos(this.freeYaw));
      if (this.input.isDown('ArrowRight')) cam.position.addScaledVector(right, speed);
      if (this.input.isDown('ArrowLeft')) cam.position.addScaledVector(right, -speed);
      if (this.input.isDown('PageUp') || this.input.isDown('KeyE')) cam.position.y += speed;
      if (this.input.isDown('PageDown') || this.input.isDown('KeyQ')) cam.position.y -= speed;
      this.keepAboveWater();
      cam.lookAt(cam.position.x + fwd.x, cam.position.y + fwd.y, cam.position.z + fwd.z);
    }
    this.initialised = true;
  }

  /** Shift camera and its smoothing state when the floating origin moves. */
  rebase(dx: number, dz: number): void {
    this.camera.position.x -= dx;
    this.camera.position.z -= dz;
    this.look.x -= dx;
    this.look.z -= dz;
  }

  private keepAboveWater(): void {
    const cam = this.camera.position;
    const h = this.waterHeight ? this.waterHeight(cam.x, cam.z) : 0;
    if (cam.y < h + 0.6) cam.y = h + 0.6;
  }
}
