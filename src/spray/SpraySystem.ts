/**
 * GPU spray particles (§9.3): fixed-capacity pool, ring-allocated spawns (no atomics, no per-particle
 * JS), ballistic flight with gravity and quadratic air drag relative to the wind, retirement on
 * water re-entry against the sampled surface (FFT heights + wake), and lit soft billboards.
 *
 * Emitters are described on the CPU each fixed step (≤ MAX_EMITTERS); every emitter owns a
 * contiguous ring range of the pool, so a single compute pass both spawns and integrates.
 * Spray is visual only: it carries no mass and is not a volume-conserving liquid phase.
 */
import {
  Fn, If, cameraPosition, clamp, dot, float, hash, instanceIndex, instancedArray, length, max, normalize,
  pow, select, smoothstep, sqrt, texture, uint, uniform, uniformArray, uv, vec3, vec4, cos, sin,
} from 'three/tsl';
import {
  NormalBlending, Sprite, SpriteNodeMaterial, Vector3, Vector4, Color, type ComputeNode, type Node, type StorageBufferNode,
  type WebGPURenderer, type Scene,
} from 'three/webgpu';
import type { WaveCascades } from '../ocean/WaveCascades';
import type { WakeSolver } from '../wake/WakeSolver';

export const MAX_EMITTERS = 6;
const EMITTER_VEC4 = 4;

export interface SprayEmitter {
  /** Line source from `origin` to `origin + axis` (scene frame). */
  origin: Vector3;
  axis: Vector3;
  velocity: Vector3;
  /** Isotropic velocity jitter (m/s) and extra jitter along the line normal. */
  jitter: number;
  count: number;
  life: number;
  size: number;
}

export class SpraySystem {
  readonly capacity: number;
  readonly sprite: Sprite;
  readonly uDt = uniform(1 / 60);
  readonly uFrame = uniform(0);
  readonly uWind = uniform(new Vector3());
  readonly uSunDir = uniform(new Vector3(0, 1, 0));
  readonly uSunIrr = uniform(new Color(1, 1, 1));
  readonly uSkyIrr = uniform(new Color(0.3, 0.35, 0.4));
  readonly uOpacity = uniform(0.42);
  private readonly emitterData: Vector4[] = Array.from({ length: MAX_EMITTERS * EMITTER_VEC4 }, () => new Vector4());
  private readonly uEmitters = uniformArray(this.emitterData, 'vec4');
  private readonly pos: StorageBufferNode<'vec4'>;
  private readonly vel: StorageBufferNode<'vec4'>;
  private readonly kernel: ComputeNode;
  private cursor = 0;
  private pending: SprayEmitter[] = [];
  spawned = 0;
  enabled = true;

  constructor(
    private readonly renderer: WebGPURenderer,
    cascades: WaveCascades,
    wake: WakeSolver,
    capacity = 32768,
  ) {
    this.capacity = capacity;
    // pos: xyz, remaining life (s); vel: xyz, size (m)
    this.pos = instancedArray(new Float32Array(capacity * 4), 'vec4');
    this.vel = instancedArray(new Float32Array(capacity * 4), 'vec4');
    this.kernel = this.build(cascades, wake);
    this.sprite = this.buildSprite();
  }

  private build(cascades: WaveCascades, wake: WakeSolver): ComputeNode {
    const { pos, vel, capacity } = this;
    const sizes = cascades.cascades.map((c) => c.size);
    const n = cascades.n;
    const E = this.uEmitters;
    const u = this;
    const waterHeight = (xz: Node<'vec2'>) => {
      const h = float(0).toVar();
      for (let c = 0; c < sizes.length; c++) h.addAssign(texture(cascades.disp[c], xz.div(sizes[c]).add(0.5 / n)).level(float(0)).y);
      const rel = xz.sub(wake.uCenter).div(wake.size / 2);
      const r = max(rel.x.abs(), rel.y.abs());
      h.addAssign(texture(wake.wakeTexture, xz.div(wake.size)).level(float(0)).x.mul(float(1).sub(smoothstep(0.62, 0.98, r))));
      return h;
    };
    return Fn(() => {
      const i = instanceIndex;
      const p = pos.element(i).toVar();
      const v = vel.element(i).toVar();
      const spawned = float(0).toVar();
      for (let e = 0; e < MAX_EMITTERS; e++) {
        const e0 = E.element(e * EMITTER_VEC4) as unknown as Node<'vec4'>;
        const e1 = E.element(e * EMITTER_VEC4 + 1) as unknown as Node<'vec4'>;
        const e2 = E.element(e * EMITTER_VEC4 + 2) as unknown as Node<'vec4'>;
        const e3 = E.element(e * EMITTER_VEC4 + 3) as unknown as Node<'vec4'>;
        const start = uint(e0.w);
        const count = uint(e1.w);
        const rel = i.add(uint(capacity)).sub(start).mod(uint(capacity));
        If(rel.lessThan(count).and(spawned.equal(0)), () => {
          const seed = i.mul(uint(13)).add(uint(u.uFrame).mul(uint(7919)));
          const h0 = hash(seed);
          const h1 = hash(seed.add(uint(1)));
          const h2 = hash(seed.add(uint(2)));
          const h3 = hash(seed.add(uint(3)));
          const h4 = hash(seed.add(uint(4)));
          const h5 = hash(seed.add(uint(5)));
          const origin = e0.xyz.add(e1.xyz.mul(h0));
          // Gaussian-ish isotropic jitter (Box–Muller on two hashes for the magnitude).
          const mag = sqrt(float(-2).mul(max(h1, 1e-4).log())).mul(e2.w).mul(0.6);
          const th = h2.mul(Math.PI * 2);
          const ph = h3.mul(2).sub(1);
          const sx = sqrt(max(float(1).sub(ph.mul(ph)), 0));
          const jit = vec3(sx.mul(cos(th)), ph.abs(), sx.mul(sin(th))).mul(mag);
          const speedScale = h4.mul(0.6).add(0.7);
          p.assign(vec4(origin, e3.x.mul(h5.mul(0.6).add(0.7))));
          v.assign(vec4(e2.xyz.mul(speedScale).add(jit), e3.y.mul(h4.mul(1.2).add(0.4))));
          spawned.assign(1);
        });
      }
      If(spawned.equal(0).and(p.w.greaterThan(0)), () => {
        const dt = u.uDt;
        // Quadratic drag on a sphere-ish droplet: a = k |v_rel| v_rel / size (k ≈ 3 ρ_air C_d /(8 ρ_w)).
        const vr = v.xyz.sub(u.uWind);
        const k = float(3 * 1.2 * 0.47 / (8 * 1000)).div(max(v.w, 0.002));
        const acc = vec3(0, -9.81, 0).sub(vr.mul(length(vr)).mul(k));
        const nv = v.xyz.add(acc.mul(dt));
        const np = p.xyz.add(nv.mul(dt));
        const life = p.w.sub(dt).toVar();
        const hw = waterHeight(np.xz);
        If(np.y.lessThan(hw).and(nv.y.lessThan(0)), () => {
          life.assign(0);
        });
        p.assign(vec4(np, life));
        v.assign(vec4(nv, v.w));
      });
      pos.element(i).assign(p);
      vel.element(i).assign(v);
    })()
      .compute(capacity, [64])
      .setName('spray');
  }

  private buildSprite(): Sprite {
    const m = new SpriteNodeMaterial();
    const p = this.pos.toAttribute();
    const v = this.vel.toAttribute();
    m.positionNode = p.xyz;
    const alive = smoothstep(0.0, 0.25, p.w);
    m.scaleNode = select(p.w.greaterThan(0), v.w.mul(alive.mul(0.6).add(0.4)), float(0));
    // Droplet lighting: strong forward scattering of sunlight (Henyey–Greenstein, g = 0.75) plus sky.
    const V = normalize(p.xyz.sub(cameraPosition));
    const cosT = dot(V, this.uSunDir);
    const g = 0.75;
    const hg = float(1 - g * g).div(pow(float(1 + g * g).sub(cosT.mul(2 * g)), 1.5).mul(4 * Math.PI));
    const sunVis = smoothstep(-0.02, 0.05, this.uSunDir.y);
    const col = this.uSunIrr.mul(hg.mul(sunVis).mul(0.9).add(max(this.uSunDir.y, 0).mul(0.25 / Math.PI))).add(this.uSkyIrr.mul(0.85 / Math.PI));
    const d = length(uv().sub(0.5)).mul(2);
    const soft = clamp(float(1).sub(d.mul(d)), 0, 1);
    m.colorNode = vec4(col, 1);
    m.opacityNode = soft.mul(this.uOpacity).mul(alive);
    m.transparent = true;
    m.depthWrite = false;
    m.blending = NormalBlending;
    const s = new Sprite(m);
    s.count = this.capacity;
    s.frustumCulled = false;
    s.renderOrder = 10;
    s.name = 'spray';
    return s;
  }

  addTo(scene: Scene): void {
    scene.add(this.sprite);
  }

  emit(e: SprayEmitter): void {
    if (!this.enabled || e.count < 1 || this.pending.length >= MAX_EMITTERS) return;
    this.pending.push({ ...e, count: Math.min(Math.floor(e.count), 2048) });
  }

  step(dt: number): void {
    for (let k = 0; k < MAX_EMITTERS; k++) {
      const e = this.pending[k];
      const d = this.emitterData;
      const b = k * EMITTER_VEC4;
      if (e) {
        d[b].set(e.origin.x, e.origin.y, e.origin.z, this.cursor);
        d[b + 1].set(e.axis.x, e.axis.y, e.axis.z, e.count);
        d[b + 2].set(e.velocity.x, e.velocity.y, e.velocity.z, e.jitter);
        d[b + 3].set(e.life, e.size, 0, 0);
        this.cursor = (this.cursor + e.count) % this.capacity;
        this.spawned += e.count;
      } else {
        d[b + 1].w = 0;
      }
    }
    this.pending = [];
    this.uDt.value = dt;
    this.uFrame.value = (this.uFrame.value + 1) % 1e6;
    this.renderer.compute(this.kernel);
  }

  reset(): void {
    const kill = this.pos.value.array as Float32Array;
    kill.fill(0);
    this.pos.value.needsUpdate = true;
  }

  dispose(): void {
    this.kernel.dispose();
    this.sprite.material.dispose();
  }
}
