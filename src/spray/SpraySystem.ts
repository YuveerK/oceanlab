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
  vec2, cameraViewMatrix, atan, mix, exp, int, floor, positionView, screenUV, atomicMax,
} from 'three/tsl';
import {
  NormalBlending, Sprite, SpriteNodeMaterial, Vector3, Vector4, Color, type ComputeNode, type Node, type StorageBufferNode,
  type WebGPURenderer, type Scene,
} from 'three/webgpu';
import type { WaveCascades } from '../ocean/WaveCascades';
import type { WakeSolver } from '../wake/WakeSolver';
import type { LocalFieldInputs } from '../rendering/OceanMaterial';
import { wakeDetailHeight } from '../wake/WakeDetail';
import { withNear } from '../wake/NearWake';
import { sceneViewZ } from '../rendering/SceneDepth';
import { bilinearLoad } from '../rendering/TexelFetch';

export const MAX_EMITTERS = 10;
const EMITTER_VEC4 = 5;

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
  /** Sweep births over the distance the emitter moved during this fixed step. */
  emitterVelocity?: Vector3;
  /**
   * Water-sheet emission (0..1): this fraction of particles are coherent sheet fragments; the rest
   * are droplets born hidden on the same trajectories that appear when the sheet breaks up at
   * `breakupS` — the sheet → ligament → droplet fragmentation stage. 0 = plain spray.
   */
  sheetFraction?: number;
  breakupS?: number;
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
  readonly uOpacity = uniform(0.22);
  private readonly emitterData: Vector4[] = Array.from({ length: MAX_EMITTERS * EMITTER_VEC4 }, () => new Vector4());
  private readonly uEmitters = uniformArray(this.emitterData, 'vec4');
  private readonly pos: StorageBufferNode<'vec4'>;
  private readonly vel: StorageBufferNode<'vec4'>;
  /** Initial lifetime, visible-after age (s, sheet fragmentation), physical radius, kind (0 droplet, 1 mist, 2 sheet). */
  private readonly meta: StorageBufferNode<'vec4'>;
  private readonly kernel: ComputeNode;
  private cursor = 0;
  private pending: SprayEmitter[] = [];
  spawned = 0;
  enabled = true;

  constructor(
    private readonly renderer: WebGPURenderer,
    cascades: WaveCascades,
    wake: WakeSolver,
    local: LocalFieldInputs,
    capacity = 65536,
    /** Foam grid that landing droplets deposit into (world-anchored ring: cell = ⌊x/dx⌋ mod n). */
    private readonly foamDeposit?: { buffer: StorageBufferNode<'uint'>; n: number; size: number },
  ) {
    this.capacity = capacity;
    // pos: xyz, remaining life (s); vel: xyz, size (m)
    this.pos = instancedArray(new Float32Array(capacity * 4), 'vec4');
    this.vel = instancedArray(new Float32Array(capacity * 4), 'vec4');
    this.meta = instancedArray(new Float32Array(capacity * 4), 'vec4');
    this.kernel = this.build(cascades, wake, local);
    this.sprite = this.buildSprite();
  }

  private build(cascades: WaveCascades, wake: WakeSolver, local: LocalFieldInputs): ComputeNode {
    const { pos, vel, meta, capacity } = this;
    const sizes = cascades.cascades.map((c) => c.size);
    const n = cascades.n;
    const E = this.uEmitters;
    const u = this;
    const waterHeight = (xz: Node<'vec2'>) => {
      const x0 = xz.toVar();
      for (let it = 0; it < 4; it++) {
        const displacement = vec3(0).toVar();
        for (let c = 0; c < sizes.length; c++) {
          displacement.addAssign(texture(cascades.disp[c], x0.div(sizes[c]).add(0.5 / n)).level(float(0)).xyz);
        }
        x0.assign(xz.sub(displacement.xz.mul(cascades.uChoppiness)));
      }
      const h = float(0).toVar();
      for (let c = 0; c < sizes.length; c++) h.addAssign(texture(cascades.disp[c], x0.div(sizes[c]).add(0.5 / n)).level(float(0)).y);
      const rel = xz.sub(wake.uCenter).div(wake.size / 2);
      const r = max(rel.x.abs(), rel.y.abs());
      const farWk = bilinearLoad(wake.wakeTexture, xz, wake.size, wake.n).mul(float(1).sub(smoothstep(0.62, 0.98, r)));
      h.addAssign(withNear(farWk, xz, local.near, 'wake').x);
      h.addAssign(wakeDetailHeight(xz, local));
      return h;
    };
    return Fn(() => {
      const i = instanceIndex;
      const p = pos.element(i).toVar();
      const v = vel.element(i).toVar();
      const m = meta.element(i).toVar();
      const spawned = float(0).toVar();
      for (let e = 0; e < MAX_EMITTERS; e++) {
        const e0 = E.element(e * EMITTER_VEC4) as unknown as Node<'vec4'>;
        const e1 = E.element(e * EMITTER_VEC4 + 1) as unknown as Node<'vec4'>;
        const e2 = E.element(e * EMITTER_VEC4 + 2) as unknown as Node<'vec4'>;
        const e3 = E.element(e * EMITTER_VEC4 + 3) as unknown as Node<'vec4'>;
        const e4 = E.element(e * EMITTER_VEC4 + 4) as unknown as Node<'vec4'>;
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
          const origin = e0.xyz.add(e1.xyz.mul(h0)).sub(e4.xyz.mul(u.uDt).mul(h5)).toVar();
          // Both sheets must start on the actual wave, not the CPU's fitted plane.
          // Otherwise the higher-water side is born submerged and vanishes immediately.
          origin.y.assign(waterHeight(origin.xz).add(0.025));
          // Gaussian-ish isotropic jitter (Box–Muller on two hashes for the magnitude).
          const mag = sqrt(float(-2).mul(max(h1, 1e-4).log())).mul(e2.w).mul(0.6);
          const th = h2.mul(Math.PI * 2);
          const ph = h3.mul(2).sub(1);
          const sx = sqrt(max(float(1).sub(ph.mul(ph)), 0));
          const jit = vec3(sx.mul(cos(th)), ph.mul(0.35), sx.mul(sin(th))).mul(mag);
          const speedScale = h4.mul(0.3).add(0.85);
          // Mostly fine droplets; a small share of soft mist clusters (many large overlapping mist
          // sprites read as smoke puffs rather than spray). Droplet radii are log-normal-ish
          // (h4² skews toward small drops with a tail of large ballistic ones).
          const sheetFrac = e3.z;
          const isSheet = h5.lessThan(sheetFrac);
          const mist = select(h1.greaterThan(0.9), float(1), float(0));
          const kind = select(isSheet, float(2), mist);
          const breakup = e3.w.mul(h3.mul(0.4).add(0.8));
          const lifetime = select(isSheet, breakup, e3.x.mul(h5.mul(0.35).add(0.65)));
          const r2 = h4.mul(h4);
          const radius = select(isSheet, float(0.004), mix(r2.mul(0.0022).add(0.0006), h4.mul(0.00028).add(0.00012), mist));
          const size = select(isSheet, e3.y.mul(h4.mul(3).add(4.5)), mix(e3.y.mul(r2.mul(1.2).add(0.45)), h4.mul(0.06).add(0.05), mist));
          // Droplets of a sheet emitter stay hidden until their sheet fragments.
          const delay = select(sheetFrac.greaterThan(0).and(isSheet.not()), breakup.mul(h2.mul(0.4).add(0.6)), float(0));
          p.assign(vec4(origin, lifetime.add(delay)));
          v.assign(vec4(e2.xyz.mul(speedScale).add(jit), size));
          m.assign(vec4(lifetime.add(delay), delay, radius, kind));
          spawned.assign(1);
        });
      }
      If(spawned.equal(0).and(p.w.greaterThan(0)), () => {
        const dt = u.uDt;
        // Quadratic drag on a sphere-ish droplet: a = k |v_rel| v_rel / size (k ≈ 3 ρ_air C_d /(8 ρ_w)).
        const vr = v.xyz.sub(u.uWind);
        const k = float(3 * 1.2 * 0.47 / (8 * 1000)).div(max(m.z, 0.00006));
        // Stable drag integration even for fine mist; sprite size is not droplet diameter.
        const nv = u.uWind.add(vr.div(float(1).add(length(vr).mul(k).mul(dt)))).add(vec3(0, -9.81, 0).mul(dt));
        const np = p.xyz.add(nv.mul(dt));
        const life = p.w.sub(dt).toVar();
        const hw = waterHeight(np.xz);
        If(np.y.lessThan(hw).and(nv.y.lessThan(0)), () => {
          life.assign(0);
          const fd = this.foamDeposit;
          if (fd) {
            // Droplet (not mist) re-entry seeds a little surface foam; atomic max over all droplets
            // landing in the cell this step (order-independent → deterministic).
            const dxf = fd.size / fd.n;
            const cx = int(floor(np.x.div(dxf))).bitAnd(int(fd.n - 1));
            const cz = int(floor(np.z.div(dxf))).bitAnd(int(fd.n - 1));
            // Sheets carry much more water than single drops: full-strength deposit; mist none.
            const amount = select(m.w.greaterThan(1.5), float(1), float(1).sub(m.w).mul(0.6));
            atomicMax(fd.buffer.element(cz.mul(int(fd.n)).add(cx)), uint(amount.mul(1000)));
          }
        });
        p.assign(vec4(np, life));
        v.assign(vec4(nv, v.w));
      });
      pos.element(i).assign(p);
      vel.element(i).assign(v);
      meta.element(i).assign(m);
    })()
      .compute(capacity, [64])
      .setName('spray');
  }

  private buildSprite(): Sprite {
    const m = new SpriteNodeMaterial();
    const p = this.pos.toAttribute();
    const v = this.vel.toAttribute();
    const meta = this.meta.toAttribute();
    m.positionNode = p.xyz;
    const age = max(meta.x.sub(p.w), 0);
    const kind = meta.w;
    const mist = select(kind.equal(1), float(1), float(0));
    const sheet = select(kind.greaterThan(1.5), float(1), float(0));
    // Hidden until the sheet it was born in fragments (meta.y = visible-after age).
    const born = smoothstep(meta.y, meta.y.add(0.05), age);
    const alive = smoothstep(0, 0.05, age).mul(smoothstep(0, 0.2, p.w)).mul(born);
    const width = v.w.mul(mix(float(1), age.mul(1.8).add(1), mist)).mul(mix(float(1), age.mul(1.2).add(1), sheet));
    const viewVelocity = cameraViewMatrix.mul(vec4(v.xyz, 0)).xy;
    const dropStretch = mix(clamp(length(viewVelocity).mul(0.16).add(1), 1, 3.5), float(1.35), mist);
    // Sheets stretch along their velocity as they fly (a thin, elongating lamella).
    const stretch = mix(dropStretch, clamp(length(viewVelocity).mul(0.22).add(1.4), 1.4, 3.5), sheet);
    m.scaleNode = vec2(width, width.mul(stretch)).mul(select(p.w.greaterThan(0), float(1), float(0)));
    m.rotationNode = atan(viewVelocity.y, viewVelocity.x).sub(Math.PI / 2);
    // Droplet lighting: strong forward scattering of sunlight (Henyey–Greenstein) plus sky.
    const V = normalize(p.xyz.sub(cameraPosition));
    const cosT = dot(V, this.uSunDir);
    const g = 0.55;
    const hg = float(1 - g * g).div(pow(float(1 + g * g).sub(cosT.mul(2 * g)), 1.5).mul(4 * Math.PI));
    const sunVis = smoothstep(-0.02, 0.05, this.uSunDir.y);
    const dropCol = this.uSunIrr.mul(hg.mul(sunVis).mul(0.35).add(max(this.uSunDir.y, 0).mul(0.2 / Math.PI))).add(this.uSkyIrr.mul(0.7 / Math.PI));
    const q = uv().sub(0.5).mul(2);
    const d2 = dot(q, q);
    // Sheet: a thin water film — mostly transmits (sea-green tint, sun glow when back-lit), with a
    // bright Fresnel rim where the film is seen edge-on (sprite edge) and a breaking, holed texture.
    const rim = smoothstep(0.35, 0.95, d2);
    // Bright, glassy film: sky reflection + forward-scattered sun, near-white with a faint sea tint.
    const film = vec3(0.86, 0.95, 0.97).mul(this.uSkyIrr.mul(0.9 / Math.PI).add(this.uSunIrr.mul(hg.mul(sunVis).mul(0.4).add(max(this.uSunDir.y, 0).mul(0.15 / Math.PI)))));
    const sheetCol = film.add(dropCol.mul(rim.mul(0.6)));
    const col = mix(dropCol, sheetCol, sheet);
    const soft = exp(d2.mul(-3.5)).mul(float(1).sub(smoothstep(0.5, 1, d2)));
    const sheetShape = smoothstep(1, 0.55, d2).mul(float(1).sub(smoothstep(0.55, 1, age.div(max(meta.x, 0.05)))).mul(0.5).add(0.5));
    const shape = mix(soft, sheetShape, sheet);
    const nearFade = smoothstep(0.8, 2.8, length(p.xyz.sub(cameraPosition)));
    m.colorNode = vec4(col, 1);
    // Soft particles: fade where a sprite meets the water/hull behind it (scene depth − sprite depth,
    // metres), so sheets do not cut hard lines into the surface. Uses the float scene-depth copy
    // (SceneDepth.ts), which works with the reversed-Z depth buffer.
    const gapM = positionView.z.sub(sceneViewZ(screenUV));
    const softDepth = smoothstep(0, mix(mix(float(0.08), float(0.4), mist), float(0.25), sheet), gapM);
    const kindOpacity = mix(mix(float(1), float(0.38), mist), float(0.9), sheet);
    m.opacityNode = shape.mul(this.uOpacity).mul(alive).mul(nearFade).mul(softDepth).mul(kindOpacity);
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
        d[b + 3].set(e.life, e.size, e.sheetFraction ?? 0, e.breakupS ?? 0.3);
        const motion = e.emitterVelocity;
        d[b + 4].set(motion?.x ?? 0, motion?.y ?? 0, motion?.z ?? 0, 0);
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
    this.pending = [];
    this.cursor = 0;
    this.spawned = 0;
    const kill = this.pos.value.array as Float32Array;
    kill.fill(0);
    this.pos.value.needsUpdate = true;
  }

  dispose(): void {
    this.kernel.dispose();
    this.sprite.material.dispose();
  }
}
