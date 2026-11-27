/**
 * Far-wake foam history (improvement-v2 §3H): a coarse world-anchored ring (default 512² cells of
 * 2 m over 1024 m) that continues the vessel-foam trail beyond the 256 m fine foam domain.
 *
 * Per fixed step:  s(x) ← s(x − uΔt)·e^{−Δt/τ},  then inside the fine domain s relaxes toward the
 * fine foam (which carries all sources), so the history only *continues* foam, never invents it.
 * u = wind drift + wake surface velocity (coarse layer). τ ≈ 45 s: residual foam streaks and
 * slicks behind real boats persist for about a minute. Memory is fixed (two vec4 buffers + one
 * texture); nothing accumulates over time.
 *
 * State: (foam, air, age s, 0).
 */
import {
  Fn, If, abs, exp, float, floor, instanceIndex, instancedArray, int, max, mix, round, smoothstep,
  textureStore, uint, uniform, uvec2, vec2, vec4,
} from 'three/tsl';
import { bilinearLoad } from '../rendering/TexelFetch';
import { HalfFloatType, NearestFilter, RepeatWrapping, StorageTexture, Vector2, type ComputeNode, type Node, type StorageBufferNode, type StorageTexture as ST, type Texture, type WebGPURenderer } from 'three/webgpu';

export interface FoamHistoryInputs {
  /** Fine foam (foam, churn, jx, jz) and fields (age, k, air, breaking) textures + their domain. */
  fineFoam: ST | Texture;
  fineFields: ST | Texture;
  fineSize: number;
  fineN: number;
  fineCenter: Node<'vec2'>;
  /** Coarse wake flow texture (ux, uz, …) and its domain. */
  flow: ST;
  flowSize: number;
  flowN: number;
  flowCenter: Node<'vec2'>;
}

export class FoamHistory {
  readonly n: number;
  readonly size: number;
  readonly texture: StorageTexture;
  readonly uCenter = uniform(new Vector2());
  readonly uDt = uniform(1 / 60);
  readonly uTau = uniform(45);
  readonly uDrift = uniform(new Vector2());
  private readonly S: [StorageBufferNode<'vec4'>, StorageBufferNode<'vec4'>];
  private readonly kernels: [ComputeNode, ComputeNode];
  private readonly clearNode: ComputeNode;
  private parity = 0;

  constructor(private readonly renderer: WebGPURenderer, inputs: FoamHistoryInputs, n = 512, size = 1024) {
    this.n = n;
    this.size = size;
    const nn = n * n;
    this.S = [instancedArray(nn, 'vec4'), instancedArray(nn, 'vec4')];
    this.texture = new StorageTexture(n, n);
    this.texture.type = HalfFloatType;
    this.texture.wrapS = RepeatWrapping;
    this.texture.wrapT = RepeatWrapping;
    // Nearest + manual bilinear (TexelFetch.ts): no sampler binding.
    this.texture.magFilter = NearestFilter;
    this.texture.minFilter = NearestFilter;
    this.texture.generateMipmaps = false;
    this.texture.name = 'foamHistory';
    this.kernels = [this.build(this.S[0], this.S[1], inputs), this.build(this.S[1], this.S[0], inputs)];
    const [a, b] = this.S;
    const tex = this.texture;
    const log2n = Math.log2(n);
    this.clearNode = Fn(() => {
      a.element(instanceIndex).assign(vec4(0));
      b.element(instanceIndex).assign(vec4(0));
      textureStore(tex, uvec2(instanceIndex.bitAnd(uint(n - 1)), instanceIndex.shiftRight(uint(log2n))), vec4(0));
    })().compute(nn, [64]);
  }

  private build(src: StorageBufferNode<'vec4'>, dst: StorageBufferNode<'vec4'>, inp: FoamHistoryInputs): ComputeNode {
    const n = this.n;
    const L = this.size;
    const dx = L / n;
    const log2n = Math.log2(n);
    const u = this;
    const tex = this.texture;
    const fetch = (ix: Node<'int'>, iz: Node<'int'>) => src.element(iz.bitAnd(int(n - 1)).mul(int(n)).add(ix.bitAnd(int(n - 1))));
    const bilinear = (p: Node<'vec2'>) => {
      const q = p.sub(0.5);
      const f0 = floor(q);
      const f = q.sub(f0);
      const x0 = int(f0.x);
      const z0 = int(f0.y);
      return fetch(x0, z0).mul(float(1).sub(f.x)).add(fetch(x0.add(1), z0).mul(f.x)).mul(float(1).sub(f.y))
        .add(fetch(x0, z0.add(1)).mul(float(1).sub(f.x)).add(fetch(x0.add(1), z0.add(1)).mul(f.x)).mul(f.y));
    };
    return Fn(() => {
      const i = instanceIndex;
      const ix = i.bitAnd(uint(n - 1));
      const iz = i.shiftRight(uint(log2n));
      const pos = vec2(float(ix), float(iz)).add(0.5).mul(dx);
      const rel = pos.sub(u.uCenter).toVar();
      rel.subAssign(round(rel.div(L)).mul(L));
      const r = max(abs(rel.x), abs(rel.y)).div(L / 2);
      const xw = u.uCenter.add(rel);
      const out = vec4(0).toVar();
      If(r.lessThan(0.97), () => {
        // Coarse wake surface velocity, windowed to its own domain.
        const frel = xw.sub(inp.flowCenter).div(inp.flowSize / 2);
        const fwin = float(1).sub(smoothstep(0.62, 0.98, max(abs(frel.x), abs(frel.y))));
        const flow = bilinearLoad(inp.flow, xw, inp.flowSize, inp.flowN).xy.mul(fwin);
        const vel = u.uDrift.add(flow);
        const a = bilinear(xw.sub(vel.mul(u.uDt)).div(dx));
        const decay = exp(u.uDt.div(u.uTau).negate());
        const s = vec4(a.x.mul(decay), a.y.mul(exp(u.uDt.div(-4))), a.z.add(u.uDt), 0).toVar();
        // Inside the fine foam domain relax toward the fine field (it holds all the sources).
        const crel = xw.sub(inp.fineCenter).div(inp.fineSize / 2);
        const cw = float(1).sub(smoothstep(0.7, 0.92, max(abs(crel.x), abs(crel.y))));
        If(cw.greaterThan(0.001), () => {
          const ff = bilinearLoad(inp.fineFoam, xw, inp.fineSize, inp.fineN);
          const fg = bilinearLoad(inp.fineFields, xw, inp.fineSize, inp.fineN);
          const k = cw.mul(0.25);
          s.assign(vec4(mix(s.x, ff.x.add(ff.y.mul(0.5)).min(1), k), mix(s.y, fg.z, k), mix(s.z, fg.x, k), 0));
        });
        out.assign(s);
      });
      dst.element(i).assign(out);
      textureStore(tex, uvec2(ix, iz), out);
    })()
      .compute(n * n, [64])
      .setName('foamHistory');
  }

  step(dt: number): void {
    this.uDt.value = dt;
    this.renderer.compute(this.kernels[this.parity]);
    this.parity ^= 1;
  }

  clear(): void {
    this.renderer.compute(this.clearNode);
    this.parity = 0;
  }

  dispose(): void {
    for (const k of this.kernels) k.dispose();
    this.clearNode.dispose();
    this.texture.dispose();
  }
}
