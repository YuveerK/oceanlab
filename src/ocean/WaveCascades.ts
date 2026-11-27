/**
 * GPU spectral ocean: per-frame evolution of h(k,t), one batched inverse FFT for all cascades
 * and packed fields, and assembly into filterable rgba16float textures.
 *
 * With h(k,t) = h0(k)e^{-iωt} + conj(h0(−k))e^{+iωt} and g(k,t) = h0(k)e^{-iωt} − conj(h0(−k))e^{+iωt}
 * (each term travels along ±k), the packed Hermitian pairs per cascade are
 * (Arc Blanc Theorem 1; Tessendorf §4.6; velocity per Arc Blanc eq. 22 at y = 0, deep water):
 *   f0 = D̃x + i D̃z        → (Dx, Dz)          D̃ = i k̂ h  (crest-sharpening sign for λ > 0)
 *   f1 = h̃  + i D̃xz       → (η, ∂Dx/∂z)       D̃xz = −kx kz/k h
 *   f2 = η̃x + i η̃z        → (∂η/∂x, ∂η/∂z)     η̃x = i kx h
 *   f3 = D̃xx + i D̃zz      → (∂Dx/∂x, ∂Dz/∂z)   D̃xx = −kx²/k h
 *   f4 = ũx + i ũz        → surface orbital velocity (m/s), ũ = ω k̂ g
 *   f5 = η̃t               → ∂η/∂t (m/s),          η̃t = −iω g
 *
 * Output textures per cascade c (texel (x,z) ↔ world (x·L/N, z·L/N), RepeatWrapping):
 *   disp[c]  = (Dx, η, Dz, ∂Dx/∂z)      unscaled by choppiness λ
 *   deriv[c] = (∂η/∂x, ∂η/∂z, ∂Dx/∂x, ∂Dz/∂z)
 *   vel[c]   = (ux, uz, ∂η/∂t, whitecap foam)
 *
 * Time: ω is quantised to m·2π/T (T = 4096 s). The phase m·t/T (cycles) is evaluated exactly with
 * u32 arithmetic on the integer part of t/T·4096 plus a small f32 remainder, so wave phase stays
 * accurate for arbitrarily long sessions and matches the CPU sampler (double precision).
 */
import { Fn, float, fract, instanceIndex, instancedArray, uvec2, cos, sin, exp, clamp, max, smoothstep, textureStore, uint, uniform, vec2, vec4 } from 'three/tsl';
import { HalfFloatType, LinearFilter, RepeatWrapping, StorageTexture, type ComputeNode, type StorageBufferNode, type WebGPURenderer } from 'three/webgpu';
import { GpuFFT } from '../gpu/GpuFFT';
import {
  DEFAULT_CASCADES,
  DISPERSION_REPEAT_PERIOD_S,
  OMEGA_QUANTUM,
  buildCascadeSpectrum,
  calibrateCapillaryBand,
  type CascadeConfig,
  type CascadeSpectrum,
  type SeaState,
} from './Spectrum';
import { signedIndex } from './ReferenceFFT';

const PHASE_STEPS = 4096; // integer resolution of t/T used in the exact phase product
const FIELDS = 6;

export interface WhitecapParams {
  /** Jacobian below which foam is injected (1 = flat). */
  threshold: number;
  /** Injection rate per second at full compression. */
  rate: number;
  /** e-folding decay time, s. */
  decayS: number;
}

export class WaveCascades {
  readonly cascades: CascadeConfig[];
  readonly n: number;
  readonly disp: StorageTexture[] = [];
  readonly deriv: StorageTexture[] = [];
  readonly vel: StorageTexture[] = [];
  spectra: CascadeSpectrum[] = [];

  private readonly h0: StorageBufferNode<'vec4'>;
  private readonly waveData: StorageBufferNode<'vec4'>;
  private readonly specA: StorageBufferNode<'vec2'>;
  private readonly specB: StorageBufferNode<'vec2'>;
  private readonly foamState: StorageBufferNode<'float'>;
  private readonly fft: GpuFFT;
  private readonly evolveNode: ComputeNode;
  private readonly assembleNodes: ComputeNode[] = [];
  private readonly clearFoamNode: ComputeNode;
  private readonly passList: ComputeNode[];

  readonly uPhaseInt = uniform(0, 'uint');
  readonly uPhaseFrac = uniform(0);
  readonly uChoppiness = uniform(0.9);
  readonly uDt = uniform(1 / 60);
  readonly uFoamThreshold = uniform(0.55);
  readonly uFoamRate = uniform(2.5);
  readonly uFoamDecay = uniform(6);

  constructor(
    private readonly renderer: WebGPURenderer,
    state: SeaState,
    cascades: CascadeConfig[] = DEFAULT_CASCADES,
  ) {
    this.cascades = cascades;
    this.n = cascades[0].n;
    if (cascades.some((c) => c.n !== this.n)) throw new Error('WaveCascades: all cascades must share N');
    const n = this.n;
    const nn = n * n;
    const nc = cascades.length;

    this.h0 = instancedArray(new Float32Array(4 * nn * nc), 'vec4');
    this.waveData = instancedArray(this.buildWaveData(), 'vec4');
    this.specA = instancedArray(nn * nc * FIELDS, 'vec2');
    this.specB = instancedArray(nn * nc * FIELDS, 'vec2');
    this.foamState = instancedArray(nn * nc, 'float');
    this.fft = new GpuFFT(n, nc * FIELDS, this.specA, this.specB, 1);

    for (let c = 0; c < nc; c++) {
      this.disp.push(makeTexture(n, `oceanDisp${c}`));
      this.deriv.push(makeTexture(n, `oceanDeriv${c}`));
      this.vel.push(makeTexture(n, `oceanVel${c}`));
    }

    this.evolveNode = this.makeEvolve();
    for (let c = 0; c < nc; c++) this.assembleNodes.push(this.makeAssemble(c));
    const foamState = this.foamState;
    this.clearFoamNode = Fn(() => {
      foamState.element(instanceIndex).assign(0);
    })().compute(nn * nc);
    this.passList = [this.evolveNode, ...this.fft.passes, ...this.assembleNodes];
    this.setSeaState(state);
  }

  /** (kx, kz, m, 1/k) per bin, m = ω / (2π/T) (an exact integer stored as float). */
  private buildWaveData(): Float32Array {
    const n = this.n;
    const out = new Float32Array(4 * n * n * this.cascades.length);
    this.cascades.forEach((cfg, c) => {
      const dk = (2 * Math.PI) / cfg.size;
      for (let z = 0; z < n; z++) {
        for (let x = 0; x < n; x++) {
          const i = 4 * (c * n * n + z * n + x);
          const kx = signedIndex(x, n) * dk;
          const kz = signedIndex(z, n) * dk;
          const k = Math.hypot(kx, kz);
          out[i] = kx;
          out[i + 1] = kz;
          out[i + 3] = k > 0 ? 1 / k : 0;
        }
      }
    });
    return out;
  }

  setSeaState(state: SeaState): void {
    const n = this.n;
    const nn = n * n;
    this.spectra = this.cascades.map((_, c) => buildCascadeSpectrum(state, c, this.cascades));
    // Total slope statistics consistent with Cox–Munk (gravity–capillary band is wind-dependent).
    calibrateCapillaryBand(this.spectra, state.windSpeed10m);
    const h0Attr = this.h0.value;
    const h0Arr = h0Attr.array as Float32Array;
    const wdAttr = this.waveData.value;
    const wd = wdAttr.array as Float32Array;
    this.spectra.forEach((s, c) => {
      h0Arr.set(s.h0, 4 * nn * c);
      for (let i = 0; i < nn; i++) wd[4 * (c * nn + i) + 2] = Math.round(s.omega[i] / OMEGA_QUANTUM);
    });
    h0Attr.needsUpdate = true;
    wdAttr.needsUpdate = true;
    this.uChoppiness.value = state.choppiness;
  }

  setWhitecaps(p: WhitecapParams): void {
    this.uFoamThreshold.value = p.threshold;
    this.uFoamRate.value = p.rate;
    this.uFoamDecay.value = p.decayS;
  }

  /** Total expected variance (m²) actually represented by the cascades. */
  get expectedVariance(): number {
    return this.spectra.reduce((a, s) => a + s.expectedVariance, 0);
  }

  update(simTime: number, dt: number): void {
    const T = DISPERSION_REPEAT_PERIOD_S;
    const tau = (((simTime % T) + T) % T) / T;
    const ip = Math.floor(tau * PHASE_STEPS);
    this.uPhaseInt.value = ip;
    this.uPhaseFrac.value = tau - ip / PHASE_STEPS;
    this.uDt.value = dt;
    this.renderer.compute(this.passList);
  }

  /** Spatial fields after update(): [cascade][field][z][x] complex (tests only). */
  get debugSpatialBuffer(): StorageBufferNode<'vec2'> {
    return this.specA;
  }

  static readonly FIELDS = FIELDS;

  resetFoam(): void {
    this.renderer.compute(this.clearFoamNode);
  }

  private makeEvolve(): ComputeNode {
    const { h0, waveData, specA } = this;
    const nn = this.n * this.n;
    const nc = this.cascades.length;
    const uPI = this.uPhaseInt;
    const uPF = this.uPhaseFrac;
    const omegaQ = OMEGA_QUANTUM;
    return Fn(() => {
      const i = instanceIndex;
      const c = i.div(uint(nn));
      const local = i.sub(c.mul(uint(nn)));
      const wd = waveData.element(i).toVar();
      const a = h0.element(i).toVar();
      const m = uint(wd.z);
      // cycles = frac( (m · ip mod 4096)/4096 + m · frac )
      const intPart = float(m.mul(uPI).bitAnd(uint(PHASE_STEPS - 1))).div(PHASE_STEPS);
      const cycles = fract(intPart.add(fract(float(m).mul(uPF))));
      const ph = cycles.mul(2 * Math.PI);
      const cs = cos(ph);
      const sn = sin(ph);
      // p = a.xy e^{-iφ},  q = a.zw e^{+iφ}
      const p = vec2(a.x.mul(cs).add(a.y.mul(sn)), a.y.mul(cs).sub(a.x.mul(sn))).toVar();
      const q = vec2(a.z.mul(cs).sub(a.w.mul(sn)), a.w.mul(cs).add(a.z.mul(sn))).toVar();
      const h = p.add(q).toVar();
      const g = p.sub(q).toVar();
      const ih = vec2(h.y.negate(), h.x).toVar(); // i·h
      const ig = vec2(g.y.negate(), g.x).toVar(); // i·g
      const kx = wd.x;
      const kz = wd.y;
      const invK = wd.w;
      const omega = float(wd.z).mul(omegaQ);
      const base = c.mul(uint(FIELDS * nn)).add(local);
      specA.element(base).assign(ih.mul(kx.mul(invK)).sub(h.mul(kz.mul(invK))));
      specA.element(base.add(uint(nn))).assign(h.add(ih.mul(kx.mul(kz).mul(invK).negate())));
      specA.element(base.add(uint(2 * nn))).assign(ih.mul(kx).sub(h.mul(kz)));
      specA.element(base.add(uint(3 * nn))).assign(h.mul(kx.mul(kx).mul(invK).negate()).add(ih.mul(kz.mul(kz).mul(invK).negate())));
      // ũx + i ũz = ω (kx/k) g + i ω (kz/k) g
      specA.element(base.add(uint(4 * nn))).assign(g.mul(omega.mul(kx).mul(invK)).add(ig.mul(omega.mul(kz).mul(invK))));
      // η̃t = −iω g
      specA.element(base.add(uint(5 * nn))).assign(ig.mul(omega.negate()));
    })()
      .compute(nn * nc, [64])
      .setName('oceanEvolve');
  }

  private makeAssemble(c: number): ComputeNode {
    const n = this.n;
    const nn = n * n;
    const log2n = Math.round(Math.log2(n));
    const { specA, foamState } = this;
    const disp = this.disp[c];
    const deriv = this.deriv[c];
    const velTex = this.vel[c];
    const lam = this.uChoppiness;
    const dt = this.uDt;
    const thr = this.uFoamThreshold;
    const rate = this.uFoamRate;
    const decay = this.uFoamDecay;
    return Fn(() => {
      const i = instanceIndex;
      const x = i.bitAnd(uint(n - 1));
      const z = i.shiftRight(uint(log2n));
      const base = uint(c * FIELDS * nn).add(i);
      const f0 = specA.element(base).toVar();
      const f1 = specA.element(base.add(uint(nn))).toVar();
      const f2 = specA.element(base.add(uint(2 * nn))).toVar();
      const f3 = specA.element(base.add(uint(3 * nn))).toVar();
      const f4 = specA.element(base.add(uint(4 * nn))).toVar();
      const f5 = specA.element(base.add(uint(5 * nn))).toVar();
      const coord = uvec2(x, z);
      // Whitecap proxy: J = (1+λDxx)(1+λDzz) − (λDxz)²  (Tessendorf eq. 45; Dupuy & Bruneton)
      const jac = float(1).add(lam.mul(f3.x)).mul(float(1).add(lam.mul(f3.y))).sub(lam.mul(f1.y).mul(lam.mul(f1.y)));
      const fi = uint(c * nn).add(i);
      const prev = foamState.element(fi);
      const inject = smoothstep(thr, thr.sub(0.35), jac);
      const next = clamp(prev.mul(exp(dt.negate().div(max(decay, 0.05)))).add(inject.mul(rate).mul(dt)), 0, 1).toVar();
      foamState.element(fi).assign(next);
      textureStore(disp, coord, vec4(f0.x, f1.x, f0.y, f1.y));
      textureStore(deriv, coord, vec4(f2.x, f2.y, f3.x, f3.y));
      textureStore(velTex, coord, vec4(f4.x, f4.y, f5.x, next));
    })()
      .compute(nn, [64])
      .setName(`oceanAssemble${c}`);
  }

  dispose(): void {
    this.fft.dispose();
    this.evolveNode.dispose();
    this.clearFoamNode.dispose();
    for (const a of this.assembleNodes) a.dispose();
    for (const t of [...this.disp, ...this.deriv, ...this.vel]) t.dispose();
  }
}

function makeTexture(n: number, name: string): StorageTexture {
  const t = new StorageTexture(n, n);
  t.type = HalfFloatType;
  t.wrapS = RepeatWrapping;
  t.wrapT = RepeatWrapping;
  t.magFilter = LinearFilter;
  t.minFilter = LinearFilter;
  t.generateMipmaps = false;
  t.name = name;
  return t;
}
