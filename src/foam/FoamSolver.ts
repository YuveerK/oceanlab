/**
 * Persistent vessel foam / propeller churn field (§9.1, §9.2). Separate from ambient whitecaps
 * (which live in the FFT cascades), so sea-state changes never erase wake foam.
 *
 * State per cell (ping-pong storage buffers, world-anchored ring like the wake, same window centre):
 *   x  foam density 0..1 (fine bubbles / surface foam, lifetime τ_foam)
 *   y  churn 0..1 (dense aerated core, lifetime τ_churn; decays partly into foam)
 *   zw jet velocity (m/s, water frame) of the propeller wash, decays with τ_jet
 *
 * Step (one compute pass, ping-pong):
 *   u = wind drift + wake surface velocity ∇φ + jet + churn-scaled seeded curl-noise turbulence
 *   semi-Lagrangian advection  q(x) ← bilinear(q, x − u Δt)          (numerically diffusive; see docs)
 *   decay and sources (prop jet core, hull waterline/transom foam, steep wake crests)
 *
 * The propeller jet speed uses actuator-disk momentum theory: Δv = −V + √(V² + 2|T|/(ρA)), with V
 * the advance speed and A the disk area. Visual turbulence is an approximation, not resolved
 * propeller cavitation or bubble dynamics.
 */
import {
  Fn, If, abs, clamp, mix, exp, float, floor, instanceIndex, instancedArray, int, length, max, min, mx_noise_float, round,
  saturate, select, smoothstep, sqrt, textureStore, uint, uniform, uvec2, vec2, vec3, vec4, uniformArray,
  step as stepFn, atomicLoad, atomicStore,
} from 'three/tsl';
import { HalfFloatType, NearestFilter, RepeatWrapping, StorageTexture, Vector2, Vector4, type ComputeNode, type Node, type StorageBufferNode, type WebGPURenderer } from 'three/webgpu';
import { hullBottomY, type WakeSolver } from '../wake/WakeSolver';
import type { AdvectionScheme } from './FoamAdvect';
import { bilinearLoad } from '../rendering/TexelFetch';

/** Period (s) of the two-phase advected foam-pattern coordinates (layer B offset by half). */
export const FOAM_UV_PERIOD = 4;

/** Shed vortex slots (see FoamSolver.vortices). */
export const MAX_VORTICES = 16;
import { bowWave, type BowWaveInputs } from '../wake/BowWave';
import { withNear, type NearWakeLayer } from '../wake/NearWake';

/** Periodic bilinear sample of `buf` (n×n ring) at continuous cell coordinates (centres at i + ½). */
function bilinearOf(buf: StorageBufferNode<'vec4'>, n: number) {
  const fetch = (ix: Node<'int'>, iz: Node<'int'>) => buf.element(iz.bitAnd(int(n - 1)).mul(int(n)).add(ix.bitAnd(int(n - 1))));
  return (p: Node<'vec2'>): Node<'vec4'> => {
    const q = p.sub(0.5);
    const f0 = floor(q);
    const f = q.sub(f0);
    const x0 = int(f0.x);
    const z0 = int(f0.y);
    const a = fetch(x0, z0);
    const b = fetch(x0.add(1), z0);
    const c = fetch(x0, z0.add(1));
    const d = fetch(x0.add(1), z0.add(1));
    return a.mul(float(1).sub(f.x)).add(b.mul(f.x)).mul(float(1).sub(f.y)).add(c.mul(float(1).sub(f.x)).add(d.mul(f.x)).mul(f.y));
  };
}

/** Component-wise min and max of the four cells a bilinear sample at `p` reads. */
function cornerRangeOf(buf: StorageBufferNode<'vec4'>, n: number) {
  const fetch = (ix: Node<'int'>, iz: Node<'int'>) => buf.element(iz.bitAnd(int(n - 1)).mul(int(n)).add(ix.bitAnd(int(n - 1))));
  return (p: Node<'vec2'>): [Node<'vec4'>, Node<'vec4'>] => {
    const f0 = floor(p.sub(0.5));
    const x0 = int(f0.x);
    const z0 = int(f0.y);
    const a = fetch(x0, z0);
    const b = fetch(x0.add(1), z0);
    const c = fetch(x0, z0.add(1));
    const d = fetch(x0.add(1), z0.add(1));
    return [min(min(a, b), min(c, d)), max(max(a, b), max(c, d))];
  };
}

/** 5-point Laplacian (unscaled) of `buf` at ring cell i. */
function lap4Of(buf: StorageBufferNode<'vec4'>, n: number) {
  return (i: Node<'uint'>): Node<'vec4'> => {
    const ix = int(i.bitAnd(uint(n - 1)));
    const iz = int(i.shiftRight(uint(Math.log2(n))));
    const at = (x: Node<'int'>, z: Node<'int'>) => buf.element(z.bitAnd(int(n - 1)).mul(int(n)).add(x.bitAnd(int(n - 1))));
    return at(ix.sub(1), iz).add(at(ix.add(1), iz)).add(at(ix, iz.sub(1))).add(at(ix, iz.add(1))).sub(at(ix, iz).mul(4));
  };
}

export interface FoamParams {
  n: number;
  size: number;
  foamLifetime: number;
  churnLifetime: number;
  jetLifetime: number;
}

// Foam lifetime is the visible e-folding time of surface whitewater; real wake foam breaks into lace
// within seconds and is mostly gone after ~20 s (the density keeps fading below visibility).
export const DEFAULT_FOAM: FoamParams = { n: 1024, size: 256, foamLifetime: 8, churnLifetime: 3, jetLifetime: 0.6 };

export class FoamSolver {
  readonly n: number;
  readonly size: number;
  readonly texture: StorageTexture;
  readonly uDt = uniform(1 / 60);
  readonly uTime = uniform(0);
  readonly uFoamTau = uniform(8);
  readonly uChurnTau = uniform(3);
  readonly uJetTau = uniform(0.6);
  /** Wind drift of surface foam (m/s, scene frame), ≈ 3 % of U10 [documented assumption]. */
  readonly uDrift = uniform(new Vector2());
  /** Propeller: position (scene x, z), jet direction (unit, water frame), Δv (m/s), strength 0..1. */
  readonly uPropPos = uniform(new Vector2());
  readonly uJetDir = uniform(new Vector2(-1, 0));
  readonly uJetDv = uniform(0);
  readonly uJetStrength = uniform(0);
  readonly uSurfaceStrength = uniform(0);
  /**
   * Aeration source strength, smoothed over ~0.7 s. Entrained air persists through brief prop
   * ventilation / porpoising, so the wash stays continuous instead of pulsing into separate blobs.
   */
  readonly uWashStrength = uniform(0);
  readonly uPropMotion = uniform(new Vector2());
  /** Drive axis in the world (unit, the direction ahead thrust pushes the boat; follows the helm). */
  readonly uDriveAxis = uniform(new Vector2(1, 0));
  /** Astern wash strength 0..1, smoothed (forward wash is uSurfaceStrength). */
  readonly uReverseStrength = uniform(0);
  /** Backing down against headway, 0..1: astern thrust × forward speed (transom boil, aeration). */
  readonly uBrake = uniform(0);
  /** Hull water-relative speed (m/s) for waterline/transom foam. */
  readonly uHullSpeed = uniform(0);
  /** Steep wake crests: slope threshold band for breaking foam. */
  readonly uCrestSlope = uniform(new Vector2(0.28, 0.5));
  /** Curl-noise eddy speed (m/s) at full churn; small eddies erode edges without snaking the trail. */
  readonly uTurbulence = uniform(0.9);
  /** Near-field bow-wave inputs (shared with rendering and water queries). */
  readonly bowInputs: BowWaveInputs;
  private readonly F: [StorageBufferNode<'vec4'>, StorageBufferNode<'vec4'>];
  /** Second state: (foam age s, turbulence intensity k, subsurface air, breaking intensity). */
  private readonly G: [StorageBufferNode<'vec4'>, StorageBufferNode<'vec4'>];
  /** MacCormack predictor (semi-Lagrangian estimate) of both states, and the cell velocity. */
  private readonly hatF: StorageBufferNode<'vec4'>;
  /** Advected pattern displacements (dA.xy, dB.xy), ping-pong, and their texture for shading. */
  private readonly H: [StorageBufferNode<'vec4'>, StorageBufferNode<'vec4'>];
  readonly uvTexture: StorageTexture;
  /** 1 on the step a layer is reset (A at t = k·T, B at t = (k + ½)·T). */
  readonly uResetA = uniform(0);
  readonly uResetB = uniform(0);
  private lastPhase = 0;
  private readonly hatG: StorageBufferNode<'vec4'>;
  private readonly velBuf: StorageBufferNode<'vec4'>;
  /**
   * Transport scheme (see FoamAdvect.ts, the CPU reference and tests): limited MacCormack keeps
   * foam features sharp (blob peak after 3 s at 0.25 m cells: 0.83 vs 0.46 semi-Lagrangian).
   */
  scheme: AdvectionScheme = 'maccormack';
  private predictors!: [ComputeNode, ComputeNode];
  private mcKernels!: [ComputeNode, ComputeNode];
  /**
   * Spray re-entry deposits per cell, quantised ×1000 (atomicMax by SpraySystem, consumed and
   * cleared here). Atomic max is order-independent, so the result is deterministic.
   */
  readonly deposit: StorageBufferNode<'uint'>;
  /** rgba: (foam age s, turbulence intensity, subsurface air, breaking intensity). */
  readonly fieldTexture: StorageTexture;
  /** e-folding times (s): turbulence decay, bubble-cloud rise/dissolution. */
  readonly uTkeTau = uniform(1.5);
  readonly uAirTau = uniform(3.5);
  /**
   * Coherent shed vortices (Lamb–Oseen): (x, z, circulation Γ m²/s, core radius rc m); Γ = 0 off.
   * Updated on the CPU by WakeSystem (transom/propeller shedding, core growth, decay).
   */
  readonly vortices: Vector4[] = Array.from({ length: MAX_VORTICES }, () => new Vector4());
  readonly uVortices = uniformArray(this.vortices, 'vec4');
  private readonly kernels: [ComputeNode, ComputeNode];
  private readonly clearNode: ComputeNode;
  private parity = 0;

  constructor(
    private readonly renderer: WebGPURenderer,
    private readonly wake: WakeSolver,
    readonly params: FoamParams = DEFAULT_FOAM,
    /** Nested fine wake layer, blended over the far field for crest foam and transport. */
    private readonly near?: NearWakeLayer,
  ) {
    this.n = params.n;
    this.size = params.size;
    this.uFoamTau.value = params.foamLifetime;
    this.uChurnTau.value = params.churnLifetime;
    this.uJetTau.value = params.jetLifetime;
    const nn = this.n * this.n;
    this.bowInputs = {
      boatPosition: wake.uBoatPos.xz,
      boatForward: vec2(wake.uBoatR0.x, wake.uBoatR2.x),
      boatSpeed: length(wake.uBoatVel),
      boatVelocity: this.uPropMotion,
      amplitude: wake.uBowWave,
      amplitudeMax: wake.uBowWaveMax,
      turnRate: wake.uTurnRate,
      track: wake.uTrack,
    };
    this.F = [instancedArray(nn, 'vec4'), instancedArray(nn, 'vec4')];
    this.G = [instancedArray(nn, 'vec4'), instancedArray(nn, 'vec4')];
    this.hatF = instancedArray(nn, 'vec4');
    this.H = [instancedArray(nn, 'vec4'), instancedArray(nn, 'vec4')];
    this.uvTexture = new StorageTexture(this.n, this.n);
    this.uvTexture.type = HalfFloatType;
    this.uvTexture.wrapS = RepeatWrapping;
    this.uvTexture.wrapT = RepeatWrapping;
    this.uvTexture.magFilter = NearestFilter;
    this.uvTexture.minFilter = NearestFilter;
    this.uvTexture.generateMipmaps = false;
    this.uvTexture.name = 'vesselFoamUv';
    this.hatG = instancedArray(nn, 'vec4');
    this.velBuf = instancedArray(nn, 'vec4');
    this.deposit = instancedArray(nn, 'uint').toAtomic();
    this.fieldTexture = new StorageTexture(this.n, this.n);
    this.fieldTexture.type = HalfFloatType;
    this.fieldTexture.wrapS = RepeatWrapping;
    this.fieldTexture.wrapT = RepeatWrapping;
    this.fieldTexture.magFilter = NearestFilter;
    this.fieldTexture.minFilter = NearestFilter;
    this.fieldTexture.generateMipmaps = false;
    this.fieldTexture.name = 'vesselFoamFields';
    this.texture = new StorageTexture(this.n, this.n);
    this.texture.type = HalfFloatType;
    this.texture.wrapS = RepeatWrapping;
    this.texture.wrapT = RepeatWrapping;
    this.texture.magFilter = NearestFilter;
    this.texture.minFilter = NearestFilter;
    this.texture.generateMipmaps = false;
    this.texture.name = 'vesselFoam';
    const [h0, h1] = this.H;
    this.kernels = [this.build(this.F[0], this.F[1], this.G[0], this.G[1], false, h0, h1), this.build(this.F[1], this.F[0], this.G[1], this.G[0], false, h1, h0)];
    this.predictors = [this.buildPredictor(this.F[0], this.G[0]), this.buildPredictor(this.F[1], this.G[1])];
    this.mcKernels = [this.build(this.F[0], this.F[1], this.G[0], this.G[1], true, h0, h1), this.build(this.F[1], this.F[0], this.G[1], this.G[0], true, h1, h0)];
    const [a, b] = this.F;
    const [ga, gb] = this.G;
    const dep = this.deposit;
    const ftex = this.fieldTexture;
    const uvt = this.uvTexture;
    const tex = this.texture;
    const n = this.n;
    const log2n = Math.log2(n);
    this.clearNode = Fn(() => {
      a.element(instanceIndex).assign(vec4(0));
      b.element(instanceIndex).assign(vec4(0));
      ga.element(instanceIndex).assign(vec4(0));
      gb.element(instanceIndex).assign(vec4(0));
      h0.element(instanceIndex).assign(vec4(0));
      h1.element(instanceIndex).assign(vec4(0));
      textureStore(uvt, uvec2(instanceIndex.bitAnd(uint(n - 1)), instanceIndex.shiftRight(uint(log2n))), vec4(0));
      atomicStore(dep.element(instanceIndex), uint(0));
      textureStore(tex, uvec2(instanceIndex.bitAnd(uint(n - 1)), instanceIndex.shiftRight(uint(log2n))), vec4(0));
      textureStore(ftex, uvec2(instanceIndex.bitAnd(uint(n - 1)), instanceIndex.shiftRight(uint(log2n))), vec4(0));
    })().compute(nn, [64]);
  }

  get dx(): number {
    return this.size / this.n;
  }

  /** World position of ring cell i (window-relative image nearest the centre) and its window radius. */
  private cellWorld(i: Node<'uint'>): { xw: Node<'vec2'>; r: Node<'float'> } {
    const n = this.n;
    const L = this.size;
    const dx = L / n;
    const w = this.wake;
    const ix = i.bitAnd(uint(n - 1));
    const iz = i.shiftRight(uint(Math.log2(n)));
    const pos = vec2(float(ix), float(iz)).add(0.5).mul(dx);
    const rel = pos.sub(w.uCenter).toVar();
    rel.subAssign(round(rel.div(L)).mul(L));
    const r = max(abs(rel.x), abs(rel.y)).div(L / 2);
    return { xw: w.uCenter.add(rel).toVar(), r };
  }

  /**
   * Foam transport velocity at a cell: wind drift + wake surface velocity + propeller jet +
   * coherent shed vortices (Lamb–Oseen) + curl-noise sub-grid eddies with speed ∝ √k.
   */
  private transportVelocity(xw: Node<'vec2'>, cur: Node<'vec4'>, gcur: Node<'vec4'>, flow: Node<'vec4'>): Node<'vec2'> {
    const u = this;
    const np = vec3(xw.mul(0.9), u.uTime.mul(0.5));
    const e = 0.2;
    const n0 = mx_noise_float(np);
    const nx = mx_noise_float(np.add(vec3(e, 0, 0)));
    const nz = mx_noise_float(np.add(vec3(0, e, 0)));
    const curl = vec2(nz.sub(n0), n0.sub(nx)).div(e);
    const turb = curl.mul(u.uTurbulence).mul(sqrt(max(gcur.y, 0)).mul(0.85).add(min(cur.x, 1).mul(0.06)));
    const vort = vec2(0).toVar();
    for (let k = 0; k < MAX_VORTICES; k++) {
      const vk = u.uVortices.element(k) as unknown as Node<'vec4'>;
      const d = xw.sub(vk.xy);
      const r2 = d.dot(d);
      If(vk.z.notEqual(0).and(r2.lessThan(vk.w.mul(vk.w).mul(36))), () => {
        // u_θ = Γ/(2πr)·(1 − e^{−r²/rc²}); perpendicular to d.
        const f = vk.z.div(r2.max(1e-4).mul(2 * Math.PI)).mul(float(1).sub(exp(r2.div(vk.w.mul(vk.w)).negate())));
        vort.addAssign(vec2(d.y.negate(), d.x).mul(f));
      });
    }
    return u.uDrift.add(flow.xy).add(cur.zw).add(turb).add(vort);
  }

  /** MacCormack predictor: semi-Lagrangian estimate of both states and the cell velocity. */
  private buildPredictor(src: StorageBufferNode<'vec4'>, gsrc: StorageBufferNode<'vec4'>): ComputeNode {
    const n = this.n;
    const dx = this.size / n;
    const w = this.wake;
    const Lw = w.size;
    const u = this;
    const bilinear = bilinearOf(src, n);
    const bilinearG = bilinearOf(gsrc, n);
    return Fn(() => {
      const i = instanceIndex;
      const { xw, r } = u.cellWorld(i);
      const hf = vec4(0).toVar();
      const hg = vec4(0).toVar();
      const vel = vec2(0).toVar();
      If(r.lessThan(0.97), () => {
        const flow = withNear(bilinearLoad(w.flowTexture, xw, Lw, w.n), xw, u.near, 'flow');
        vel.assign(u.transportVelocity(xw, src.element(i), gsrc.element(i), flow));
        const back = xw.sub(vel.mul(u.uDt)).div(dx);
        hf.assign(bilinear(back));
        hg.assign(bilinearG(back));
      });
      u.hatF.element(i).assign(hf);
      u.hatG.element(i).assign(hg);
      u.velBuf.element(i).assign(vec4(vel, 0, 0));
    })()
      .compute(n * n, [64])
      .setName('foamPredict');
  }

  private build(
    src: StorageBufferNode<'vec4'>, dst: StorageBufferNode<'vec4'>, gsrc: StorageBufferNode<'vec4'>, gdst: StorageBufferNode<'vec4'>,
    mc: boolean, hsrc: StorageBufferNode<'vec4'>, hdst: StorageBufferNode<'vec4'>,
  ): ComputeNode {
    const bilinearH = bilinearOf(hsrc, this.n);
    const uvt = this.uvTexture;
    const n = this.n;
    const log2n = Math.log2(n);
    const L = this.size;
    const dx = L / n;
    const w = this.wake;
    const Lw = w.size;
    const tex = this.texture;
    const u = this;
    const ftex = this.fieldTexture;
    const dep = this.deposit;
    const bilinear = bilinearOf(src, n);
    const bilinearG = bilinearOf(gsrc, n);
    return Fn(() => {
      const i = instanceIndex;
      const ix = i.bitAnd(uint(n - 1));
      const iz = i.shiftRight(uint(log2n));
      const pos = vec2(float(ix), float(iz)).add(0.5).mul(dx);
      const rel = pos.sub(w.uCenter).toVar();
      rel.subAssign(round(rel.div(L)).mul(L));
      const r = max(abs(rel.x), abs(rel.y)).div(L / 2);
      const xw = w.uCenter.add(rel).toVar();
      const out = vec4(0).toVar();
      const gout = vec4(0).toVar();
      const hout = vec4(0).toVar();
      /** Transport velocity written to the rendered texture (.zw) for flow-aligned foam shading. */
      const velOut = vec2(0).toVar();
      If(r.lessThan(0.97), () => {
        const cur = src.element(i);
        const gcur = gsrc.element(i);
        const flow = withNear(bilinearLoad(w.flowTexture, xw, Lw, w.n), xw, u.near, 'flow');
        const wk = withNear(bilinearLoad(w.wakeTexture, xw, Lw, w.n), xw, u.near, 'wake');
        let a: Node<'vec4'>;
        let ga: Node<'vec4'>;
        const velUsed = vec2(0).toVar();
        if (!mc) {
          const vel = u.transportVelocity(xw, cur, gcur, flow);
          velUsed.assign(vel);
          const back = xw.sub(vel.mul(u.uDt)).div(dx);
          a = bilinear(back);
          ga = bilinearG(back);
        } else {
          // MacCormack corrector (FoamAdvect.ts): F̃ = F̂ + ½(F − F̂(x + uΔt)), limited to the range of
          // the four cells the predictor interpolated (no new extrema), plus turbulent diffusion
          // D = 0.01 + 0.25·k m²/s on foam/churn (operator-split on the previous field).
          const vel = u.velBuf.element(i).xy;
          velUsed.assign(vel);
          const back = xw.sub(vel.mul(u.uDt)).div(dx);
          const fwd = xw.add(vel.mul(u.uDt)).div(dx);
          const hatF = u.hatF.element(i);
          const hatG = u.hatG.element(i);
          const corrF = hatF.add(cur.sub(bilinearOf(u.hatF, n)(fwd)).mul(0.5));
          const corrG = hatG.add(gcur.sub(bilinearOf(u.hatG, n)(fwd)).mul(0.5));
          const [loF, hiF] = cornerRangeOf(src, n)(back);
          const [loG, hiG] = cornerRangeOf(gsrc, n)(back);
          // Per component: revert to the predictor where the corrector leaves [lo, hi].
          const limF = mix(corrF, hatF, stepFn(1e-7, max(loF.sub(corrF), corrF.sub(hiF))));
          const limG = mix(corrG, hatG, stepFn(1e-7, max(loG.sub(corrG), corrG.sub(hiG))));
          const D = gcur.y.mul(0.25).add(0.01);
          const lap = lap4Of(src, n)(i).mul(D.mul(u.uDt).div(dx * dx));
          a = vec4(limF.xy.add(lap.xy), limF.zw);
          ga = limG;
        }
        const dt = u.uDt;
        const churnDecay = exp(dt.div(u.uChurnTau).negate());
        const churn = a.y.mul(churnDecay).toVar();
        const foamAged = a.x.mul(exp(dt.div(u.uFoamTau).negate()));
        const foam = foamAged.add(a.y.mul(float(1).sub(churnDecay)).mul(0.65)).toVar();
        const jet = a.zw.mul(exp(dt.div(u.uJetTau).negate())).toVar();
        // Source rates (1/s), applied with saturation dF = rate·(1 − F)·dt so overlapping sources
        // (a boat circling over its own wake) approach full coverage asymptotically, not linearly.
        const srcFoam = float(0).toVar();
        const srcChurn = float(0).toVar();

        // --- propeller wash: jet core along the thrust axis behind the propeller
        const toCell = xw.sub(u.uPropPos);
        If(length(toCell).lessThan(14).and(max(u.uJetStrength, u.uWashStrength).greaterThan(0.002)), () => {
          const along = toCell.dot(u.uJetDir);
          const segLen = u.uJetDv.mul(0.12).add(1.0);
          const t = clamp(along, 0, segLen);
          const perp = length(toCell.sub(u.uJetDir.mul(t)));
          // Astern the jet runs forward under the hull and fans out sideways around it.
          const rev = smoothstep(0.02, 0.2, u.uReverseStrength);
          const sigma = t.mul(mix(float(0.12), float(0.22), rev)).add(mix(float(0.28), float(0.42), rev));
          const g = exp(perp.mul(perp).div(sigma.mul(sigma).mul(-2))).mul(select(along.lessThan(-0.3), float(0), float(1)));
          const s = max(u.uJetStrength, u.uWashStrength).mul(g);
          srcChurn.addAssign(s.mul(2.8));
          srcFoam.addAssign(s.mul(0.8));
          const k = float(1).sub(exp(dt.mul(g).mul(-10)));
          jet.assign(jet.add(u.uJetDir.mul(u.uJetDv).sub(jet).mul(k.mul(min(u.uJetStrength.mul(4), 1)))));
        });

        // --- backing down against headway: the astern jet meets the oncoming flow at the transom,
        // ventilates and boils up as a dense aerated mound that spreads sideways.
        If(u.uBrake.greaterThan(0.01), () => {
          const d2 = toCell.dot(toCell);
          const boil = exp(d2.div(-2 * 1.1 * 1.1)).mul(u.uBrake);
          srcChurn.addAssign(boil.mul(2.4));
          srcFoam.addAssign(boil.mul(0.9));
        });

        // --- hull: waterline band and transom (water-relative speed driven)
        const bp = w.uBoatPos;
        const dxw = xw.x.sub(bp.x);
        const dzw = xw.y.sub(bp.z);
        If(abs(dxw).lessThan(6).and(abs(dzw).lessThan(6)).and(u.uHullSpeed.greaterThan(1.5)), () => {
          const lx = w.uBoatR0.x.mul(dxw).add(w.uBoatR2.x.mul(dzw));
          const lz = w.uBoatR0.z.mul(dxw).add(w.uBoatR2.z.mul(dzw));
          const ly = hullBottomY(lx, lz);
          const yw = bp.y.add(w.uBoatR1.x.mul(lx)).add(w.uBoatR1.y.mul(min(ly, 5))).add(w.uBoatR1.z.mul(lz));
          const plane = w.uPlane.x.add(w.uPlane.y.mul(dxw)).add(w.uPlane.z.mul(dzw));
          const depth = plane.sub(yw);
          const speedF = smoothstep(1.5, 9.0, u.uHullSpeed);
          // Waterline: the edge of the wetted footprint (shallow immersion), where spray sheets separate.
          const band = smoothstep(0.0, 0.03, depth).mul(float(1).sub(smoothstep(0.06, 0.16, depth))).mul(select(ly.lessThan(100), float(1), float(0)));
          srcFoam.addAssign(band.mul(speedF).mul(1.4));
          srcChurn.addAssign(band.mul(speedF).mul(0.6));
          // Transom: separated flow behind the stern.
          const behind = smoothstep(-2.6, -3.1, lx).mul(float(1).sub(smoothstep(-4.2, -5.5, lx)));
          const across = float(1).sub(smoothstep(0.7, 1.05, abs(lz)));
          srcChurn.addAssign(behind.mul(across).mul(speedF).mul(2.5));
        });

        // --- breaking intensity (0..1) from several criteria (see docs/research.md, Phase 3D):
        //  (a) geometric steepness |∇η| against the Stokes/Miche limit (onset ≈ 0.28, limit ≈ 0.44)
        //      on a crest (η > 0)                                         — physically motivated;
        //  (b) kinematic ratio B = (u·ĝ)/c, surface particle speed along the slope direction over the
        //      local crest speed c = |η_t|/|∇η|; onset B ≈ 0.85 (Barthelemy et al. 2018) — physically
        //      motivated, but u is the LINEAR surface velocity, so B is underestimated near breaking;
        //  (c) surface convergence −∇·u gathers foam where flow compresses      — empirical;
        //  (d) the bow-wave crest term (hull impact region)                    — empirical.
        const slope = length(wk.yz);
        const onCrest = smoothstep(-0.01, 0.05, wk.x);
        const geometric = smoothstep(u.uCrestSlope.x, u.uCrestSlope.y, slope).mul(onCrest);
        const cLocal = abs(wk.w).div(max(slope, 0.02)).max(0.3);
        const gHat = wk.yz.div(max(slope, 1e-4));
        const B = abs(flow.xy.dot(gHat)).div(cLocal);
        const kinematic = smoothstep(0.6, 0.85, B).mul(onCrest).mul(smoothstep(0.08, 0.2, slope));
        const fe = dx * 2;
        const fxp = withNear(bilinearLoad(w.flowTexture, xw.add(vec2(fe, 0)), Lw, w.n), xw.add(vec2(fe, 0)), u.near, 'flow');
        const fzp = withNear(bilinearLoad(w.flowTexture, xw.add(vec2(0, fe)), Lw, w.n), xw.add(vec2(0, fe)), u.near, 'flow');
        const divU = fxp.x.sub(flow.x).add(fzp.y.sub(flow.y)).div(fe);
        const convergence = smoothstep(0.15, 0.6, divU.negate()).mul(onCrest).mul(0.5);
        // Intermittency (EMPIRICAL): breaking on divergent waves is sporadic in time — individual events
        // of a few metres and ~1–3 s. A world-anchored space–time noise gates the sources, so a crest
        // that stays steady in the boat frame leaves broken patches with dark gaps, not a solid ribbon.
        const events = smoothstep(0.42, 0.62, mx_noise_float(vec3(xw.mul(0.3), u.uTime.mul(0.45))).mul(0.5).add(0.5));
        const breaking = saturate(geometric.max(kinematic).add(convergence).add(bowWave(xw, u.bowInputs).y.mul(1.6)).mul(events.mul(0.85).add(0.15))).toVar();
        srcFoam.addAssign(breaking.mul(1.4));
        // --- spray re-entry: droplets landing on the surface leave small foam patches.
        srcFoam.addAssign(min(float(atomicLoad(dep.element(i))).mul(0.001), 1).mul(6));
        foam.addAssign(srcFoam.mul(dt).mul(float(1).sub(saturate(foam))));
        churn.addAssign(srcChurn.mul(dt).mul(float(1).sub(saturate(churn))));

        out.assign(vec4(clamp(foam, 0, 1), clamp(churn, 0, 1), jet));

        // --- second state, advected with the same velocity:
        // foam age: mass-weighted; new foam enters at age 0 (age_new = (age + dt)·F_old / F_new).
        const fOld = max(foamAged, 1e-4);
        const age = ga.x.add(dt).mul(min(fOld.div(max(out.x, 1e-4)), 1));
        // turbulence intensity k: produced by the propeller/transom churn and breaking, decays.
        const k = ga.y.mul(exp(dt.div(u.uTkeTau).negate())).add(srcChurn.mul(0.9).add(breaking.mul(0.5)).mul(dt).mul(float(1).sub(saturate(ga.y))));
        // subsurface air: entrained by churn and breaking, lost by bubble rise/dissolution.
        const air = ga.z.mul(exp(dt.div(u.uAirTau).negate())).add(srcChurn.mul(1.1).add(breaking.mul(0.7)).mul(dt).mul(float(1).sub(saturate(ga.z))));
        gout.assign(vec4(select(out.x.lessThan(0.002), float(0), min(age, 120)), clamp(k, 0, 1), clamp(air, 0, 1), breaking));
        // Pattern displacements: semi-Lagrangian advection plus the local displacement u·Δt; each
        // layer is zeroed on its reset step. Capped at 12 m (beyond that the layer has faded anyway).
        velOut.assign(velUsed);
        const hb = bilinearH(xw.sub(velUsed.mul(u.uDt)).div(dx)).add(vec4(velUsed, velUsed).mul(u.uDt));
        const hc = clamp(hb, vec4(-12), vec4(12));
        hout.assign(vec4(select(u.uResetA.greaterThan(0.5), vec2(0), hc.xy), select(u.uResetB.greaterThan(0.5), vec2(0), hc.zw)));
      });
      dst.element(i).assign(out);
      gdst.element(i).assign(gout);
      atomicStore(dep.element(i), uint(0));
      // Rendered texture: (foam, churn, transport velocity) — the jet velocity stays in the state.
      textureStore(tex, uvec2(ix, iz), vec4(out.x, out.y, velOut));
      textureStore(ftex, uvec2(ix, iz), gout);
      hdst.element(i).assign(hout);
      textureStore(uvt, uvec2(ix, iz), hout);
    })()
      .compute(n * n, [64])
      .setName('foamStep');
  }

  step(dt: number, time: number): void {
    this.uDt.value = dt;
    this.uTime.value = time;
    const ph = time / FOAM_UV_PERIOD;
    this.uResetA.value = Math.floor(ph) !== Math.floor(this.lastPhase) ? 1 : 0;
    this.uResetB.value = Math.floor(ph + 0.5) !== Math.floor(this.lastPhase + 0.5) ? 1 : 0;
    this.lastPhase = ph;
    if (this.scheme === 'maccormack') this.renderer.compute([this.predictors[this.parity], this.mcKernels[this.parity]]);
    else this.renderer.compute(this.kernels[this.parity]);
    this.parity ^= 1;
  }

  clear(): void {
    this.uSurfaceStrength.value = 0;
    this.uWashStrength.value = 0;
    this.uReverseStrength.value = 0;
    this.uBrake.value = 0;
    this.renderer.compute(this.clearNode);
    this.parity = 0;
  }

  /** Current state buffer (after the last step), for tests. */
  get debugState(): StorageBufferNode<'vec4'> {
    return this.F[this.parity];
  }

  dispose(): void {
    for (const k of this.kernels) k.dispose();
    this.clearNode.dispose();
    this.texture.dispose();
    this.fieldTexture.dispose();
    this.uvTexture.dispose();
  }
}

