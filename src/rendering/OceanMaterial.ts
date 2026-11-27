/**
 * Ocean surface material (TSL). Linear-light radiance; tone mapping/sRGB happen once in output.
 *
 * Geometry (vertex):
 *   CDLOD patch → morph odd vertices toward the coarser grid → sample cascades at the undisplaced
 *   world position x0 → x = x0 + (λDx, η, λDz). Cascades are faded per vertex spacing so the mesh
 *   never displaces frequencies it cannot represent; their slopes still shade the pixel.
 *
 * Shading (fragment):
 *   - Per-cascade footprint fade a_c from the pixel footprint vs the cascade's shortest wavelength.
 *     The removed slope variance Σ(1−a_c)σ²_c is added to the GGX roughness (α² = α0² + σ²), the
 *     filtering idea of Bruneton/Dupuy (cf. [R8]); this replaces mipmaps on the storage textures.
 *   - Normal from displaced tangents: N = Tz × Tx, Tx = (1+λDxx, ηx, λDxz), Tz = (λDxz, ηz, 1+λDzz).
 *   - Schlick Fresnel with F0 = 0.0204 (IOR 1.333); PMREM sky reflection; GGX sun with
 *     height-correlated Smith visibility; extended disk via a minimum α.
 *   - Water body: R ≈ 0.33 b_b/(a+b_b) upwelling under downwelling irradiance, transmitted (1−F).
 *   - Crest transmission ("SSS") term: artistic approximation, labelled as such.
 *   - Whitecap foam from the per-cascade Jacobian accumulation (+ vessel foam when present),
 *     lit diffusely; procedural noise only modulates the physically driven density.
 */
import {
  Fn, abs, clamp, cameraPosition, dot, exp, float, fwidth, instancedBufferAttribute, length, max, min, mix,
  mx_noise_float, normalize, pmremTexture, positionGeometry, positionWorld, pow, reflect, round, floor, select,
  smoothstep, sqrt, texture, uniform, varyingProperty, vec2, vec3, vec4, fract, If, saturate, int, Discard,
  screenUV, positionView, viewportSharedTexture,
} from 'three/tsl';
import { Color, InstancedBufferAttribute, MeshBasicNodeMaterial, Vector2, Vector3, Vector4, type Node, type CubeTexture, type StorageTexture, type Texture } from 'three/webgpu';
import type { WaveCascades } from '../ocean/WaveCascades';
import { defaultBands } from '../ocean/Spectrum';
import { wakeDetailHeight } from '../wake/WakeDetail';
import { farWithCoarse, nearWeight, withNear, type CoarseWakeLayer, type NearWakeLayer } from '../wake/NearWake';
import { hullBottomY, hullHalfBreadth } from '../wake/WakeSolver';
import { FOAM_UV_PERIOD } from '../foam/FoamSolver';
import { sceneViewZ } from './SceneDepth';
import { bilinearLoad } from './TexelFetch';
import { bowWave, trackFrameFull, type BowWaveInputs, type TrackFrame } from '../wake/BowWave';

const floatUniform = (v: number) => uniform(v);
const vec2Uniform = (v: Vector2) => uniform(v);
export type FloatUniform = ReturnType<typeof floatUniform>;
export type Vec2Uniform = ReturnType<typeof vec2Uniform>;

/**
 * Optional local interaction fields (wake + vessel foam). Both are world-anchored ring textures
 * sampled with RepeatWrapping at uv = x / domainSize; only cells inside the active window
 * (centred on domainCenter) are valid, so sampling is windowed.
 */
export interface LocalFieldInputs {
  /** rgba: (η, ∂η/∂x, ∂η/∂z, ∂η/∂t). */
  wakeTexture: StorageTexture;
  /** rgba: (foam density, churn, current x, current z). */
  foamTexture: StorageTexture | Texture;
  domainSize: FloatUniform;
  domainCenter: Vec2Uniform;
  /** Normalised radius (0..1 of half-size) where the blend window starts to fade. */
  windowInner: FloatUniform;
  foamDomainSize: FloatUniform;
  foamDomainCenter: Vec2Uniform;
  detailTime: FloatUniform;
  /** Centre of the coarse hull panels; unresolved ripples fade out directly underneath them. */
  detailBoatPosition: Node<'vec2'>;
  propPosition: Vec2Uniform;
  propDirection: Vec2Uniform;
  propMotion: Vec2Uniform;
  propStrength: FloatUniform;
  propJetSpeed: FloatUniform;
  /** Drive axis (unit, world xz, ahead thrust direction); enables helm-following / astern wash. */
  propAxis?: Vec2Uniform;
  /** Astern wash strength (smoothed) and backing-down intensity. */
  propReverse?: FloatUniform;
  propBrake?: FloatUniform;
  /** Near-field bow wave (optional). */
  bowWave?: BowWaveInputs;
  /** Far-field flow (ux, uz, P_σ/g, 0) for debug views (optional). */
  flowTexture?: StorageTexture;
  /** Grid resolutions of the foam and far-wake rings (for sampler-free texel fetches). */
  foamGridN?: number;
  wakeGridN?: number;
  /** Advected foam-pattern displacements (dA.xy, dB.xy), optional (FoamSolver.uvTexture). */
  foamUvTexture?: StorageTexture;
  /** Vessel-foam second state (age s, turbulence, subsurface air, breaking), optional. */
  foamFieldTexture?: StorageTexture;
  /**
   * Hull water-exclusion (optional): boat pose (position and rotation rows of local→world R).
   * Ocean fragments inside the hull outline and above its bottom are inside the boat and are
   * discarded, so water never shows through an open cockpit or a low freeboard.
   */
  hullMask?: { position: Node<'vec3'>; r0: Node<'vec3'>; r1: Node<'vec3'>; r2: Node<'vec3'> };
  /** Coarse far-wake continuation beneath the far field (optional). */
  coarse?: CoarseWakeLayer;
  /** Far foam history (foam, air, age) continuing the trail beyond the fine foam domain. */
  foamHistory?: { texture: StorageTexture | Texture; size: number; n: number; center: Node<'vec2'> };
  /** Nested 0.125 m wake layer around the hull (optional), blended over the far field. */
  near?: NearWakeLayer;
}

function makeUniforms() {
  return {
    sunDir: uniform(new Vector3(0, 1, 0)),
    sunIrr: uniform(new Color(1, 1, 1)),
    absorption: uniform(new Vector3(0.45, 0.068, 0.018)),
    backscatter: uniform(new Vector3(0.0009, 0.0016, 0.0032)),
    fogDensity: uniform(1 / 60000),
    /** Expected slope variance per cascade (resolved spectrum), for footprint filtering. */
    slopeVar: uniform(new Vector4(0.01, 0.005, 0.002, 0.001)),
    /**
     * Slope variance below every cascade: Cox–Munk measured mss minus the resolved spectrum's mss
     * (floored), so total surface slope statistics match sun-glitter measurements (App.setSeaState).
     */
    residualMss: uniform(0.004),
    sssStrength: uniform(1.0),
    foamStrength: uniform(1.0),
    debugMode: uniform(0),
    maxAmplitude: uniform(12),
    hsScale: uniform(1),
    /** Water depth (m) and sea-floor albedo for the shallow-water reflectance term. */
    waterDepth: uniform(500),
    bottomAlbedo: uniform(new Vector3(0.32, 0.3, 0.24)),
  };
}

export interface OceanMaterialHandles {
  material: MeshBasicNodeMaterial;
  instanceA: InstancedBufferAttribute;
  instanceB: InstancedBufferAttribute;
  uniforms: ReturnType<typeof makeUniforms>;
}

export const DEBUG_MODES = [
  'shaded', 'normals', 'jacobian', 'foam', 'height', 'wake', 'window',
  'ambient height', 'surface velocity', 'wave pressure', 'breaking', 'foam age', 'turbulence', 'bubbles', 'grids',
  'normal: swell+wind', 'normal: capillary', 'normal: wake', 'roughness', 'boat reflection',
] as const;

/** Optional depth-aware / reflection features (see SceneDepth.ts and OceanSurface). */
export interface OceanRenderOptions {
  /**
   * Planar reflection of the boat (three `reflector()` node, rendering only layer-0 objects: the
   * hull and outboard; sky reflection stays the roughness-aware environment map). Its alpha is
   * coverage: transparent where nothing was reflected.
   */
  reflection?: Node<'vec4'> & { uvNode: Node<'vec2'> };
  /** Screen-space refraction of objects drawn before the ocean (the submerged hull). */
  refraction?: boolean;
}

export function createOceanMaterial(
  cascades: WaveCascades,
  envTexture: CubeTexture | Texture,
  gridCells: number,
  maxInstances: number,
  local: LocalFieldInputs | null,
  options: OceanRenderOptions = {},
): OceanMaterialHandles {
  const instanceA = new InstancedBufferAttribute(new Float32Array(maxInstances * 4), 4);
  const instanceB = new InstancedBufferAttribute(new Float32Array(maxInstances * 2), 2);
  instanceA.setUsage(35048 /* DynamicDrawUsage */);
  instanceB.setUsage(35048);

  const uniforms = makeUniforms();
  const lam = cascades.uChoppiness;
  const sizes = cascades.cascades.map((c) => c.size);
  const n = cascades.n;
  const bands = defaultBands(cascades.cascades);
  // Shortest represented wavelength per cascade (upper band edge).
  const lambdaMin = cascades.cascades.map((c, i) =>
    i < bands.crossovers.length ? (2 * Math.PI) / bands.crossovers[i][1] : (2 * c.size) / c.n,
  );

  const vUndisplaced = varyingProperty('vec2', 'vUndisplaced');
  const vSpacing = varyingProperty('float', 'vSpacing');
  const vHeight = varyingProperty('float', 'vHeight');
  /** Background-sea (cascade) height only; local wake height is re-evaluated per pixel. */
  const vSeaHeight = varyingProperty('float', 'vSeaHeight');

  const uvOf = (xz: Node<'vec2'>, c: number) => xz.div(sizes[c]).add(0.5 / n);

  // ------------------------------------------------------------------ vertex
  const positionNode = Fn(() => {
    const ia = instancedBufferAttribute<'vec4'>(instanceA, 'vec4');
    const ib = instancedBufferAttribute<'vec2'>(instanceB, 'vec2');
    const grid = positionGeometry.xz; // [0,1]²
    const isHalf = ia.w.greaterThan(0.5);
    const idx = round(grid.mul(gridCells));
    const idxEff = select(isHalf, floor(idx.mul(0.5)), idx);
    const cellsEff = select(isHalf, float(gridCells / 2), float(gridCells));
    const spacing = ia.z.div(cellsEff);
    const xz = ia.xy.add(idxEff.mul(spacing)).toVar();
    const camY = cameraPosition.y;
    const d = length(vec3(xz.x.sub(cameraPosition.x), max(abs(camY).sub(uniforms.maxAmplitude), 0), xz.y.sub(cameraPosition.z)));
    const k = clamp(d.sub(ib.x).div(ib.y.sub(ib.x)), 0, 1);
    xz.subAssign(fract(idxEff.mul(0.5)).mul(2).mul(spacing).mul(k));
    const effSpacing = spacing.mul(k.add(1));
    // Vertex weights per cascade: displace only what the local vertex spacing can represent.
    const disp = vec3(0).toVar();
    for (let c = 0; c < sizes.length; c++) {
      const lmin = lambdaMin[c];
      // Bands shorter than the finest mesh spacing (~4 cm) only shade normals.
      if (lmin * 0.4 < 0.04) continue;
      const w = float(1).sub(smoothstep(lmin * 0.12, lmin * 0.4, effSpacing));
      const s = texture(cascades.disp[c], uvOf(xz, c)).level(float(0));
      disp.addAssign(vec3(s.x.mul(lam), s.y, s.z.mul(lam)).mul(w));
    }
    vSeaHeight.assign(disp.y);
    if (local) {
      // Local disturbances are anchored to world space, including under choppy seas.
      const waterXZ = xz.add(disp.xz);
      const rel = waterXZ.sub(local.domainCenter).div(local.domainSize.mul(0.5));
      const r = max(abs(rel.x), abs(rel.y));
      const win = float(1).sub(smoothstep(local.windowInner, float(0.98), r));
      const wk = withNear(farWithCoarse(bilinearLoad(local.wakeTexture, waterXZ, local.domainSize, local.wakeGridN ?? 512), win, waterXZ, local.coarse, 'wake'), waterXZ, local.near, 'wake');
      disp.y.addAssign(wk.x);
      // Sub-metre wake detail (bow-wave crest, turbulence, prop wash) only displaces vertices fine
      // enough to represent it; coarser (distant) patches get it through the per-pixel normals.
      // Displacing a 0.5 m crest on 1–2 m triangles drew sawtooth facets along the wake arms.
      disp.y.addAssign(wakeDetailHeight(waterXZ, local).mul(float(1).sub(smoothstep(0.25, 0.7, effSpacing))));
    }
    vUndisplaced.assign(xz);
    vSpacing.assign(effSpacing);
    vHeight.assign(disp.y);
    return vec3(xz.x.add(disp.x), disp.y, xz.y.add(disp.z));
  })();

  // ------------------------------------------------------------------ fragment
  const colorNode = Fn(() => {
    /** Localised hull lighting terms: sun shadow (0 = shadowed) and sky occlusion near the hull. */
    const hullShadow = float(1).toVar();
    const hullAO = float(1).toVar();
    if (local && local.hullMask) {
      const hm = local.hullMask;
      const toLocal = (w: Node<'vec3'>) => {
        const d = w.sub(hm.position);
        // local = Rᵀ d (columns of the row-major R).
        return vec3(
          hm.r0.x.mul(d.x).add(hm.r1.x.mul(d.y)).add(hm.r2.x.mul(d.z)),
          hm.r0.y.mul(d.x).add(hm.r1.y.mul(d.y)).add(hm.r2.y.mul(d.z)),
          hm.r0.z.mul(d.x).add(hm.r1.z.mul(d.y)).add(hm.r2.z.mul(d.z)),
        );
      };
      const d0 = positionWorld.sub(hm.position);
      If(abs(d0.x).lessThan(12).and(abs(d0.z).lessThan(12)), () => {
        const p = toLocal(positionWorld);
        const bottom = hullBottomY(p.x, p.z);
        Discard(bottom.lessThan(100).and(p.y.greaterThan(bottom.add(0.03))));
        // Contact shadow: march toward the sun to the hull's mid-height (local y ≈ 0.7 m) and test
        // the hull outline there; soft edge ≈ 0.25 m (sun disc + hull curvature). Analytic, so no
        // shadow-map pass; covers the boat's own shadow on nearby water only.
        const Lw = uniforms.sunDir;
        const t = float(0.7).sub(positionWorld.y.sub(hm.position.y)).div(max(Lw.y, 0.08));
        const q = toLocal(positionWorld.add(Lw.mul(max(t, 0))));
        const half = hullHalfBreadth(q.x);
        const inside = smoothstep(0.25, -0.05, abs(q.z).sub(half)).mul(smoothstep(-3.3, -2.9, q.x)).mul(smoothstep(3.25, 2.9, q.x));
        hullShadow.assign(float(1).sub(inside.mul(smoothstep(0.02, 0.15, Lw.y))));
        // Sky occlusion at the waterline: the hull blocks part of the sky hemisphere within ~1 m.
        const gap = max(abs(p.z).sub(hullHalfBreadth(p.x)), max(p.x.sub(3.0), p.x.negate().sub(3.1)).max(0));
        hullAO.assign(float(1).sub(exp(max(gap, 0).div(-0.45)).mul(0.35)));
      });
    }
    const x0 = vUndisplaced;
    const fw = fwidth(x0);
    const footprint = max(max(fw.x, fw.y), 1e-4);
    // Derivative accumulation
    const ex = float(0).toVar();
    const ez = float(0).toVar();
    const dxx = float(0).toVar();
    const dzz = float(0).toVar();
    const dxz = float(0).toVar();
    const whitecap = float(0).toVar();
    const jacMin = float(1).toVar();
    const unresolved = float(0).toVar();
    const slopeVars = [uniforms.slopeVar.x, uniforms.slopeVar.y, uniforms.slopeVar.z, uniforms.slopeVar.w];
    /** Slope contributions for the per-contribution normal debug views: swell+wind (c0–c2), capillary (c3). */
    const slopeCoarse = vec2(0).toVar();
    const slopeCap = vec2(0).toVar();
    for (let c = 0; c < sizes.length; c++) {
      const lmin = lambdaMin[c];
      const a = float(1).sub(smoothstep(lmin * 0.35, lmin * 1.5, footprint));
      const uv = uvOf(x0, c);
      const dv = texture(cascades.deriv[c], uv);
      // The capillary band's choppy cross-derivative is negligible: skip its displacement texture
      // (keeps the fragment stage within WebGPU's 16-sampler limit).
      const ds = c < 3 ? texture(cascades.disp[c], uv) : vec4(0);
      const vl = texture(cascades.vel[c], uv);
      ex.addAssign(dv.x.mul(a));
      ez.addAssign(dv.y.mul(a));
      if (c < 3) slopeCoarse.addAssign(dv.xy.mul(a));
      else slopeCap.addAssign(dv.xy.mul(a));
      dxx.addAssign(dv.z.mul(a));
      dzz.addAssign(dv.w.mul(a));
      if (c < 3) dxz.addAssign(ds.w.mul(a));
      if (c < 2) whitecap.addAssign(vl.w.mul(a));
      unresolved.addAssign(float(1).sub(a).mul(slopeVars[c]));
    }
    const wakeWin = float(0).toVar();
    const vesselFoam = float(0).toVar();
    const churn = float(0).toVar();
    const wakeEta = float(0).toVar();
    const wakeSlope = vec2(0).toVar();
    /** Local (wake + near-field detail) surface height at this pixel, m. */
    const localHeight = float(0).toVar();
    /** Gradient of vessel foam density (1/m); its perpendicular is the local wake-track direction. */
    const foamGrad = vec2(0).toVar();
    /**
     * Instantaneous breaking-crest whitewater on the resolved wake waves (the diverging "V" arms):
     * evaluated per pixel from the live wake height/slope, so it rides the crests, follows turns
     * and fades as the arms decay, instead of being deposited and filling the inside of the V.
     * Visual breaking proxy (height + steepness), not a breaking criterion.
     */
    const crestFoam = float(0).toVar();
    /** Foam second state (age, turbulence, air, breaking) and wake flow, for shading/debug. */
    const foamFields = vec4(0).toVar();
    const flowSample = vec4(0).toVar();
    const foamWin = float(0).toVar();
    /** Foam surface velocity (wake flow + jet) and the two advected pattern displacements. */
    const foamVel = vec2(0).toVar();
    const foamUv = vec4(0).toVar();
    const foamPhase = local ? local.detailTime.div(FOAM_UV_PERIOD) : float(0);
    if (local) {
      const waterXZ = positionWorld.xz;
      const rel = waterXZ.sub(local.domainCenter).div(local.domainSize.mul(0.5));
      const r = max(abs(rel.x), abs(rel.y));
      wakeWin.assign(float(1).sub(smoothstep(local.windowInner, float(0.98), r)));
      const wk = withNear(farWithCoarse(bilinearLoad(local.wakeTexture, waterXZ, local.domainSize, local.wakeGridN ?? 512), wakeWin, waterXZ, local.coarse, 'wake'), waterXZ, local.near, 'wake');
      wakeSlope.assign(wk.yz);
      // Track frame (nearest recorded-path segment), evaluated once and reused by every sample below.
      const tframe: TrackFrame | undefined = local.bowWave ? trackFrameFull(waterXZ, local.bowWave) : undefined;
      wakeEta.assign(wk.x);
      const eta = wk.x;
      const steep = length(wk.yz);
      // Ridge of each crest (high and locally flat) → thin lines along the arms rather than bands.
      // Breaking crests are white across the crest and its steep face, brightest on the ridge.
      const ridge = float(1).sub(smoothstep(0.06, 0.25, steep));
      crestFoam.assign(smoothstep(0.07, 0.18, eta).mul(ridge.mul(0.4).add(0.6)));
      if (local.bowWave) crestFoam.assign(crestFoam.max(bowWave(waterXZ, local.bowWave, 0, tframe).y.mul(0.8)));
      // Same breaking-event gate as the foam solver (instantaneous crest whitewater is intermittent too).
      crestFoam.mulAssign(smoothstep(0.42, 0.62, mx_noise_float(vec3(waterXZ.mul(0.3), local.detailTime.mul(0.45))).mul(0.5).add(0.5)).mul(0.85).add(0.15));
      const frel = waterXZ.sub(local.foamDomainCenter).div(local.foamDomainSize.mul(0.5));
      const fr = max(abs(frel.x), abs(frel.y));
      const fwin = float(1).sub(smoothstep(0.85, 0.98, fr));
      const fm = bilinearLoad(local.foamTexture, waterXZ, local.foamDomainSize, local.foamGridN ?? 1024);
      vesselFoam.assign(fm.x.mul(fwin));
      churn.assign(fm.y.mul(fwin));
      if (local.foamFieldTexture) foamFields.assign(bilinearLoad(local.foamFieldTexture, waterXZ, local.foamDomainSize, local.foamGridN ?? 1024).mul(fwin));
      // Far-field flow only (texel fetch): debug views. Foam streak direction uses the foam solver's
      // own transport velocity (foam texture .zw), so no near/coarse flow samplers are needed here.
      if (local.flowTexture) flowSample.assign(bilinearLoad(local.flowTexture, waterXZ, local.domainSize, local.wakeGridN ?? 512).mul(wakeWin));
      if (local.foamHistory) {
        // Beyond the fine foam domain the far history carries the old trail (foam, air, age).
        const hrel = waterXZ.sub(local.foamHistory.center).div(local.foamHistory.size / 2);
        const hwin = float(1).sub(smoothstep(0.85, 0.98, max(abs(hrel.x), abs(hrel.y)))).mul(float(1).sub(fwin));
        If(hwin.greaterThan(0.001), () => {
          const hs = bilinearLoad(local.foamHistory!.texture, waterXZ, local.foamHistory!.size, local.foamHistory!.n);
          vesselFoam.addAssign(hs.x.mul(hwin));
          foamFields.assign(foamFields.add(vec4(hs.z, 0, hs.y, 0).mul(hwin)));
        });
      }
      foamWin.assign(fwin);
      foamVel.assign(fm.zw);
      if (local.foamUvTexture) foamUv.assign(bilinearLoad(local.foamUvTexture, waterXZ, local.foamDomainSize, local.foamGridN ?? 1024));
      If(fm.x.add(fm.y).mul(fwin).greaterThan(0.003), () => {
        const ge = 0.6;
        const fx = bilinearLoad(local.foamTexture, waterXZ.add(vec2(ge, 0)), local.foamDomainSize, local.foamGridN ?? 1024);
        const fz = bilinearLoad(local.foamTexture, waterXZ.add(vec2(0, ge)), local.foamDomainSize, local.foamGridN ?? 1024);
        const d0 = fm.x.add(fm.y);
        foamGrad.assign(vec2(fx.x.add(fx.y).sub(d0), fz.x.add(fz.y).sub(d0)).div(ge));
      });
      // Resolve the slopes of the same turbulent height used by the vertex shader.
      const h = wakeDetailHeight(waterXZ, local, 0, tframe);
      localHeight.assign(wk.x.add(h));
      const e = 0.12;
      wakeSlope.addAssign(vec2(
        wakeDetailHeight(waterXZ.add(vec2(e, 0)), local, 0, tframe).sub(h).div(e),
        wakeDetailHeight(waterXZ.add(vec2(0, e)), local, 0, tframe).sub(h).div(e),
      ));
    }
    const a1 = float(1).add(lam.mul(dxx));
    const f1 = float(1).add(lam.mul(dzz));
    const d1 = lam.mul(dxz);
    const jac = a1.mul(f1).sub(d1.mul(d1));
    jacMin.assign(jac);
    const N = normalize(vec3(
      ez.mul(d1).sub(f1.mul(ex)).sub(jac.mul(wakeSlope.x)),
      jac,
      d1.mul(ex).sub(ez.mul(a1)).sub(jac.mul(wakeSlope.y)),
    )).toVar();

    const toCam = cameraPosition.sub(positionWorld);
    const dist = length(toCam);
    const V = toCam.div(dist).toVar();
    // Back-facing micro-normal fix at grazing angles.
    const nv0 = dot(N, V);
    N.assign(normalize(N.add(V.mul(max(nv0.negate().add(0.02), 0)))));
    const NdotV = clamp(dot(N, V), 1e-4, 1);

    const alpha2 = uniforms.residualMss.add(unresolved).add(churn.mul(0.006));
    const alpha = clamp(sqrt(alpha2), 0.02, 1);

    const F0 = float(0.0204);
    const fres = F0.add(float(1).sub(F0).mul(pow(float(1).sub(NdotV), 5)));

    const R = reflect(V.negate(), N).toVar();
    R.y.assign(max(R.y, 0.004));
    const skyRefl = pmremTexture(envTexture as CubeTexture, normalize(R), sqrt(alpha));
    const skyAmb = pmremTexture(envTexture as CubeTexture, vec3(0, 1, 0), float(1));
    const skyIrr = skyAmb.rgb.mul(Math.PI);

    // GGX sun
    const L = uniforms.sunDir;
    const H = normalize(L.add(V));
    const NdotL = saturate(dot(N, L));
    const NdotH = saturate(dot(N, H));
    const VdotH = saturate(dot(V, H));
    const a2 = alpha.mul(alpha);
    const dd = NdotH.mul(NdotH).mul(a2.sub(1)).add(1);
    const D = a2.div(dd.mul(dd).mul(Math.PI));
    const vis = float(0.5).div(
      NdotL.mul(sqrt(NdotV.mul(NdotV).mul(float(1).sub(a2)).add(a2))).add(NdotV.mul(sqrt(NdotL.mul(NdotL).mul(float(1).sub(a2)).add(a2)))).add(1e-5),
    );
    const Fs = F0.add(float(1).sub(F0).mul(pow(float(1).sub(VdotH), 5)));
    const sunVisible = smoothstep(-0.02, 0.03, L.y);
    const spec = uniforms.sunIrr.mul(D.mul(vis).mul(Fs).mul(NdotL).mul(sunVisible)).mul(hullShadow);

    // Water body
    const aAbs = uniforms.absorption;
    // Entrained bubbles raise backscatter strongly and nearly spectrally flat, which is why aerated
    // water reads as milky turquoise rather than opaque white. Driven by the advected subsurface-air
    // field (entrained by churn and breaking, lost to bubble rise in ~3.5 s), with churn as floor.
    const air = max(foamFields.z, churn.mul(0.6));
    const bubbleNoise = float(0.5).toVar();
    If(air.greaterThan(0.001), () => {
      bubbleNoise.assign(mx_noise_float(vec3(positionWorld.xz.mul(1.8), local ? local.detailTime.mul(0.45) : float(0))).mul(0.5).add(0.5));
    });
    const aeration = smoothstep(0.06, 0.7, air).mul(bubbleNoise.mul(0.7).add(0.3));
    const bb = uniforms.backscatter.add(vec3(0.02, 0.04, 0.034).mul(aeration));
    // Deep-water irradiance reflectance R∞ ≈ 0.33·b_b/(a+b_b) (Gordon), plus the sea floor seen
    // through the water column (Maritorena et al. 1994): R = R∞ + (A − R∞)·exp(−K·H·(1 + 1/μ_v)),
    // K ≈ a + b_b, μ_v the refracted view cosine. Beer–Lambert along the actual two-way optical path;
    // for depths ≳ 30 m (most presets) the floor term vanishes and the deep-water colour remains.
    const Rinf = bb.mul(0.33).div(aAbs.add(bb));
    const muV = sqrt(max(float(1).sub(float(1).sub(NdotV.mul(NdotV)).div(1.333 * 1.333)), 0.05));
    const Kd = aAbs.add(bb);
    const floorT = exp(Kd.mul(uniforms.waterDepth).mul(float(1).add(float(1).div(muV))).negate());
    const Rw = Rinf.add(uniforms.bottomAlbedo.sub(Rinf).mul(floorT));
    // Energy-consistent water-leaving radiance:
    //   in:  sky irradiance × (1 − 0.066) (hemispherical-mean Fresnel of diffuse sky light) +
    //        sun irradiance × cos θs × (1 − F(θs)) through the mean (flat) surface;
    //   below: upwelling radiance L_u = R · E_d / Q, Q ≈ 3.5 sr (measured 3–5; π would be isotropic);
    //   out: L_w = L_u · (1 − F(θv)) / n² (radiance divergence across the interface, n = 1.333).
    const cosS = max(L.y, 0);
    const Fsun = F0.add(float(1).sub(F0).mul(pow(float(1).sub(cosS), 5)));
    const Ed = skyIrr.mul(1 - 0.066).mul(hullAO).add(uniforms.sunIrr.mul(cosS).mul(float(1).sub(Fsun)).mul(hullShadow));
    const upwell = Rw.mul(Ed).div(3.5).div(1.333 * 1.333);
    // Crest transmission approximation (not volumetric scattering): thin elevated crests backlit by the sun.
    const Lflat = normalize(vec3(L.x, 0, L.z));
    const Vflat = normalize(vec3(V.x, 0.001, V.z));
    const back = pow(saturate(dot(Vflat, Lflat.negate())), 3);
    // Crest elevation: background sea relative to its own height scale, plus local boat waves
    // relative to a fixed 0.4 m scale, both per pixel. (Dividing the per-vertex total by the sea's
    // ~0 calm-water scale saturated the term and drew mesh triangles as light-blue bands.)
    const crest = saturate(vSeaHeight.div(uniforms.hsScale).mul(0.7).add(localHeight.div(0.4).mul(0.7)).add(0.15));
    const sssCol = bb.div(aAbs.add(bb)).mul(uniforms.sunIrr).mul(back.mul(crest).mul(uniforms.sssStrength).mul(0.35));
    const body = upwell.add(sssCol).mul(float(1).sub(fres));

    // Reflected radiance: roughness-aware sky (environment map, occluded next to the hull) with the
    // planar boat reflection composited by its coverage, distorted by the surface slope.
    const reflected = skyRefl.rgb.mul(hullAO).toVar();
    const reflDebug = vec4(0).toVar();
    if (options.reflection) {
      const rn = options.reflection;
      rn.uvNode = rn.uvNode.add(N.xz.mul(0.25).div(max(dist, 4)).mul(8));
      reflected.assign(mix(reflected, rn.rgb, saturate(rn.a)));
      reflDebug.assign(vec4(rn.rgb, rn.a));
    }
    // Screen-space refraction: objects drawn before the ocean (the submerged hull) seen through the
    // water column, attenuated by Beer–Lambert over the two-way path (light down to the object and
    // back up), approximated as twice the view-ray depth gap. Deep water (gap → ∞) leaves the
    // water-body radiance unchanged.
    const transmitted = vec3(0).toVar();
    const transT = vec3(0).toVar();
    if (options.refraction) {
      const ruv = screenUV.add(N.xz.mul(0.03));
      const gap = positionView.z.sub(sceneViewZ(ruv)).max(0);
      transT.assign(exp(aAbs.add(bb).mul(gap.mul(2)).negate()));
      transmitted.assign(viewportSharedTexture(ruv).rgb.mul(transT).mul(float(1).sub(fres)).div(1.333 * 1.333));
    }
    const water = reflected.mul(fres).add(spec).add(body.mul(vec3(1).sub(transT))).add(transmitted).toVar();

    // Ambient whitecaps: density from the cascade Jacobian; noise breaks coverage so whole CDLOD
    // triangles never light up as solid white facets.
    const warp = vec2(mx_noise_float(vec3(x0.mul(0.22), 3.1)), mx_noise_float(vec3(x0.mul(0.22), 8.7))).mul(2.2);
    const xw = x0.add(warp);
    const fbm = mx_noise_float(vec3(xw.mul(0.45), 0.0))
      .mul(0.15)
      .add(mx_noise_float(vec3(xw.mul(1.4), 1.7)).mul(0.3))
      .add(mx_noise_float(vec3(xw.mul(4.2), 5.3)).mul(0.35))
      .add(mx_noise_float(vec3(xw.mul(9.0), 2.1)).mul(0.2))
      .mul(0.5)
      .add(0.5);
    const streak = mx_noise_float(vec3(xw.x.mul(0.3), xw.y.mul(2.2), 9.0)).mul(0.5).add(0.5);
    const pattern = saturate(fbm.mul(0.85).add(streak.mul(0.15)));
    const capDensity = saturate(whitecap.mul(uniforms.foamStrength));
    const capCov = saturate(float(1).sub(exp(capDensity.mul(-2.6))).mul(smoothstep(0.46, 0.6, pattern).mul(0.95).add(0.025)));

    // Vessel foam (wake whitewater). Appearance model, not bubble physics:
    //  - density acts as foam "age": fresh churn is near-solid white; as density decays the coverage
    //    threshold rises, so foam erodes along its pattern into patches, streaks and finally lace;
    //  - patterns are stretched along the wake track (perpendicular to the density gradient), using
    //    four fixed world orientations blended by (t·a)², so nothing rotates or swims with the boat;
    //  - fine bubble webbing (ridged noise) fades out with the pixel footprint to avoid shimmer.
    const vesselCov = float(0).toVar();
    /** Foam thickness shading: thick, freshly churned foam is brighter than thin, wet patches. */
    const foamShade = float(1).toVar();
    const vd = saturate(vesselFoam.mul(0.95).add(churn.mul(1.5)).add(crestFoam.mul(0.9)));
    If(vd.greaterThan(0.004), () => {
      // Streak direction from the local surface flow (wake ∇φ + propeller jet), not from the foam
      // density gradient: patterns only stretch where the water actually moves.
      const sp0 = length(foamVel);
      const tdir = foamVel.div(max(sp0, 1e-4));
      const aniso = smoothstep(0.15, 0.9, sp0);
      const fine = float(1).sub(smoothstep(0.02, 0.09, footprint));
      // Foam pattern at pattern-space point p (metres). Evaluated for both advected layers.
      const pattern = (p: Node<'vec2'>) => {
        const streakSum = float(0).toVar();
        const weightSum = float(1e-4).toVar();
        for (let o = 0; o < 4; o++) {
          const th = (o * Math.PI) / 4;
          const ax = vec2(Math.cos(th), Math.sin(th));
          const bx = vec2(-Math.sin(th), Math.cos(th));
          const c = dot(tdir, ax);
          const w = pow(c.mul(c), 6).mul(aniso).add(float(1).sub(aniso).mul(0.25));
          const spn = vec2(dot(p, ax).mul(0.22), dot(p, bx).mul(1.25));
          const nA = mx_noise_float(vec3(spn, 11.0 + o * 7.3));
          const nB = mx_noise_float(vec3(spn.mul(2.6), 31.0 + o * 5.1));
          streakSum.addAssign(nA.mul(0.65).add(nB.mul(0.35)).mul(w));
          weightSum.addAssign(w);
        }
        const streakF = streakSum.div(weightSum).mul(0.6);
        const patch = mx_noise_float(vec3(p.mul(0.8), 41.0)).mul(0.5)
          .add(mx_noise_float(vec3(p.mul(2.2), 43.0)).mul(0.3))
          .add(mx_noise_float(vec3(p.mul(5.5), 47.0)).mul(0.2))
          .mul(0.6);
        const lpp = p.add(vec2(mx_noise_float(vec3(p.mul(0.9), 51.0)), mx_noise_float(vec3(p.mul(0.9), 53.0))).mul(0.6));
        const frag = mx_noise_float(vec3(lpp.mul(4.0), 57.0)).mul(0.65).add(mx_noise_float(vec3(lpp.mul(9.5), 59.0)).mul(0.35));
        // Zero-mean field (contrast-preserving blend below adds the 0.5 offset).
        const f0 = patch.mul(0.36).add(streakF.mul(0.44)).add(frag.mul(fine).mul(0.22));
        const ta = tdir;
        const tb = vec2(tdir.y.negate(), tdir.x);
        const fp = vec2(dot(lpp, ta).mul(mix(float(1), float(0.45), aniso)), dot(lpp, tb));
        const ridge = max(pow(float(1).sub(abs(mx_noise_float(vec3(fp.mul(2.2), 61.0)))), 10), pow(float(1).sub(abs(mx_noise_float(vec3(fp.mul(5.0), 63.0)))), 12).mul(0.7));
        const broken = smoothstep(0.3, 0.65, mx_noise_float(vec3(lpp.mul(1.3), 67.0)).mul(0.5).add(0.5));
        const pinV = mx_noise_float(vec3(lpp.mul(5.5), 71.0)).mul(0.6).add(mx_noise_float(vec3(lpp.mul(11.0), 73.0)).mul(0.4));
        return { f0, ridge: ridge.mul(broken), pin: pinV };
      };
      // Two-phase flow-advected pattern coordinates (Neyret 2003): each layer's displacement d is
      // advected with the foam and reset every 4 s, half a period apart; the layer that was just
      // reset has weight 0, so resets never pop. The pattern therefore moves, swirls and stretches
      // with the water instead of the foam sliding through a fixed world-space texture.
      const wA = float(1).sub(abs(fract(foamPhase).mul(2).sub(1)));
      const wB = float(1).sub(wA);
      const pA = pattern(positionWorld.xz.sub(foamUv.xy));
      const pB = pattern(positionWorld.xz.sub(foamUv.zw));
      const norm = sqrt(wA.mul(wA).add(wB.mul(wB))).max(0.5);
      const field = saturate(pA.f0.mul(wA).add(pB.f0.mul(wB)).div(norm).add(0.5));
      const web0 = pA.ridge.mul(wA).add(pB.ridge.mul(wB));
      const pin = pA.pin.mul(wA).add(pB.pin.mul(wB)).div(norm);
      // Erosion threshold: vd = 1 covers almost everything, vd ≈ 0.2 leaves only scattered fragments.
      // Older foam fragments further (advected mass-weighted age from the foam solver).
      const ageF = smoothstep(2, 14, foamFields.x);
      const thr = float(1.0).sub(vd.mul(0.86)).add(ageF.mul(0.12));
      const soft = float(0.05).add(footprint.mul(0.25));
      const solid = smoothstep(thr.sub(soft), thr.add(soft), field);
      // Bubble filaments: thin ridges stretched along the flow, strongest where foam is thinning.
      const web = mix(float(0.06), web0, fine);
      const laceAmt = smoothstep(0.03, 0.3, vd).mul(smoothstep(thr.sub(0.35), thr, field)).mul(ageF.mul(0.4).add(0.45));
      const holes = smoothstep(0.15, 0.4, pin).mul(fine).mul(0.45);
      const cov = max(solid.mul(float(1).sub(holes)), web.mul(laceAmt));
      // Thin foam is partly translucent.
      vesselCov.assign(saturate(cov.mul(vd.mul(0.3).add(0.7))));
      // Mottling: bubble clusters of different size scatter differently, so dense foam is never flat.
      const mottle = mix(float(1), pin.mul(0.5).add(0.88).clamp(0.72, 1), fine);
      foamShade.assign(mix(float(0.74), float(1), smoothstep(thr, thr.add(0.3), field)).mul(mottle));
    });
    const coverage = float(1).sub(float(1).sub(capCov.mul(0.9)).mul(float(1).sub(vesselCov.mul(0.97))));
    const foamDensity = saturate(capDensity.add(vd));
    const foamAlbedo = vec3(0.8, 0.85, 0.88);
    // Foam is a diffuse, forward-scattering bubble layer: Lambert with a small wrap (light diffusing
    // through the bubbles, 0.15) instead of the former 25 % ambient floor of direct sun, the hull's
    // contact shadow, and sky light occluded near the hull. Shadowed foam is visibly greyer.
    const foamSun = NdotL.add(0.15).div(1.15).max(0).mul(sunVisible).mul(hullShadow);
    const foamCol = foamAlbedo.mul(uniforms.sunIrr.mul(foamSun).add(skyIrr.mul(hullAO))).div(Math.PI);
    // Thin foam lets the bubble-lit water show through with a slight turquoise cast.
    const vesselMix = vesselCov.div(max(coverage, 1e-4));
    const tint = mix(vec3(1), vec3(0.86, 0.97, 1.0), float(1).sub(foamShade).mul(2.5).min(1));
    const foamLit = mix(foamCol, foamCol.mul(foamShade).mul(tint), vesselMix);
    water.assign(mix(water, foamLit, coverage));

    // Aerial perspective toward the horizon sky radiance in the view direction.
    const fogDir = normalize(vec3(V.x.negate(), 0.03, V.z.negate()));
    const fogCol = pmremTexture(envTexture as CubeTexture, fogDir, float(0.35)).rgb;
    const fogAmt = float(1).sub(exp(dist.mul(uniforms.fogDensity).negate()));
    const outCol = mix(water, fogCol, fogAmt).toVar();

    // Debug views
    const mode = int(uniforms.debugMode);
    If(mode.equal(1), () => {
      outCol.assign(N.mul(0.5).add(0.5));
    });
    If(mode.equal(2), () => {
      outCol.assign(vec3(saturate(float(1).sub(jacMin)), saturate(jacMin.sub(0.5)), select(jacMin.lessThan(0), float(1), float(0))));
    });
    If(mode.equal(3), () => {
      outCol.assign(vec3(foamDensity, whitecap, vesselFoam));
    });
    If(mode.equal(4), () => {
      outCol.assign(vec3(saturate(vHeight.div(uniforms.hsScale).mul(0.5).add(0.5))));
    });
    If(mode.equal(5), () => {
      // Wake perturbation η (red +, blue −; ±0.25 m full scale), dimmed outside the blend window.
      const v = clamp(wakeEta.mul(4), -1, 1);
      const dim = wakeWin.mul(0.7).add(0.3);
      outCol.assign(vec3(max(v, 0), float(0.12), max(v.negate(), 0)).add(0.1).mul(dim));
    });
    If(mode.equal(6), () => {
      outCol.assign(vec3(wakeWin, float(1).sub(wakeWin), min(vSpacing, 1)));
    });
    // 7: background-sea height only (±Hs/2 → black..white).
    If(mode.equal(7), () => {
      outCol.assign(vec3(saturate(vSeaHeight.div(uniforms.hsScale).mul(0.5).add(0.5))));
    });
    // 8: wake surface velocity ∇φ (red/green = ±x/±z, 1 m/s full scale).
    If(mode.equal(8), () => {
      outCol.assign(vec3(flowSample.x.mul(0.5).add(0.5), flowSample.y.mul(0.5).add(0.5), 0.2).mul(saturate(length(flowSample.xy).mul(3)).mul(0.8).add(0.2)));
    });
    // 9: hull/impulse pressure head P/(ρg) (m, 0.5 m full scale).
    If(mode.equal(9), () => {
      outCol.assign(vec3(saturate(flowSample.z.mul(2)), saturate(flowSample.z.mul(0.5)), 0.1));
    });
    // 10: breaking intensity (foam-solver proxy) red, shader crest whitewater green.
    If(mode.equal(10), () => {
      outCol.assign(vec3(foamFields.w, crestFoam, 0.05));
    });
    // 11: foam age 0 s (yellow) → 10 s (blue); black where there is no vessel foam.
    If(mode.equal(11), () => {
      const t = saturate(foamFields.x.div(10));
      outCol.assign(mix(vec3(1, 0.9, 0.2), vec3(0.1, 0.3, 1), t).mul(smoothstep(0.01, 0.1, vesselFoam)));
    });
    // 12: turbulence intensity k.
    If(mode.equal(12), () => {
      outCol.assign(vec3(foamFields.y, foamFields.y.mul(0.4), 0.05));
    });
    // 13: subsurface air (bubble cloud) concentration.
    If(mode.equal(13), () => {
      outCol.assign(vec3(0.05, foamFields.z.mul(0.8), foamFields.z));
    });
    // 14: simulation grid boundaries — far wake window (red), near 0.125 m layer (green), foam
    // window (blue), plus far-wake 0.5 m cell lines where the pixel footprint resolves them.
    If(mode.equal(14), () => {
      const nearW = local && local.near ? nearWeight(positionWorld.xz, local.near) : float(0);
      const cell = positionWorld.xz.div(local ? local.domainSize.div(512) : float(0.5));
      const gl = fract(cell);
      const line = float(1).sub(smoothstep(0, fwidth(cell.x).mul(1.5), min(min(gl.x, gl.y), min(float(1).sub(gl.x), float(1).sub(gl.y)))));
      outCol.assign(vec3(wakeWin.mul(0.6), nearW.mul(0.8), foamWin.mul(0.5)).add(line.mul(0.25)));
    });
    // 15–17: slope contributions to the shading normal (red/green = ∂η/∂x, ∂η/∂z; ±0.5 full scale,
    // capillary ±0.25), each shown alone so their balance can be checked. 18: GGX roughness α.
    const slopeView = (sl: Node<'vec2'>, k: number) => vec3(sl.x.mul(k).add(0.5), sl.y.mul(k).add(0.5), saturate(length(sl).mul(k)));
    If(mode.equal(15), () => {
      outCol.assign(slopeView(slopeCoarse, 1));
    });
    If(mode.equal(16), () => {
      outCol.assign(slopeView(slopeCap, 2));
    });
    If(mode.equal(17), () => {
      outCol.assign(slopeView(wakeSlope, 1));
    });
    If(mode.equal(18), () => {
      outCol.assign(vec3(alpha.mul(4)));
    });
    // 19: planar boat reflection (rgb) where its coverage is > 0; magenta = no coverage.
    If(mode.equal(19), () => {
      outCol.assign(mix(vec3(0.6, 0, 0.6), reflDebug.rgb, saturate(reflDebug.a)));
    });
    return vec4(outCol, 1);
  })();

  const material = new MeshBasicNodeMaterial();
  material.positionNode = positionNode;
  material.colorNode = colorNode;
  material.fog = false;
  material.name = 'OceanMaterial';
  return { material, instanceA, instanceB, uniforms };
}
