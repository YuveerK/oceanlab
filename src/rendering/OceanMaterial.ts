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
  smoothstep, sqrt, texture, uniform, varyingProperty, vec2, vec3, vec4, fract, If, saturate, int,
} from 'three/tsl';
import { Color, InstancedBufferAttribute, MeshBasicNodeMaterial, Vector2, Vector3, type Node, type CubeTexture, type StorageTexture, type Texture } from 'three/webgpu';
import type { WaveCascades } from '../ocean/WaveCascades';
import { defaultBands } from '../ocean/Spectrum';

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
}

function makeUniforms() {
  return {
    sunDir: uniform(new Vector3(0, 1, 0)),
    sunIrr: uniform(new Color(1, 1, 1)),
    absorption: uniform(new Vector3(0.45, 0.068, 0.018)),
    backscatter: uniform(new Vector3(0.0009, 0.0016, 0.0032)),
    fogDensity: uniform(1 / 60000),
    slopeVar: uniform(new Vector3(0.01, 0.005, 0.002)),
    baseRoughness: uniform(0.02),
    sssStrength: uniform(1.0),
    foamStrength: uniform(1.0),
    debugMode: uniform(0),
    maxAmplitude: uniform(12),
    hsScale: uniform(1),
  };
}

export interface OceanMaterialHandles {
  material: MeshBasicNodeMaterial;
  instanceA: InstancedBufferAttribute;
  instanceB: InstancedBufferAttribute;
  uniforms: ReturnType<typeof makeUniforms>;
}

export const DEBUG_MODES = ['shaded', 'normals', 'jacobian', 'foam', 'height', 'wake', 'window'] as const;

export function createOceanMaterial(
  cascades: WaveCascades,
  envTexture: CubeTexture | Texture,
  gridCells: number,
  maxInstances: number,
  local: LocalFieldInputs | null,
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
      const w = float(1).sub(smoothstep(lmin * 0.12, lmin * 0.4, effSpacing));
      const s = texture(cascades.disp[c], uvOf(xz, c)).level(float(0));
      disp.addAssign(vec3(s.x.mul(lam), s.y, s.z.mul(lam)).mul(w));
    }
    if (local) {
      const rel = xz.sub(local.domainCenter).div(local.domainSize.mul(0.5));
      const r = max(abs(rel.x), abs(rel.y));
      const win = float(1).sub(smoothstep(local.windowInner, float(0.98), r));
      const wk = texture(local.wakeTexture, xz.div(local.domainSize)).level(float(0));
      // Geometric wake displacement (emphasised so ripples read against the FFT sea).
      disp.y.addAssign(wk.x.mul(win).mul(2.25));
    }
    vUndisplaced.assign(xz);
    vSpacing.assign(effSpacing);
    vHeight.assign(disp.y);
    return vec3(xz.x.add(disp.x), disp.y, xz.y.add(disp.z));
  })();

  // ------------------------------------------------------------------ fragment
  const colorNode = Fn(() => {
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
    const slopeVars = [uniforms.slopeVar.x, uniforms.slopeVar.y, uniforms.slopeVar.z];
    for (let c = 0; c < sizes.length; c++) {
      const lmin = lambdaMin[c];
      const a = float(1).sub(smoothstep(lmin * 0.35, lmin * 1.5, footprint));
      const uv = uvOf(x0, c);
      const dv = texture(cascades.deriv[c], uv);
      const ds = texture(cascades.disp[c], uv);
      const vl = texture(cascades.vel[c], uv);
      ex.addAssign(dv.x.mul(a));
      ez.addAssign(dv.y.mul(a));
      dxx.addAssign(dv.z.mul(a));
      dzz.addAssign(dv.w.mul(a));
      dxz.addAssign(ds.w.mul(a));
      if (c < 2) whitecap.addAssign(vl.w.mul(a));
      unresolved.addAssign(float(1).sub(a).mul(slopeVars[c]));
    }
    const wakeWin = float(0).toVar();
    const vesselFoam = float(0).toVar();
    const churn = float(0).toVar();
    const wakeEta = float(0).toVar();
    if (local) {
      const rel = x0.sub(local.domainCenter).div(local.domainSize.mul(0.5));
      const r = max(abs(rel.x), abs(rel.y));
      wakeWin.assign(float(1).sub(smoothstep(local.windowInner, float(0.98), r)));
      const wk = texture(local.wakeTexture, x0.div(local.domainSize));
      // Match the geometric emphasis so normals stay consistent with displaced vertices.
      ex.addAssign(wk.y.mul(wakeWin).mul(2.25));
      ez.addAssign(wk.z.mul(wakeWin).mul(2.25));
      wakeEta.assign(wk.x);
      const frel = x0.sub(local.foamDomainCenter).div(local.foamDomainSize.mul(0.5));
      const fr = max(abs(frel.x), abs(frel.y));
      const fwin = float(1).sub(smoothstep(0.85, 0.98, fr));
      const fm = texture(local.foamTexture, x0.div(local.foamDomainSize));
      vesselFoam.assign(fm.x.mul(fwin));
      churn.assign(fm.y.mul(fwin));
    }
    const a1 = float(1).add(lam.mul(dxx));
    const f1 = float(1).add(lam.mul(dzz));
    const d1 = lam.mul(dxz);
    const jac = a1.mul(f1).sub(d1.mul(d1));
    jacMin.assign(jac);
    const N = normalize(vec3(ez.mul(d1).sub(f1.mul(ex)), f1.mul(a1).sub(d1.mul(d1)), d1.mul(ex).sub(ez.mul(a1)))).toVar();

    const toCam = cameraPosition.sub(positionWorld);
    const dist = length(toCam);
    const V = toCam.div(dist).toVar();
    // Back-facing micro-normal fix at grazing angles.
    const nv0 = dot(N, V);
    N.assign(normalize(N.add(V.mul(max(nv0.negate().add(0.02), 0)))));
    const NdotV = clamp(dot(N, V), 1e-4, 1);

    const alpha2 = uniforms.baseRoughness.mul(uniforms.baseRoughness).add(unresolved).add(churn.mul(0.08));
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
    const spec = uniforms.sunIrr.mul(D.mul(vis).mul(Fs).mul(NdotL).mul(sunVisible));

    // Water body
    const aAbs = uniforms.absorption;
    // Entrained bubbles (propeller churn) raise backscatter strongly and nearly spectrally flat,
    // which is why aerated water reads as milky turquoise rather than opaque white.
    const bb = uniforms.backscatter.add(vec3(0.16, 0.17, 0.18).mul(churn.mul(churn).mul(0.7).add(churn.mul(0.3))));
    const Rw = bb.mul(0.33).div(aAbs.add(bb));
    const Ed = skyIrr.add(uniforms.sunIrr.mul(max(L.y, 0)));
    const upwell = Rw.mul(Ed).div(Math.PI).mul(0.54);
    // Crest transmission approximation (not volumetric scattering): thin elevated crests backlit by the sun.
    const Lflat = normalize(vec3(L.x, 0, L.z));
    const Vflat = normalize(vec3(V.x, 0.001, V.z));
    const back = pow(saturate(dot(Vflat, Lflat.negate())), 3);
    const crest = saturate(vHeight.div(uniforms.hsScale).mul(0.7).add(0.15));
    const sssCol = bb.div(aAbs.add(bb)).mul(uniforms.sunIrr).mul(back.mul(crest).mul(uniforms.sssStrength).mul(0.35));
    const body = upwell.add(sssCol).mul(float(1).sub(fres));

    const water = skyRefl.rgb.mul(fres).add(spec).add(body).toVar();

    // Foam: density is physical; noise always breaks coverage so whole CDLOD triangles never light up
    // as solid white facets (the “polygon foam” look). No Worley/cellular edges.
    const warp = vec2(mx_noise_float(vec3(x0.mul(0.22), 3.1)), mx_noise_float(vec3(x0.mul(0.22), 8.7))).mul(2.2);
    const xw = x0.add(warp);
    const fbm = mx_noise_float(vec3(xw.mul(0.45), 0.0))
      .mul(0.4)
      .add(mx_noise_float(vec3(xw.mul(1.4), 1.7)).mul(0.3))
      .add(mx_noise_float(vec3(xw.mul(4.2), 5.3)).mul(0.2))
      .add(mx_noise_float(vec3(xw.mul(9.0), 2.1)).mul(0.1))
      .mul(0.5)
      .add(0.5);
    const streak = mx_noise_float(vec3(xw.x.mul(0.3), xw.y.mul(2.2), 9.0)).mul(0.5).add(0.5);
    const pattern = saturate(fbm.mul(0.6).add(streak.mul(0.4)));
    const foamDensity = saturate(whitecap.mul(uniforms.foamStrength).add(vesselFoam).add(churn.mul(0.4)));
    // Always multiply by noise (even at density=1) so coverage cannot become a flat triangle fill.
    const coverage = saturate(foamDensity.mul(pattern.mul(0.75).add(0.2)));
    const foamAlbedo = vec3(0.78, 0.84, 0.87);
    const foamCol = foamAlbedo.mul(uniforms.sunIrr.mul(NdotL.mul(0.75).add(0.25)).mul(sunVisible).add(skyIrr)).div(Math.PI);
    water.assign(mix(water, foamCol, coverage.mul(0.72)));
    // Wake height cue in shaded mode: slight darkening of troughs / lift of crests so Kelvin arms
    // remain readable against the FFT sea without switching to debug η.
    If(wakeWin.greaterThan(0.01), () => {
      water.mulAssign(wakeEta.mul(wakeWin).mul(0.55).add(1.0));
    });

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
    return vec4(outCol, 1);
  })();

  const material = new MeshBasicNodeMaterial();
  material.positionNode = positionNode;
  material.colorNode = colorNode;
  material.fog = false;
  material.name = 'OceanMaterial';
  return { material, instanceA, instanceB, uniforms };
}
