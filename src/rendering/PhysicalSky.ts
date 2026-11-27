/**
 * Physically calibrated sky dome (TSL). Adapted from three.js `SkyMesh` (MIT licence, © three.js
 * authors): the Preetham in-scattering term and the cloud layer are retained, but
 *   - Preetham provides only the sky's CHROMATICITY (its colour normalised to unit luminance);
 *   - the LUMINANCE distribution is the CIE Standard General Sky (Daylight.ts), whose absolute level
 *     integrates to the clear-sky diffuse irradiance. Preetham's own luminance has a horizon about
 *     15× brighter than the zenith (real clear skies: 2–4×), which washed out the sky and, through
 *     grazing Fresnel reflection, the whole ocean;
 *   - the sun disc has the radiance implied by the direct irradiance (no clamp), and clouds are lit by
 *     the same sun and sky.
 * Units: scene radiance (Daylight.UNIT_W).
 */
import {
  Fn, If, Loop, acos, add, clamp, cos, dot, exp, float, floor, fract, max, mix, modelViewProjection, mul, normalize,
  positionWorld, cameraPosition, pow, smoothstep, sub, time, uniform, vec2, vec3, vec4,
} from 'three/tsl';
import { BackSide, BoxGeometry, Mesh, MeshBasicNodeMaterial, Vector3, type Node } from 'three/webgpu';
import type { Daylight } from './Daylight';

export class PhysicalSky extends Mesh {
  readonly uSunDirection = uniform(new Vector3(0, 1, 0));
  readonly uTurbidity = uniform(2);
  readonly uRayleigh = uniform(1);
  readonly uMieCoefficient = uniform(0.005);
  readonly uMieDirectionalG = uniform(0.8);
  readonly uZenith = uniform(0.1);
  /** Zenith luminance of the overcast (CIE type 1) part of a partly cloudy sky. */
  readonly uZenithOvercast = uniform(0);
  readonly uCieA = uniform(-1);
  readonly uCieB = uniform(-0.32);
  readonly uCieC = uniform(10);
  readonly uCieD = uniform(-3);
  readonly uCieE = uniform(0.45);
  readonly uSunIrr = uniform(new Vector3(4, 4, 4));
  readonly uSunDisc = uniform(1);
  readonly uSunDiscRadiance = uniform(6e4);
  readonly cloudScale = uniform(0.0002);
  readonly cloudSpeed = uniform(0.00002);
  readonly cloudCoverage = uniform(0.4);
  readonly cloudDensity = uniform(0.4);
  readonly cloudElevation = uniform(0.5);
  /** Haze/aerial-perspective: horizon desaturation strength (visual control). */
  readonly uHaze = uniform(1);

  constructor(showSunDisc = true) {
    const material = new MeshBasicNodeMaterial();
    super(new BoxGeometry(1, 1, 1), material);
    this.uSunDisc.value = showSunDisc ? 1 : 0;
    const u = this;

    material.vertexNode = Fn(() => {
      const position = (modelViewProjection as unknown as Node<'vec4'>).toVar();
      position.z.assign(position.w);
      return position;
    })();

    material.colorNode = Fn(() => {
      const pi = float(Math.PI);
      const sunDir = normalize(u.uSunDirection);
      const direction = normalize(positionWorld.sub(cameraPosition));
      // --- Preetham terms (chromaticity only)
      const totalRayleigh = vec3(5.804542996261093e-6, 1.3562911419845635e-5, 3.0265902468824876e-5);
      const MieConst = vec3(1.8399918514433978e14, 2.7798023919660528e14, 4.0790479543861094e14);
      const betaR = totalRayleigh.mul(u.uRayleigh);
      const betaM = float(0.434).mul(float(0.2).mul(u.uTurbidity).mul(10e-18)).mul(MieConst).mul(u.uMieCoefficient);
      const dirUp = max(direction.y, 0.0);
      const zenithAngle = acos(dirUp);
      const inverse = float(1).div(cos(zenithAngle).add(float(0.15).mul(pow(float(93.885).sub(zenithAngle.mul(180).div(pi)), -1.253))));
      const Fex = exp(betaR.mul(float(8.4e3).mul(inverse)).add(betaM.mul(float(1.25e3).mul(inverse))).negate());
      const cosTheta = dot(direction, sunDir);
      const rPhase = float(0.05968310365946075).mul(float(1).add(pow(cosTheta.mul(0.5).add(0.5), 2.0)));
      const g = u.uMieDirectionalG;
      const g2 = g.mul(g);
      const mPhase = float(0.07957747154594767).mul(float(1).sub(g2)).div(pow(float(1).sub(g.mul(2).mul(cosTheta)).add(g2), 1.5));
      const scat = add(betaR.mul(rPhase), betaM.mul(mPhase)).div(add(betaR, betaM));
      const Lin = pow(scat.mul(sub(1.0, Fex)), vec3(1.5));
      const lum = (c: Node<'vec3'>) => dot(c, vec3(0.2126, 0.7152, 0.0722));
      // Preetham's single-scattering colour is over-saturated toward red/blue (zenith blue/red ≈ 10 in
      // linear sRGB) yet weak in blue/green (≈ 2.5), because multiple scattering is missing. Colorimetric
      // clear-sky zenith chromaticities (x, y ≈ 0.24–0.26) give blue/red ≈ 3; as photographed and as
      // perceived against a sunlit white surface the sky reads as a clearly saturated blue. Compress the
      // chromaticity (ratio^0.75 → blue/red ≈ 5.6) and renormalise to unit luminance: keeps the hue
      // structure (warmer toward the sun, whiter at the horizon). Tested ^0.25 (grey) and ^0.5 (grey-teal).
      const c0 = Lin.div(max(lum(Lin), 1e-6));
      const c1 = pow(max(c0, vec3(1e-4)), vec3(0.75));
      const chroma = c1.div(lum(c1)).toVar();
      // Aerial haze: the low sky whitens with path length (multiple scattering), slightly blue.
      // Preetham's low-sky colour turns beige (extinction of the single-scattered path); the real
      // horizon band is a pale blue-white. Target ≈ 9 000 K (blue/red ≈ 1.3 in linear sRGB).
      const hazeWhite = vec3(0.86, 1.0, 1.14).div(0.2126 * 0.86 + 0.7152 + 0.0722 * 1.14);
      const horizonWhite = float(1).sub(smoothstep(0.0, 0.18, dirUp)).mul(u.uHaze).mul(0.8).min(1);
      // Toward the sun the haze is lit by forward (Mie) scattering of the direct beam: sun-coloured
      // (warm low-sun glow at dawn/sunset, near-white at midday).
      const sunColN = u.uSunIrr.div(max(lum(u.uSunIrr), 1e-6));
      const forward = pow(max(cosTheta, 0.0), 6.0).mul(0.85);
      chroma.assign(mix(chroma, mix(hazeWhite, sunColN, forward), horizonWhite));
      // --- CIE Standard General Sky luminance, absolute (zenith luminance × relative distribution)
      const cosZ = max(dirUp, 0.01);
      const phi = (cz: Node<'float'>) => float(1).add(u.uCieA.mul(exp(u.uCieB.div(cz))));
      const fInd = (chi: Node<'float'>) =>
        float(1).add(u.uCieC.mul(exp(u.uCieD.mul(chi)).sub(exp(u.uCieD.mul(Math.PI / 2))))).add(u.uCieE.mul(cos(chi).mul(cos(chi))));
      const chi = acos(clamp(cosTheta, -1, 1));
      const Zs = acos(clamp(sunDir.y, -1, 1));
      const rel = phi(cosZ).mul(fInd(chi)).div(phi(float(1)).mul(fInd(Zs)));
      // Overcast part (cloud deck, CIE type 1 = Moon–Spencer gradation), near-neutral grey-white.
      const relOvercast = float(1).add(exp(float(-0.7).div(cosZ)).mul(4)).div(1 + 4 * Math.exp(-0.7));
      const deckWhite = vec3(0.96, 1.0, 1.05).div(0.2126 * 0.96 + 0.7152 + 0.0722 * 1.05);
      const sky = chroma.mul(u.uZenith.mul(rel)).add(deckWhite.mul(u.uZenithOvercast.mul(relOvercast))).toVar();
      // Below the horizon (seen only past the ocean edge): horizon value, darkening slightly.
      If(direction.y.lessThan(0), () => {
        sky.mulAssign(float(1).add(direction.y.mul(2)).max(0.4));
      });
      // --- sun disc (radiance from the direct irradiance, limb-darkened edge)
      const sunCos = 0.9999566769464484;
      const disc = smoothstep(sunCos, sunCos + 0.000015, cosTheta).mul(u.uSunDisc);
      const sunCol = u.uSunIrr.div(max(lum(u.uSunIrr), 1e-6));
      const texColor = sky.add(sunCol.mul(u.uSunDiscRadiance).mul(disc)).toVar();

      // --- clouds (SkyMesh layer, lit by the calibrated sun and sky)
      const gradient = Fn(([i]: [Node<'vec2'>]) => {
        const p = fract(i.xyx.mul(vec3(0.1031, 0.103, 0.0973))).toVar();
        p.addAssign(dot(p, p.yzx.add(33.33)));
        return fract(p.xx.add(p.yz).mul(p.zy)).mul(2.0).sub(1.0);
      });
      const noise = Fn(([p]: [Node<'vec2'>]) => {
        const i = floor(p);
        const f = fract(p);
        const w = f.mul(f).mul(f).mul(f.mul(f.mul(6.0).sub(15.0)).add(10.0));
        const a = dot(gradient(i), f);
        const b = dot(gradient(i.add(vec2(1, 0))), f.sub(vec2(1, 0)));
        const c = dot(gradient(i.add(vec2(0, 1))), f.sub(vec2(0, 1)));
        const d = dot(gradient(i.add(vec2(1, 1))), f.sub(vec2(1, 1)));
        return mix(mix(a, b, w.x), mix(c, d, w.x), w.y).mul(1.6);
      });
      const fbm = Fn(([position, drift]: [Node<'vec2'>, Node<'vec2'>]) => {
        const p = vec2(position).toVar();
        const result = float(0).toVar();
        const amplitude = float(1).toVar();
        Loop(4, () => {
          result.addAssign(amplitude.mul(noise(p)));
          amplitude.mulAssign(0.5);
          p.assign(p.mul(2.0).add(drift));
        });
        return result;
      });
      If(direction.y.greaterThan(0.0).and(u.cloudCoverage.greaterThan(0.0)), () => {
        const elevation = mix(1.0, 0.1, u.cloudElevation);
        const cloudUV = direction.xz.div(direction.y.mul(elevation)).toVar();
        cloudUV.mulAssign(u.cloudScale);
        cloudUV.addAssign(time.mul(u.cloudSpeed));
        const evolve = time.mul(u.cloudSpeed).mul(300.0);
        const cloudNoise = fbm(cloudUV.mul(1000.0), vec2(evolve)).mul(0.7).add(0.5).clamp(0.0, 1.0).toVar();
        const region = noise(cloudUV.mul(300.0)).mul(0.37).add(0.5);
        const cov = clamp(u.cloudCoverage.add(region.sub(0.5).mul(0.6)), 0.0, 1.0);
        const threshold = sub(1.0, cov).toVar();
        const cloudMask = smoothstep(threshold, threshold.add(0.3), cloudNoise).toVar();
        const horizonFade = smoothstep(0.0, add(0.03, mul(0.06, u.cloudElevation)), direction.y);
        cloudMask.mulAssign(horizonFade);
        // Cloud radiance: diffuse albedo ≈ 0.7 under the sun (self-shadowed) plus sky light.
        const depth = max(0.0, cloudNoise.sub(threshold)).toVar();
        const beer = exp(depth.mul(-4.0)).toVar();
        const powder = sub(1.0, beer.mul(beer));
        const shade = mix(0.35, 1.0, beer.mul(powder).mul(2.6).clamp(0.0, 1.0));
        const silver = float(0.51).div(pow(sub(1.49, cosTheta.mul(1.4)), 1.5)).clamp(0.0, 3.0);
        const edge = cloudMask.mul(sub(1.0, cloudMask)).mul(4.0);
        const sunLit = u.uSunIrr.mul(0.7 / Math.PI).mul(max(sunDir.y, 0).mul(0.5).add(0.5));
        // Ambient: the cloud base scatters the surrounding sky light (≈ local clear-sky radiance, neutral);
        // under overcast the CIE overcast distribution already is the cloud-deck luminance.
        const cloudColor = vec3(lum(sky)).mul(1.15).add(sunLit.mul(shade)).toVar();
        cloudColor.addAssign(sunLit.mul(silver).mul(edge).mul(0.6));
        const alpha = sub(1.0, exp(depth.mul(u.cloudDensity).mul(-12.0))).mul(horizonFade).toVar();
        texColor.subAssign(sunCol.mul(u.uSunDiscRadiance).mul(disc).mul(alpha));
        const cloudAerial = mix(texColor, cloudColor, Fex.y);
        texColor.assign(mix(texColor, cloudAerial, alpha));
      });
      return vec4(texColor, 1.0);
    })();

    material.side = BackSide;
    material.depthWrite = false;
    material.fog = false;
    this.frustumCulled = false;
  }

  applyDaylight(d: Daylight, p: { turbidity: number; rayleigh: number; mieCoefficient: number; mieDirectionalG: number; cloudCoverage: number; cloudDensity: number }): void {
    this.uSunDirection.value.copy(d.sunDirection);
    this.uTurbidity.value = p.turbidity;
    this.uRayleigh.value = p.rayleigh;
    this.uMieCoefficient.value = p.mieCoefficient;
    this.uMieDirectionalG.value = p.mieDirectionalG;
    this.uZenith.value = d.zenithLuminance;
    this.uZenithOvercast.value = d.zenithOvercast;
    [this.uCieA.value, this.uCieB.value, this.uCieC.value, this.uCieD.value, this.uCieE.value] = d.cie;
    this.uSunIrr.value.set(d.sunIrradiance.r, d.sunIrradiance.g, d.sunIrradiance.b);
    this.uSunDiscRadiance.value = d.sunDiscRadiance;
    this.cloudCoverage.value = p.cloudCoverage;
    this.cloudDensity.value = p.cloudDensity;
  }
}
