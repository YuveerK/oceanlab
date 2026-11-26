/**
 * Sky and sun. One physical model (Preetham-style analytic sky, Three.js SkyMesh) drives:
 *   - the visible background (SkyMesh with sun disc),
 *   - a reflection cube (second SkyMesh WITHOUT the sun disc, because the sun is added
 *     analytically by the water BRDF — rendering it in both would double-count it),
 *   - the directional sun irradiance, computed on the CPU by mirroring SkyMesh's extinction
 *     so that direct light and sky radiance are in the same units.
 */
import { BackSide, CubeCamera, Scene, Vector3, Color, HalfFloatType, LinearMipmapLinearFilter, type WebGPURenderer } from 'three/webgpu';
import { CubeRenderTarget } from 'three/webgpu';
import { SkyMesh } from 'three/addons/objects/SkyMesh.js';

export interface SkyParams {
  /** Sun elevation in degrees above the horizon. */
  sunElevationDeg: number;
  /** Sun azimuth in degrees (0 = +X, 90 = +Z). */
  sunAzimuthDeg: number;
  turbidity: number;
  rayleigh: number;
  mieCoefficient: number;
  mieDirectionalG: number;
  cloudCoverage: number;
  cloudDensity: number;
}

export const SKY_PRESETS: Record<string, SkyParams> = {
  day: { sunElevationDeg: 38, sunAzimuthDeg: 205, turbidity: 2.2, rayleigh: 1.0, mieCoefficient: 0.004, mieDirectionalG: 0.82, cloudCoverage: 0.25, cloudDensity: 0.35 },
  dawn: { sunElevationDeg: 4, sunAzimuthDeg: 95, turbidity: 3.5, rayleigh: 1.6, mieCoefficient: 0.006, mieDirectionalG: 0.86, cloudCoverage: 0.3, cloudDensity: 0.35 },
  sunset: { sunElevationDeg: 2.5, sunAzimuthDeg: 250, turbidity: 4.5, rayleigh: 2.2, mieCoefficient: 0.008, mieDirectionalG: 0.9, cloudCoverage: 0.35, cloudDensity: 0.4 },
  overcast: { sunElevationDeg: 35, sunAzimuthDeg: 200, turbidity: 9, rayleigh: 0.6, mieCoefficient: 0.02, mieDirectionalG: 0.7, cloudCoverage: 0.92, cloudDensity: 0.9 },
  storm: { sunElevationDeg: 25, sunAzimuthDeg: 190, turbidity: 14, rayleigh: 0.4, mieCoefficient: 0.035, mieDirectionalG: 0.65, cloudCoverage: 1.0, cloudDensity: 1.0 },
};

const TOTAL_RAYLEIGH = [5.804542996261093e-6, 1.3562911419845635e-5, 3.0265902468824876e-5];
const MIE_CONST = [1.8399918514433978e14, 2.7798023919660528e14, 4.0790479543861094e14];
const SUN_COS = 0.9999566769464484;
const SUN_SOLID_ANGLE = 2 * Math.PI * (1 - SUN_COS);

/** Mirror of SkyMesh's sun disc radiance × solid angle → irradiance (linear RGB, sky units). */
export function sunIrradiance(dir: Vector3, p: SkyParams, out = new Color()): Color {
  const cutoffAngle = 1.6110731556870734;
  const steepness = 1.5;
  const zenithCos = Math.min(Math.max(dir.y, -1), 1);
  const sunE = 1000 * Math.max(0, 1 - Math.exp(-(cutoffAngle - Math.acos(zenithCos)) / steepness));
  // sunPosition is a unit vector (as in the Three.js examples), so sunfade ≈ 1.
  const sunfade = 1 - Math.min(Math.max(1 - Math.exp(dir.y / 450000), 0), 1);
  const rayleighCoef = p.rayleigh - (1 - sunfade);
  const c = 0.2 * p.turbidity * 10e-18;
  const zen = Math.acos(Math.max(0, dir.y));
  const inv = 1 / (Math.cos(zen) + 0.15 * Math.pow(93.885 - (zen * 180) / Math.PI, -1.253));
  const sR = 8.4e3 * inv;
  const sM = 1.25e3 * inv;
  const rgb = [0, 0, 0];
  for (let i = 0; i < 3; i++) {
    const bR = TOTAL_RAYLEIGH[i] * rayleighCoef;
    const bM = 0.434 * c * MIE_CONST[i] * p.mieCoefficient;
    const fex = Math.exp(-(bR * sR + bM * sM));
    rgb[i] = Math.min(sunE * fex, 80) * 760 * SUN_SOLID_ANGLE;
  }
  // Cloud cover dims direct sun (artistic, documented): linear in coverage·density.
  const cloud = 1 - 0.85 * Math.min(1, p.cloudCoverage * p.cloudDensity * 1.2);
  return out.setRGB(rgb[0] * cloud, rgb[1] * cloud, rgb[2] * cloud);
}

export class Environment {
  readonly background: SkyMesh;
  private readonly reflectionSky: SkyMesh;
  private readonly cubeScene = new Scene();
  readonly cubeTarget: CubeRenderTarget;
  private readonly cubeCamera: CubeCamera;
  readonly sunDirection = new Vector3(0, 1, 0);
  readonly sunIrradiance = new Color(1, 1, 1);
  params: SkyParams = { ...SKY_PRESETS.day };
  private dirty = true;
  private sinceCubeUpdate = 0;

  constructor() {
    this.background = new SkyMesh();
    this.background.scale.setScalar(450000);
    this.background.frustumCulled = false;
    // SkyMesh does not depth-test against the scene; draw it before everything else.
    this.background.renderOrder = -1000;
    this.reflectionSky = new SkyMesh();
    this.reflectionSky.scale.setScalar(450000);
    this.reflectionSky.showSunDisc.value = 0;
    (this.reflectionSky.material as { side: number }).side = BackSide;
    this.cubeScene.add(this.reflectionSky);
    this.cubeTarget = new CubeRenderTarget(256, { type: HalfFloatType, generateMipmaps: true, minFilter: LinearMipmapLinearFilter });
    this.cubeCamera = new CubeCamera(1, 1_000_000, this.cubeTarget);
    this.cubeScene.add(this.cubeCamera);
    this.apply();
  }

  setParams(p: Partial<SkyParams>): void {
    this.params = { ...this.params, ...p };
    this.apply();
  }

  private apply(): void {
    const p = this.params;
    const el = (p.sunElevationDeg * Math.PI) / 180;
    const az = (p.sunAzimuthDeg * Math.PI) / 180;
    this.sunDirection.set(Math.cos(el) * Math.cos(az), Math.sin(el), Math.cos(el) * Math.sin(az)).normalize();
    for (const s of [this.background, this.reflectionSky]) {
      s.turbidity.value = p.turbidity;
      s.rayleigh.value = p.rayleigh;
      s.mieCoefficient.value = p.mieCoefficient;
      s.mieDirectionalG.value = p.mieDirectionalG;
      s.cloudCoverage.value = p.cloudCoverage;
      s.cloudDensity.value = p.cloudDensity;
      s.sunPosition.value.copy(this.sunDirection);
    }
    sunIrradiance(this.sunDirection, p, this.sunIrradiance);
    // Rough CPU estimate of diffuse sky irradiance for particles (the water uses the PMREM instead):
    // a bluish fraction of the direct beam, larger under cloud cover.
    const f = (0.22 + 0.5 * p.cloudCoverage) * Math.max(this.sunDirection.y, 0.06);
    this.skyIrradianceEstimate.setRGB(0.62 * f, 0.8 * f, 1.15 * f).multiply(this.sunIrradiance);
    this.dirty = true;
  }

  readonly skyIrradianceEstimate = new Color(0.2, 0.25, 0.3);

  /** Re-render the reflection cube when parameters changed, and periodically for drifting clouds. */
  update(renderer: WebGPURenderer, dt: number): void {
    this.sinceCubeUpdate += dt;
    if (!this.dirty && this.sinceCubeUpdate < 1.0) return;
    this.cubeCamera.update(renderer, this.cubeScene);
    this.cubeTarget.texture.needsPMREMUpdate = true;
    this.dirty = false;
    this.sinceCubeUpdate = 0;
  }

  dispose(): void {
    this.cubeTarget.dispose();
    this.background.geometry.dispose();
    (this.background.material as { dispose(): void }).dispose();
    this.reflectionSky.geometry.dispose();
    (this.reflectionSky.material as { dispose(): void }).dispose();
  }
}
