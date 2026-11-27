/**
 * Sky and sun. One daylight model (Daylight.ts: ESRA/Kasten irradiances, CIE General Sky
 * luminance, Preetham chromaticity) drives:
 *   - the visible background (PhysicalSky with sun disc),
 *   - a reflection cube (PhysicalSky WITHOUT the sun disc, because the sun is added analytically by
 *     the water BRDF — rendering it in both would double-count it) → PMREM for water and boat,
 *   - the directional sun irradiance, in the same scene units as the sky radiance.
 */
import { CubeCamera, Scene, Vector3, Color, HalfFloatType, LinearMipmapLinearFilter, type WebGPURenderer } from 'three/webgpu';
import { CubeRenderTarget } from 'three/webgpu';
import { PhysicalSky } from './PhysicalSky';
import { UNIT_W, computeDaylight, type Daylight } from './Daylight';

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
  /**
   * Default exposure compensation for this preset (EV, added to the incident-light meter). A meter
   * equalises scenes; a photographer at sunset exposes for the bright sky instead (≈ −1 to −1.5 EV).
   */
  exposureEV?: number;
}

export const SKY_PRESETS: Record<string, SkyParams> = {
  // Clear midday.
  day: { sunElevationDeg: 38, sunAzimuthDeg: 205, turbidity: 2.2, rayleigh: 1.0, mieCoefficient: 0.004, mieDirectionalG: 0.82, cloudCoverage: 0.25, cloudDensity: 0.35, exposureEV: 0 },
  morning: { sunElevationDeg: 20, sunAzimuthDeg: 115, turbidity: 2.6, rayleigh: 1.1, mieCoefficient: 0.005, mieDirectionalG: 0.84, cloudCoverage: 0.2, cloudDensity: 0.3, exposureEV: 0 },
  afternoon: { sunElevationDeg: 27, sunAzimuthDeg: 250, turbidity: 2.8, rayleigh: 1.0, mieCoefficient: 0.005, mieDirectionalG: 0.84, cloudCoverage: 0.3, cloudDensity: 0.35, exposureEV: 0 },
  dawn: { sunElevationDeg: 4, sunAzimuthDeg: 95, turbidity: 3.5, rayleigh: 1.6, mieCoefficient: 0.006, mieDirectionalG: 0.86, cloudCoverage: 0.3, cloudDensity: 0.35, exposureEV: -1.0 },
  sunset: { sunElevationDeg: 2.5, sunAzimuthDeg: 250, turbidity: 4.5, rayleigh: 2.2, mieCoefficient: 0.008, mieDirectionalG: 0.9, cloudCoverage: 0.35, cloudDensity: 0.4, exposureEV: -1.5 },
  overcast: { sunElevationDeg: 35, sunAzimuthDeg: 200, turbidity: 9, rayleigh: 0.6, mieCoefficient: 0.02, mieDirectionalG: 0.7, cloudCoverage: 0.92, cloudDensity: 0.9, exposureEV: 0 },
  storm: { sunElevationDeg: 25, sunAzimuthDeg: 190, turbidity: 14, rayleigh: 0.4, mieCoefficient: 0.035, mieDirectionalG: 0.65, cloudCoverage: 1.0, cloudDensity: 1.0, exposureEV: 0 },
};

/** Shared daylight model output (sun + sky levels in scene units); see Daylight.ts. */
export { computeDaylight } from './Daylight';

export class Environment {
  readonly background: PhysicalSky;
  private readonly reflectionSky: PhysicalSky;
  private readonly cubeScene = new Scene();
  readonly cubeTarget: CubeRenderTarget;
  private readonly cubeCamera: CubeCamera;
  readonly sunDirection = new Vector3(0, 1, 0);
  /** Direct sun irradiance (scene units), after the user sun-intensity multiplier. */
  readonly sunIrradiance = new Color(1, 1, 1);
  params: SkyParams = { ...SKY_PRESETS.day };
  /** Latest daylight solution (diagnostics, metering). */
  daylight: Daylight;
  /** User multipliers (lighting controls): direct sun, and the visible/reflected sky. */
  sunIntensity = 1;
  skyIntensity = 1;
  private dirty = true;
  private sinceCubeUpdate = 0;
  /** Periodic environment refresh interval (s); 0 = only on parameter changes. */
  cubeRefreshS = 60;

  constructor() {
    this.background = new PhysicalSky(true);
    this.background.scale.setScalar(450000);
    // The sky does not depth-test against the scene; draw it before everything else.
    this.background.renderOrder = -1000;
    // Reflection cube: same sky WITHOUT the sun disc (the water BRDF adds the sun analytically).
    this.reflectionSky = new PhysicalSky(false);
    this.reflectionSky.scale.setScalar(450000);
    this.cubeScene.add(this.reflectionSky);
    this.cubeTarget = new CubeRenderTarget(256, { type: HalfFloatType, generateMipmaps: true, minFilter: LinearMipmapLinearFilter });
    this.cubeCamera = new CubeCamera(1, 1_000_000, this.cubeTarget);
    this.cubeScene.add(this.cubeCamera);
    this.daylight = computeDaylight(this.params);
    this.apply();
  }

  setParams(p: Partial<SkyParams>): void {
    this.params = { ...this.params, ...p };
    this.apply();
  }

  /** Horizon whitening strength on both the visible and reflected sky. */
  setHaze(v: number): void {
    this.background.uHaze.value = v;
    this.reflectionSky.uHaze.value = v;
    this.dirty = true;
  }

  /** Re-apply after changing sunIntensity / skyIntensity. */
  refresh(): void {
    this.apply();
  }

  private apply(): void {
    const p = this.params;
    const d = computeDaylight(p);
    this.daylight = d;
    // User multipliers act on the model output (documented as artistic controls).
    d.sunIrradiance.multiplyScalar(this.sunIntensity);
    d.sunDiscRadiance *= this.sunIntensity;
    d.zenithLuminance *= this.skyIntensity;
    d.zenithOvercast *= this.skyIntensity;
    d.skyHorizontal *= this.skyIntensity;
    this.sunDirection.copy(d.sunDirection);
    this.sunIrradiance.copy(d.sunIrradiance);
    for (const s of [this.background, this.reflectionSky]) s.applyDaylight(d, p);
    // Diffuse sky irradiance estimate for particles (the water and boat use the PMREM): the model's
    // horizontal sky irradiance with a clear-sky blue tint, neutral under overcast.
    const t = [0.79, 1.0, 1.46];
    const ty = 0.2126 * t[0] + 0.7152 * t[1] + 0.0722 * t[2];
    const k = d.skyHorizontal / ty;
    const o = d.overcast;
    this.skyIrradianceEstimate.setRGB(k * (t[0] + (ty - t[0]) * o), k * (t[1] + (ty - t[1]) * o), k * (t[2] + (ty - t[2]) * o));
    this.dirty = true;
  }

  /**
   * Incident-light metering (like a hand-held meter, the "sunny 16" rule): exposure that maps the
   * global horizontal irradiance of this preset to a fixed reference. Computed once per preset, not
   * adapted per frame, so exposure is predictable and never pumps.
   */
  meteredExposure(reference = 4.2): number {
    const d = this.daylight;
    const global = (d.dniW * Math.max(d.sunDirection.y, 0) + d.dhiW) / UNIT_W;
    const metered = Math.min(Math.max(reference / Math.max(global, 1e-3), 0.25), 12);
    return metered * Math.pow(2, this.params.exposureEV ?? 0);
  }

  readonly skyIrradianceEstimate = new Color(0.2, 0.25, 0.3);

  /**
   * Re-render the reflection cube (and rebuild its PMREM) when sky parameters changed, and every
   * `cubeRefreshS` for drifting clouds. The rebuild takes ~60–70 ms on the GPU at 1440p; refreshing
   * every 1 s caused a visible hitch every second (p99 58 ms). Cloud drift over a minute is not
   * visible in roughness-filtered water reflections; 0 disables periodic refresh (captures).
   */
  update(renderer: WebGPURenderer, dt: number): void {
    this.sinceCubeUpdate += dt;
    if (!this.dirty && (this.cubeRefreshS <= 0 || this.sinceCubeUpdate < this.cubeRefreshS)) return;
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
