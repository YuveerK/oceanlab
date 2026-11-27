import { describe, expect, it } from 'vitest';
import { Vector3 } from 'three';
import { CIE_CLEAR, CIE_OVERCAST, UNIT_W, airMass, cieHorizontalIntegral, cieRelative, computeDaylight } from '../../src/rendering/Daylight';

const day = { sunElevationDeg: 38, sunAzimuthDeg: 205, turbidity: 2.2, rayleigh: 1, mieCoefficient: 0.004, cloudCoverage: 0, cloudDensity: 0 };

describe('daylight model', () => {
  it('air mass ≈ 1 at zenith and ≈ 38 at the horizon (Kasten & Young 1989)', () => {
    expect(airMass(Math.PI / 2)).toBeCloseTo(1, 2);
    expect(airMass(0)).toBeGreaterThan(36);
    expect(airMass(0)).toBeLessThan(40);
  });

  it('clear-sky irradiances at 38° fall in measured clear-day ranges', () => {
    const d = computeDaylight(day);
    // Clear-sky DNI at h ≈ 38° is ~750–950 W/m²; diffuse horizontal ~50–120 W/m².
    expect(d.dniW).toBeGreaterThan(750);
    expect(d.dniW).toBeLessThan(950);
    expect(d.dhiW).toBeGreaterThan(50);
    expect(d.dhiW).toBeLessThan(120);
    const ratio = d.dhiW / (d.dniW * Math.sin((38 * Math.PI) / 180));
    expect(ratio).toBeGreaterThan(0.08);
    expect(ratio).toBeLessThan(0.25);
  });

  it('sun is warmer (red > blue) and dimmer at low elevation', () => {
    const noon = computeDaylight(day);
    const low = computeDaylight({ ...day, sunElevationDeg: 4 });
    expect(low.sunIrradiance.r / low.sunIrradiance.b).toBeGreaterThan(noon.sunIrradiance.r / noon.sunIrradiance.b);
    expect(low.dniW).toBeLessThan(noon.dniW * 0.5);
  });

  it('CIE clear sky: horizon/zenith luminance ratio 1–5 away from the sun; brightest near the sun', () => {
    const sun = new Vector3(0, Math.sin(0.66), Math.cos(0.66)).normalize();
    const away = cieRelative(0.02, Math.acos(-sun.z * 1), sun.y, CIE_CLEAR);
    expect(away).toBeGreaterThan(1);
    expect(away).toBeLessThan(5);
    expect(cieRelative(sun.y, 0.05, sun.y, CIE_CLEAR)).toBeGreaterThan(5);
  });

  it('overcast type 1 follows Moon–Spencer (1 + 2 cos Z)/3', () => {
    const sun = new Vector3(0, 0.6, 0.8);
    for (const cz of [1, 0.5, 0.05]) expect(cieRelative(cz, 1.0, sun.y, CIE_OVERCAST)).toBeCloseTo((1 + 2 * cz) / 3, 1);
  });

  it('zenith luminances make the sky integrate to the diffuse irradiance (clear and partly cloudy)', () => {
    for (const cc of [0, 0.25, 0.6]) {
      const d = computeDaylight({ ...day, cloudCoverage: cc, cloudDensity: 0.5 });
      const e = d.zenithLuminance * cieHorizontalIntegral(d.sunDirection, d.cie) + d.zenithOvercast * cieHorizontalIntegral(d.sunDirection, CIE_OVERCAST);
      expect(e).toBeCloseTo(d.skyHorizontal, 3);
      expect(d.skyHorizontal).toBeCloseTo(d.dhiW / UNIT_W, 9);
    }
  });

  it('a partly cloudy sky keeps the clear-sky horizon brightening (away from the sun)', () => {
    const d = computeDaylight({ ...day, cloudCoverage: 0.25, cloudDensity: 0.35 });
    const chiAway = Math.PI - 0.66;
    const L = (cz: number, chi: number) => d.zenithLuminance * cieRelative(cz, chi, d.sunDirection.y, d.cie) + d.zenithOvercast * cieRelative(cz, chi, d.sunDirection.y, CIE_OVERCAST);
    expect(L(0.02, chiAway)).toBeGreaterThan(L(0.42, chiAway - 0.4));
  });

  it('overcast dims the direct sun and the global irradiance', () => {
    const clear = computeDaylight(day);
    const oc = computeDaylight({ ...day, cloudCoverage: 0.92, cloudDensity: 0.9 });
    const g = (x: typeof clear) => x.dniW * Math.sin((38 * Math.PI) / 180) + x.dhiW;
    expect(oc.dniW).toBeLessThan(clear.dniW * 0.25);
    expect(g(oc) / g(clear)).toBeGreaterThan(0.2);
    expect(g(oc) / g(clear)).toBeLessThan(0.45);
  });
});
