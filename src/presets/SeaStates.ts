import { DEFAULT_SEA_STATE, type SeaState } from '../ocean/Spectrum';

/**
 * Sea-state presets. Wind/fetch drive the JONSWAP wind sea; swell is an independent component
 * normalised to its own Hs. Realised Hs is reported in the HUD from the discrete spectrum.
 */
export const SEA_STATES: Record<string, { label: string; sky: string; optics: string; state: SeaState }> = {
  calm: {
    label: 'Calm-water test (flat)',
    sky: 'day',
    optics: 'tropical',
    state: { ...DEFAULT_SEA_STATE, windSpeed10m: 0, swellHeightM: 0, choppiness: 0 },
  },
  gentle: {
    label: 'Gentle breeze',
    sky: 'day',
    optics: 'tropical',
    state: { ...DEFAULT_SEA_STATE, windSpeed10m: 4, fetchM: 20_000, swellHeightM: 0.3, swellPeriodS: 8 },
  },
  photo: {
    // Photographic-reference conditions: light breeze ripples (so the sun breaks into glints rather
    // than one mirror blob) over a low swell, deep-blue open-ocean optics, midday sun.
    label: 'Photo reference (light breeze)',
    sky: 'day',
    optics: 'openOcean',
    state: { ...DEFAULT_SEA_STATE, windSpeed10m: 5, fetchM: 30_000, swellHeightM: 0.25, swellPeriodS: 9 },
  },
  moderate: {
    label: 'Moderate (default)',
    sky: 'day',
    optics: 'openOcean',
    state: { ...DEFAULT_SEA_STATE },
  },
  rough: {
    label: 'Rough sea',
    sky: 'overcast',
    optics: 'openOcean',
    state: { ...DEFAULT_SEA_STATE, windSpeed10m: 13, fetchM: 150_000, choppiness: 1.0, swellHeightM: 1.4, swellPeriodS: 11 },
  },
  storm: {
    label: 'Storm',
    sky: 'storm',
    optics: 'openOcean',
    state: { ...DEFAULT_SEA_STATE, windSpeed10m: 19, fetchM: 300_000, choppiness: 1.05, swellHeightM: 2.5, swellPeriodS: 13 },
  },
};
