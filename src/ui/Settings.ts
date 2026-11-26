/**
 * User settings with a versioned localStorage schema. Unknown/old versions fall back to defaults;
 * every field is validated so a corrupted entry cannot break start-up.
 */
import { DEFAULT_SEA_STATE, sanitizeSeaState, type SeaState } from '../ocean/Spectrum';
import { SKY_PRESETS, type SkyParams } from '../rendering/Sky';

export const SETTINGS_VERSION = 1;
const KEY = 'oceanlab.settings';

export interface Settings {
  version: number;
  seaPreset: string;
  sea: SeaState;
  skyPreset: string;
  sky: SkyParams;
  optics: string;
  exposure: number;
  quality: 'low' | 'medium' | 'high';
  /** Artistic: whitecap foam strength multiplier. */
  foamStrength: number;
  /** Artistic: crest transmission approximation strength. */
  sssStrength: number;
  whitecapThreshold: number;
  whitecapDecayS: number;
  showGui: boolean;
}

export function defaultSettings(): Settings {
  return {
    version: SETTINGS_VERSION,
    seaPreset: 'moderate',
    sea: { ...DEFAULT_SEA_STATE },
    skyPreset: 'day',
    sky: { ...SKY_PRESETS.day },
    optics: 'openOcean',
    exposure: 0.55,
    quality: 'high',
    foamStrength: 1,
    sssStrength: 1,
    whitecapThreshold: 0.55,
    whitecapDecayS: 6,
    showGui: true,
  };
}

const num = (v: unknown, d: number, lo: number, hi: number) =>
  typeof v === 'number' && Number.isFinite(v) ? Math.min(Math.max(v, lo), hi) : d;

export function loadSettings(): Settings {
  const d = defaultSettings();
  try {
    if (new URLSearchParams(location.search).has('defaults')) return d;
    const raw = localStorage.getItem(KEY);
    if (!raw) return d;
    const p = JSON.parse(raw) as Partial<Settings>;
    if (p.version !== SETTINGS_VERSION) return d;
    const sky = { ...d.sky };
    for (const k of Object.keys(sky) as (keyof SkyParams)[]) sky[k] = num(p.sky?.[k], d.sky[k], -1e6, 1e6);
    return {
      version: SETTINGS_VERSION,
      seaPreset: typeof p.seaPreset === 'string' ? p.seaPreset : d.seaPreset,
      sea: sanitizeSeaState({ ...d.sea, ...(p.sea ?? {}) }),
      skyPreset: typeof p.skyPreset === 'string' ? p.skyPreset : d.skyPreset,
      sky,
      optics: typeof p.optics === 'string' ? p.optics : d.optics,
      exposure: num(p.exposure, d.exposure, 0.05, 4),
      quality: p.quality === 'low' || p.quality === 'medium' || p.quality === 'high' ? p.quality : d.quality,
      foamStrength: num(p.foamStrength, d.foamStrength, 0, 3),
      sssStrength: num(p.sssStrength, d.sssStrength, 0, 3),
      whitecapThreshold: num(p.whitecapThreshold, d.whitecapThreshold, 0, 1),
      whitecapDecayS: num(p.whitecapDecayS, d.whitecapDecayS, 0.5, 30),
      showGui: typeof p.showGui === 'boolean' ? p.showGui : d.showGui,
    };
  } catch {
    return d;
  }
}

export function saveSettings(s: Settings): void {
  try {
    localStorage.setItem(KEY, JSON.stringify(s));
  } catch {
    /* storage unavailable (private mode): settings are session-only */
  }
}
