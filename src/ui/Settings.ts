/**
 * User settings with a versioned localStorage schema. Unknown/old versions fall back to defaults;
 * every field is validated so a corrupted entry cannot break start-up.
 */
import { DEFAULT_SEA_STATE, sanitizeSeaState, type SeaState } from '../ocean/Spectrum';
import { SKY_PRESETS, type SkyParams } from '../rendering/Sky';

/** 4: exposure became EV compensation over metered exposure (calibrated daylight units). */
export const SETTINGS_VERSION = 5;
const KEY = 'oceanlab.settings';

/** Quality presets, lowest first (see App.QUALITY). */
export const QUALITY_LEVELS = ['low', 'medium', 'high', 'ultra'] as const;
export type QualityLevel = (typeof QUALITY_LEVELS)[number];

export interface Settings {
  version: number;
  seaPreset: string;
  sea: SeaState;
  skyPreset: string;
  sky: SkyParams;
  optics: string;
  /** Exposure compensation in EV (stops) over the preset's metered exposure. */
  exposure: number;
  toneMapping: 'agx' | 'aces' | 'neutral';
  /** Lighting controls (multipliers on the daylight model; 1 = physical). */
  sunIntensity: number;
  skyIntensity: number;
  /** Aerial-perspective haze multiplier (distance fog and horizon whitening). */
  haze: number;
  quality: QualityLevel;
  /** Adaptive quality: step the preset down/up from measured frame time. */
  autoQuality: boolean;
  /** Artistic: whitecap foam strength multiplier. */
  foamStrength: number;
  /** Artistic: crest transmission approximation strength. */
  sssStrength: number;
  whitecapThreshold: number;
  whitecapDecayS: number;
  showGui: boolean;
  wake: WakeSettings;
}

export interface WakeSettings {
  mode: 'spectral' | 'baseline';
  /** Physical: uniform wave damping γ (1/s) and eddy viscosity ν (m²/s) of the dispersive solver. */
  damping: number;
  viscosity: number;
  /** Baseline wave speed c (m/s) and damping μ (1/s). */
  baselineSpeed: number;
  baselineDamping: number;
  /** Whether the boat feels the wake field (its own radiated waves and other disturbances). */
  coupling: boolean;
  /** Click impulse pressure head (m). */
  clickHead: number;
}

export function defaultSettings(): Settings {
  return {
    version: SETTINGS_VERSION,
    seaPreset: 'moderate',
    sea: { ...DEFAULT_SEA_STATE },
    skyPreset: 'day',
    sky: { ...SKY_PRESETS.day },
    optics: 'openOcean',
    exposure: 0,
    toneMapping: 'neutral',
    sunIntensity: 1,
    skyIntensity: 1,
    haze: 1,
    quality: 'high',
    autoQuality: false,
    foamStrength: 0.7,
    sssStrength: 1,
    whitecapThreshold: 0.62,
    whitecapDecayS: 6,
    showGui: true,
    wake: { mode: 'spectral', damping: 0.015, viscosity: 0.001, baselineSpeed: 4, baselineDamping: 0.1, coupling: true, clickHead: 0.35 },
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
    for (const k of Object.keys(sky) as (keyof SkyParams)[]) sky[k] = num(p.sky?.[k], d.sky[k] ?? 0, -1e6, 1e6);
    return {
      version: SETTINGS_VERSION,
      seaPreset: typeof p.seaPreset === 'string' ? p.seaPreset : d.seaPreset,
      sea: sanitizeSeaState({ ...d.sea, ...(p.sea ?? {}) }),
      skyPreset: typeof p.skyPreset === 'string' ? p.skyPreset : d.skyPreset,
      sky,
      optics: typeof p.optics === 'string' ? p.optics : d.optics,
      exposure: num(p.exposure, d.exposure, -4, 4),
      toneMapping: p.toneMapping === 'aces' || p.toneMapping === 'neutral' || p.toneMapping === 'agx' ? p.toneMapping : d.toneMapping,
      sunIntensity: num(p.sunIntensity, d.sunIntensity, 0, 4),
      skyIntensity: num(p.skyIntensity, d.skyIntensity, 0, 4),
      haze: num(p.haze, d.haze, 0, 4),
      quality: (QUALITY_LEVELS as readonly string[]).includes(p.quality as string) ? (p.quality as QualityLevel) : d.quality,
      autoQuality: typeof p.autoQuality === 'boolean' ? p.autoQuality : d.autoQuality,
      foamStrength: num(p.foamStrength, d.foamStrength, 0, 3),
      sssStrength: num(p.sssStrength, d.sssStrength, 0, 3),
      whitecapThreshold: num(p.whitecapThreshold, d.whitecapThreshold, 0, 1),
      whitecapDecayS: num(p.whitecapDecayS, d.whitecapDecayS, 0.5, 30),
      showGui: typeof p.showGui === 'boolean' ? p.showGui : d.showGui,
      wake: {
        mode: p.wake?.mode === 'baseline' ? 'baseline' : 'spectral',
        damping: num(p.wake?.damping, d.wake.damping, 0, 1),
        viscosity: num(p.wake?.viscosity, d.wake.viscosity, 0, 0.05),
        baselineSpeed: num(p.wake?.baselineSpeed, d.wake.baselineSpeed, 0.5, 20),
        baselineDamping: num(p.wake?.baselineDamping, d.wake.baselineDamping, 0, 2),
        coupling: typeof p.wake?.coupling === 'boolean' ? p.wake.coupling : d.wake.coupling,
        clickHead: num(p.wake?.clickHead, d.wake.clickHead, 0, 2),
      },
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
