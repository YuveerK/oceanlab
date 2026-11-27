/**
 * Inherent optical properties of the water body (per metre, linear RGB ≈ 650/550/450 nm).
 * Absorption a: pure water (Pope & Fry 1997) plus phytoplankton/CDOM additions; backscatter b_b
 * from typical particle loads. Values are representative, documented approximations, not
 * measurements of a specific site. Used for Beer–Lambert transmittance T = exp(−a·d) and the
 * body reflectance approximation R ≈ 0.33·b_b/(a + b_b) (Gordon et al. 1975 form).
 */
export interface WaterOptics {
  name: string;
  absorption: [number, number, number];
  backscatter: [number, number, number];
  /** Aerial perspective extinction (1/m). */
  fogDensity: number;
}

export const WATER_OPTICS: Record<string, WaterOptics> = {
  openOcean: { name: 'Deep blue ocean', absorption: [0.45, 0.068, 0.018], backscatter: [0.0009, 0.0016, 0.0032], fogDensity: 1 / 60000 },
  tropical: { name: 'Clear tropical', absorption: [0.42, 0.06, 0.028], backscatter: [0.0035, 0.0062, 0.0085], fogDensity: 1 / 70000 },
  coastal: { name: 'Turbid coastal', absorption: [0.52, 0.14, 0.32], backscatter: [0.011, 0.014, 0.012], fogDensity: 1 / 25000 },
  // CDOM-rich, low-particle coastal water (e.g. Baltic, humic estuaries): strong blue absorption,
  // little scattering → dark olive-brown body colour.
  darkCoastal: { name: 'Dark coastal', absorption: [0.6, 0.26, 0.95], backscatter: [0.0022, 0.0026, 0.0024], fogDensity: 1 / 30000 },
};
