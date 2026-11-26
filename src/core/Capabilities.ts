/**
 * WebGPU capability probe. A WebGL fallback renderer would NOT give us compute shaders,
 * so OceanLab requires a real WebGPU adapter and reports precisely what is missing.
 */
export interface CapabilityReport {
  ok: boolean;
  secureContext: boolean;
  hasNavigatorGpu: boolean;
  adapterFound: boolean;
  adapterInfo: string;
  features: string[];
  limits: Record<string, number>;
  float32Filterable: boolean;
  timestampQuery: boolean;
  problems: string[];
}

const LIMIT_KEYS = [
  'maxStorageBufferBindingSize',
  'maxBufferSize',
  'maxComputeWorkgroupStorageSize',
  'maxComputeInvocationsPerWorkgroup',
  'maxComputeWorkgroupsPerDimension',
  'maxStorageBuffersPerShaderStage',
  'maxStorageTexturesPerShaderStage',
  'maxTextureDimension2D',
  'maxSampledTexturesPerShaderStage',
] as const;

/** Minimum limits OceanLab's High preset needs (bytes / counts). */
export const REQUIRED_LIMITS: Partial<Record<(typeof LIMIT_KEYS)[number], number>> = {
  maxStorageBufferBindingSize: 3 * 512 * 512 * 8 * 2,
  maxComputeWorkgroupsPerDimension: 8192,
  maxStorageBuffersPerShaderStage: 8,
  maxStorageTexturesPerShaderStage: 4,
};

export async function probeWebGPU(): Promise<CapabilityReport> {
  const report: CapabilityReport = {
    ok: false,
    secureContext: typeof window !== 'undefined' ? window.isSecureContext : false,
    hasNavigatorGpu: typeof navigator !== 'undefined' && 'gpu' in navigator && !!navigator.gpu,
    adapterFound: false,
    adapterInfo: 'n/a',
    features: [],
    limits: {},
    float32Filterable: false,
    timestampQuery: false,
    problems: [],
  };
  if (!report.secureContext) report.problems.push('Page is not a secure context (use https:// or http://localhost).');
  if (!report.hasNavigatorGpu) {
    report.problems.push('navigator.gpu is unavailable: this browser does not expose WebGPU.');
    return report;
  }
  let adapter: GPUAdapter | null = null;
  try {
    adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
  } catch (e) {
    report.problems.push(`requestAdapter() threw: ${(e as Error).message}`);
  }
  if (!adapter) {
    report.problems.push('No WebGPU adapter available (GPU blocklisted, disabled, or running in a VM/remote session).');
    return report;
  }
  report.adapterFound = true;
  const info = adapter.info;
  report.adapterInfo = info ? [info.vendor, info.architecture, info.device, info.description].filter(Boolean).join(' / ') : 'unknown';
  report.features = [...adapter.features].sort();
  for (const k of LIMIT_KEYS) report.limits[k] = Number(adapter.limits[k]);
  report.float32Filterable = adapter.features.has('float32-filterable');
  report.timestampQuery = adapter.features.has('timestamp-query');
  for (const [k, v] of Object.entries(REQUIRED_LIMITS)) {
    if ((report.limits[k] ?? 0) < (v as number)) report.problems.push(`Adapter limit ${k}=${report.limits[k]} < required ${v}.`);
  }
  report.ok = report.problems.length === 0;
  return report;
}

/** Replays the device request Three.js r187 performs, returning the error message if any. */
export async function diagnoseDeviceCreation(): Promise<string> {
  try {
    const adapter = await navigator.gpu.requestAdapter({ featureLevel: 'compatibility' } as GPURequestAdapterOptions);
    if (!adapter) return 'requestAdapter({featureLevel:"compatibility"}) returned null';
    const device = await adapter.requestDevice({ requiredFeatures: [...adapter.features] as GPUFeatureName[] });
    const lost = device.lost.then((i) => `device lost: ${i.reason} ${i.message}`);
    const ok = `device ok (core=${device.features.has('core-features-and-limits' as GPUFeatureName)})`;
    device.destroy();
    void lost;
    return ok;
  } catch (e) {
    return `requestDevice failed: ${(e as Error).message}`;
  }
}
