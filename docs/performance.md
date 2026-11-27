# Performance

## Measurement method

- Playwright e2e: `npm run benchmark` → `tests/e2e/benchmark.spec.ts`
- URL: `/?defaults&gputime&bench=straight|sturn`
- Canvas **1600×900**, DPR 1, quality **high**, Chrome, adapter **nvidia / turing**
- Wall-clock frame times are **vsync-capped** by a **144 Hz** display (~6.94 ms). They are **not** proof of unlocked 60 FPS headroom; use GPU timestamp sums for work cost.
- GPU times: `WebGPURenderer({ trackTimestamp: true })` + `resolveTimestampsAsync('render'|'compute')`, averaged across frames between resolves. Chrome quantises timestamps; treat as indicative.

Raw JSON: [`bench-straight.json`](bench-straight.json), [`bench-sturn.json`](bench-sturn.json).

## Results (this machine)

| Scenario | Duration (post-warmup) | Frames | FPS mean | Frame ms p50 / p95 / p99 | CPU ms mean | GPU render ms | GPU compute ms | Max speed |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Straight | 20 s | 2877 | 143.9 | 6.90 / 7.30 / 7.90 | 1.64 | **1.52** | **1.58** | 36.4 kn |
| S-turn | 25 s | 3578 | 143.1 | 6.90 / 7.40 / 9.20 | 1.73 | **1.50** | **1.42** | 24.8 kn |

(2026-11-27, after the photorealism overhaul: nested near-field wake, foam second state, extra
shading. Before: render 0.88 / compute 1.82 ms, S-turn max 23.3 kn.)

GPU work ≈ **2.9–3.1 ms/frame** (render + compute) at this resolution — well under a 16.67 ms (60 Hz) budget. Display-limited FPS is 144.

![Benchmark S-turn](images/bench-sturn.png)

## Cost drivers (approximate)

| Subsystem | Resolution / size | Notes |
| --- | --- | --- |
| Ocean cascades | 3 × 256² IFFT, 6 fields | Stockham compute |
| Spectral wake | 512² FFT pair + spectral (0.5 m, 256 m) | Dominant compute share with foam |
| Near-field wake | 256² FFT pair (0.125 m, 32 m) | ≈ 1–2 ms GPU; off on `low` |
| Foam | 1024² advection, 2 vec4 states | Semi-Lagrangian + sources; age/turbulence/air/breaking |
| Spray | 32 768 particles | SpriteNodeMaterial, no depth write |
| CDLOD ocean | ~0.3–0.9 M tris depending on camera | Morph + material |
| Water query | Sparse hull samples at predicted positions | Async readback; HUD shows age |

## Spec goal

Median ≤ 16.67 ms and p95 ≤ 20 ms at fixed quality: **met** on this GPU (frame times are display-capped far below the gate; GPU work ≪ 16 ms). Soft-renderer / SwiftShader runs are **not** hardware evidence — Playwright is configured for the Chrome channel with `--enable-unsafe-webgpu`.

## 1440p and 4K (improvement plan §10)

`npx playwright test tests/e2e/resolution.spec.ts` → [`bench-resolution.json`](bench-resolution.json).
Photo-reference sea, 35 kn, stern camera, 5 s per preset after warm-up, GPU timestamps.
**Test GPU: NVIDIA Turing (RTX 2080 SUPER class), not an RTX 3080.** In the Playwright browser the
device pixel ratio is 1, so `high` and `ultra` render at the same pixel count as `medium` there; on a
HiDPI display they render more pixels.

| Resolution | Preset | FPS mean | Frame ms mean / p95 | GPU render / compute ms |
| --- | --- | --- | --- | --- |
| 2560×1440 | low | 134 | 7.5 / 11.5 | 0.72 / 0.70 |
| 2560×1440 | medium | 89 | 11.3 / 16.9 | 1.31 / 1.12 |
| 2560×1440 | high | 92 | 10.8 / 15.0 | 0.81 / 0.82 |
| 2560×1440 | ultra | 90 | 11.1 / 16.0 | 1.00 / 0.78 |
| 3840×2160 | low | 82 | 12.2 / 16.6 | 1.10 / 0.75 |
| 3840×2160 | medium | 52 | 19.4 / 26.2 | 1.60 / 0.65 |
| 3840×2160 | high | 54 | 18.7 / 23.4 | 2.05 / 0.68 |
| 3840×2160 | ultra | 52 | 19.4 / 26.1 | 1.87 / 0.31 |

- **60 FPS at 2560×1440: met** on this GPU (≈ 90 FPS, p95 ≤ 17 ms) at every preset.
- **4K: ≈ 52–54 FPS** at full resolution (p95 23–26 ms), so 60 FPS is **not met**; `low`
  (0.75 pixel ratio) reaches 82 FPS. Adaptive quality steps down to `low` automatically if enabled.
- One 4K/medium sample in the first run stalled (117 ms mean, 408 ms p95, water query on CPU
  fallback during the stall); a rerun gave 52 FPS. Treat single outliers as transient.
- The GPU timestamps (≈ 2–4 ms) are far below the wall-clock frame time at 4K. The remainder is
  swap-chain/compositor and MSAA resolve cost that timestamp queries do not cover; `?noaa` (MSAA off)
  measured 1440p 26.3 → 18.3 ms (38 → 55 FPS) in an earlier, CPU-fallback-affected run, so MSAA is a real cost.

### Regression found and fixed while measuring

The first 1440p/4K measurements gave ≈ 10 FPS: at speed every GPU water result failed the
provider's 1.5 m distance check (the hull moves ≈ 1.3 m during one readback), so physics fell back
to the CPU spectral sampler, costing 80–100 ms per frame in a wind sea. Queries are now submitted at
predicted hull positions; readbacks stay on the GPU path (see architecture.md).

## Not yet measured

- RTX 3080-class GPU (target hardware for the plan)
- HiDPI display where `high`/`ultra` raise the pixel count
- Long 60 s unlocked (vsync-off) capture
- Integrated GPU / laptop class adapters
- Adaptive quality's behaviour under sustained load (implemented, thresholds not tuned on slow GPUs)

## Phase 3 (improvement-v2) — current figures, supersede the tables above

Same hardware/browser (RTX 2080 SUPER, Chrome 158, 144 Hz). Photo sea, 35 kn, stern camera.
`perf-subsystems.spec.ts` → [`bench-subsystems.json`](bench-subsystems.json) (2560×1440, `high`);
`resolution.spec.ts` → [`bench-resolution.json`](bench-resolution.json).

### Per subsystem (2560×1440, high; each row changes one thing)

| Variant | FPS | Frame ms p50 / p95 / p99 | CPU ms | Steps/frame | Query age ms |
| --- | --- | --- | --- | --- | --- |
| full | 61.0 | 16.2 / 20.6 / 23.0 | 2.5 | 0.98 | 91 |
| near-field off | 63.0 | 15.9 / 19.8 / 25.0 | 2.2 | 0.95 | 103 |
| far-wake off | 65.9 | 15.2 / 18.3 / 20.8 | 2.1 | 0.91 | 99 |
| foam semi-Lagrangian (vs MacCormack) | 62.1 | 16.1 / 20.5 / 23.8 | 2.2 | 0.97 | 92 |
| reflection content off | 61.3 | 16.3 / 20.7 / 23.5 | 2.2 | 0.98 | 111 |
| spray off | 64.8 | 15.3 / 20.1 / 23.1 | 2.3 | 0.93 | 91 |
| MSAA off | 78.1 | 12.6 / 18.5 / 21.0 | 2.0 | 0.77 | 83 |
| no scene rendering (loop + compute + compositor) | 133.3 | 7.6 / 9.8 / 10.8 | 1.4 | 0.45 | 12 |

Approximate costs from these A/B pairs at 1440p: MSAA ≈ 3.6 ms, far wake ≈ 1.0 ms (at half rate;
≈ 2.3 ms at full rate), spray ≈ 0.9 ms, near field ≈ 0.3–0.6 ms, MacCormack ≈ 0.1 ms, planar
reflection ≈ 0.1 ms. Water-query fallback 0 % in all rows. GPU memory estimate (own buffers and
textures) 288 MB.

### Resolution matrix

| Resolution | low | medium | high | ultra |
| --- | --- | --- | --- | --- |
| 2560×1440 FPS (p95 ms) | 97 (13.5) | 61 (22.0) | 61 (20.9) | 61 (20.7) |
| 3840×2160 FPS (p95 ms) | 58 (21.2) | 34 (55.2) | 34 (52.3) | 34 (55.1) |

- **1440p High: ≥ 60 FPS met, narrowly** (61 FPS, p95 21 ms). Medium/high/ultra are equal here
  because the Playwright browser has device pixel ratio 1; they differ only in pixel ratio.
- **4K:** 34 FPS at native resolution; the `low` preset (0.75 render scale, no near/far layers)
  reaches 58 FPS — "scalable 4K" means the reduced render scale on this GPU.
- **Fixed during measurement:** a once-per-second 60–70 ms frame hitch (environment cube + PMREM
  rebuild for drifting clouds), present since M1. Refresh is now every 60 s; p99 58 → 23 ms.
- **Far layers** run every second fixed step, coarse wake and foam history on alternating steps
  (stacking them on one step raised p95 from 22 to 26 ms).

### Why GPU timestamps do not explain the frame time

- `gpuRenderMs` reads ≈ 0.07 ms with a 16 ms frame. With nested render passes (shadow map, planar
  reflector, viewport copies) three r187's timestamp accumulation for 'render' only covers a small
  pass. **Render timestamps are not used for conclusions**; all costs above are wall-clock A/B.
- The water-query age (91 ms rendering vs 12 ms with rendering off) shows the GPU queue is several
  frames deep: the frame is GPU-bound, not CPU- or compositor-bound (CPU 2.5 ms; loop + compositor
  alone 7.6 ms at the 144 Hz vsync floor).
- MSAA is the largest single cost (≈ 3.6 ms at 1440p), but not the only one: removing every
  measured subsystem other than MSAA accounts for ≈ 2.5 ms more (1.0 + 0.9 + 0.45 + 0.1 + 0.1); the remainder is the ocean fragment
  shader at full coverage (4 cascades, three wake layers with manual bilinear fetches, foam pattern
  evaluated for two advected layers).

### Sustained run

`STRESS_MIN=10 npx playwright test tests/e2e/stress.spec.ts` → [`stress-10min.json`](stress-10min.json):
10 minutes of S-turns at 1600×900. See the JSON for the latest run; the pre-reflection-fix run showed
constant GPU object counts (58 geometries, 37 textures), JS heap 306–332 MB without trend, p99
16–18 ms throughout, no dropped steps after start-up.
