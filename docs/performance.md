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
| Straight | 20 s | 2879 | 144.0 | 6.90 / 7.10 / 7.30 | 1.26 | **0.88** | **1.82** | 35.3 kn |
| S-turn | 25 s | 3596 | 143.8 | 6.90 / 7.20 / 7.70 | 1.52 | **0.88** | **1.75** | 23.3 kn |

GPU work ≈ **2.6–2.7 ms/frame** (render + compute) at this resolution — well under a 16.67 ms (60 Hz) budget. Display-limited FPS is 144.

![Benchmark S-turn](images/bench-sturn.png)

## Cost drivers (approximate)

| Subsystem | Resolution / size | Notes |
| --- | --- | --- |
| Ocean cascades | 3 × 256² IFFT, 6 fields | Stockham compute |
| Spectral wake | 512² FFT pair + spectral | Dominant compute share with foam |
| Foam | 1024² advection | Semi-Lagrangian + sources |
| Spray | 32 768 particles | SpriteNodeMaterial, no depth write |
| CDLOD ocean | ~0.3–0.9 M tris depending on camera | Morph + material |
| Water query | Sparse hull samples | Async readback age ~15–30 ms in HUD |

## Spec goal

Median ≤ 16.67 ms and p95 ≤ 20 ms at fixed quality: **met** on this GPU (frame times are display-capped far below the gate; GPU work ≪ 16 ms). Soft-renderer / SwiftShader runs are **not** hardware evidence — Playwright is configured for the Chrome channel with `--enable-unsafe-webgpu`.

## Not yet measured

- Long 60 s unlocked (vsync-off) capture
- Integrated GPU / laptop class adapters
- Automatic quality scaling under load (M7)
