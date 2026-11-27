# Implementation status

Last updated: 2026-11-27 (Phase 3). MVP milestones **0–4** are implemented and runnable. Advanced milestones **5–7** are partial / planned. MVP completion is **not** full advanced completion.

## Milestone gates

| Milestone | Status | Notes |
| --- | --- | --- |
| **M0** Foundation | **Done** | Vite+TS, WebGPU capabilities, FixedClock, sky/PMREM, camera, HUD, Playwright smoke |
| **M1** Spectral ocean | **Done** | JONSWAP + spreading, GPU IFFT, 3 cascades, CDLOD, Fresnel/GGX water material |
| **M2** Vessel | **Done** | Rapier boat, clipped hydrostatics, empirical planing, outboard, GPU water query |
| **M3** Interaction | **Done** | Spectral wake + baseline mode, hull head forcing, click ripples, scrolling window, coupling |
| **M4** Whitewater & MVP finish | **Done** | Foam/churn/jet field, spray pool, optics (bubbles + lace), presets, benchmarks, docs |
| **M5** Dispersive wakes (advanced) | **Partial** | Spectral dispersive solver + R7 validation **done**; far-wake coarse patch, multi-boat/cross-wake scenarios, wave-particle option **pending** |
| **M6** Advanced water | **Planned** | Refraction, planar reflections, underwater, bathymetry/coast, hull material polish |
| **M7** Optimise & package | **Partial** | GPU timestamps + benchmarks done; adaptive quality, device-loss polish, deployment packaging pending |

## Acceptance criteria (abbrev.)

| Criterion | Status |
| --- | --- |
| FFT / cascade parity | Pass |
| Hs / dispersion / flat sea | Pass |
| Buoyancy / controls | Pass |
| Wake persistence & geometry vs R7 trend | Pass (angles ~10–15% low — documented) |
| Prop wash separate from wave field | Pass |
| Foam / spray playable | Pass with visual limitations |
| Performance ≤16.67 ms median goal | Pass on RTX 2080 SUPER @ 1600×900 (vsync 144) |
| Docs (research, architecture, validation, performance) | Pass |
| Far wake / two boats / coast / underwater | Pending |
| Exposure per preset (metered + EV defaults), physical daylight | Done (lighting overhaul) |
| Photoreal boat material | Pending |

## Verification status (reconciled 2026-11-27, Phase 3A)

Environment for every measurement below: commit `172d085` + uncommitted working tree (Phase 2/3),
three r187 (WebGPU, TSL), Chrome 158.0.8127.37 (Playwright, `chrome` channel), Windows 11,
NVIDIA GeForce RTX 2080 SUPER (Turing, driver 621.14, 8 GB), 144 Hz display (vsync-capped),
quality `high` unless stated, render resolution as stated (device pixel ratio 1 in Playwright).

Categories (a feature can be implemented without the others):
**Impl** = code exists and runs · **Num** = automated numerical test against an analytic/independent
reference · **Vis** = inspected in captures (`validation.spec.ts`, `videos.spec.ts`) ·
**Perf** = cost measured (`perf-subsystems.spec.ts`) · **Phys** = compared with *external* measurement.
CPU-vs-GPU parity of the same model is **not** counted as physical validation.

| Feature | Impl | Num | Vis | Perf | Phys | Evidence / notes |
| --- | --- | --- | --- | --- | --- | --- |
| JONSWAP spectrum, 4 FFT cascades | ✓ | ✓ | ✓ | ✓ | partial | Hs/dispersion unit tests; GPU-vs-CPU FFT parity (parity ≠ physics); JONSWAP itself is an empirical fit to field data |
| Gravity–capillary band + Cox–Munk roughness | ✓ | ✓ | ✓ | – | ✓ (mss) | total mss = Cox & Munk 1954 at every preset (resolved + residual; research.md) |
| Water-leaving radiance (energy-consistent) | ✓ | – | ✓ | – | ✗ | Q = 3.5 sr, n² divergence; no radiometric comparison |
| Spectral dispersive wake (3 nested layers) | ✓ | ✓ | ✓ | ✓ | partial | λ = 2πU²/g within 0.2–1.2 % at 3 resolutions; wake angle vs Rabaud & Moisy 2013 (≈ 10–15 % low, documented) |
| Near-field bow wave / echelon crests | ✓ | – | ✓ | – | ✗ | empirical |
| Breaking detection (multi-criterion) | ✓ | – | ✓ | – | ✗ | Barthelemy 2018 kinematic criterion applied to linear velocities (under-estimates B) |
| Sheets → droplets → re-entry foam | ✓ | – | ✓ | ✓ | ✗ | spray A/B ≈ 1 ms at 1440p |
| Foam transport (limited MacCormack) | ✓ | ✓ | ✓ | ✓ | ✗ | 10 CPU-reference tests (bounds, translation, rotation, decay, diffusion, mass, origin shift); GPU kernel mirrors the reference but has no direct GPU-vs-CPU foam test yet |
| Coherent vortices, advected foam pattern | ✓ | – | ✓ | – | ✗ | empirical magnitudes |
| Far wake + foam history | ✓ | – | ✓ | ✓ | ✗ | ≈ 1 ms at half rate |
| Planar boat reflection, refraction, soft spray | ✓ | ✓ (repro) | ✓ | ✓ | – | two reversed-Z defects in three r187 found and worked around (depth copy, reflector projection; research.md) |
| Boat contact shadow / waterline AO / exclusion mask | ✓ | – | ✓ | – | ✗ | analytic, uses the hydrodynamic hull |
| Procedural boat model | ✓ | – | ✓ | – | – | original, no external asset |
| Hydrostatics / planing / controls | ✓ | ✓ | ✓ | ✓ | partial | Archimedes and settling tests; planing lift is empirical (Savitsky-order magnitude) |
| Adaptive quality | ✓ | ✓ | – | ✓ | – | `adaptive-quality.spec.ts`: high → medium → low under load, recovers; physics step unchanged |
| Deterministic captures | ✓ | ✓ | – | – | – | two runs: identical metrics, ≤ 5.7 % pixels > 32/255 (spray) |
| Long-run stability | ✓ | ✓ | – | ✓ | – | 10-min stress: constant GPU objects, flat heap, p99 ≤ 18 ms (stress-10min.json) |

**1440p contradiction resolved.** Earlier status said "60 FPS @ 1440p not met" while
performance.md said "met (≈ 90 FPS)". The 90 FPS figure was correct for that code; Phase 3 added
work that dropped it to 56.6 FPS, then the far layers at half rate and removal of a once-per-second
60–70 ms environment-map rebuild brought it to 61 FPS (p95 21 ms, p99 23 ms). Current figures are in
performance.md; they supersede both earlier statements.

**Adaptive quality** is functional (test above). It changes pixel ratio, near-field and far-wake
layers and spray rate; it never changes the fixed 1/60 s physics step.

## Completed in this tree

- Spectral + baseline wake CPU oracles and GPU solvers; Kelvin analysis
- Hull load-normalised pressure forcing; wake↔boat coupling uniform
- Foam saturating sources; aerated backscatter; fBm+Worley lace modulation
- Spray: bow slam sheets, rooster tail, click splash; HG lighting
- Benchmarks: `straight`, `sturn`; HUD GPU times with `?gputime`
- Unit tests: 51 passed; e2e GPU / scenes / benchmark

## Partial / known issues

- Boat shading flat white; top/sunset underexposed
- Wake hard to read in shaded follow-cam at distance (use debug η or top)
- Water query latency ~1–2 frames (HUD reports age)

## Next concrete actions

1. **M5:** Far-wake coarse continuation or labelled finite lifetime past the 256 m sponge; cross-wake / second impulse-boat scenario test.
2. Soften foam pattern further or add anisotropic streak bias along jet direction.
3. Simple boat albedo/roughness map (authored, licensed). (Per-sky exposure defaults: done.)
4. M6 refraction / underwater fog after above-water exposure balance.

## Blocked

- None hard-blocked. Full DigiPro R2 / R8 source adaptation skipped deliberately (licence); independent approximations used instead.
