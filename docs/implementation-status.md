# Implementation status

Last updated: 2026-11-26. MVP milestones **0–4** are implemented and runnable. Advanced milestones **5–7** are partial / planned. MVP completion is **not** full advanced completion.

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
| Photoreal boat + exposure per preset | Pending |

## Completed in this tree

- Spectral + baseline wake CPU oracles and GPU solvers; Kelvin analysis
- Hull load-normalised pressure forcing; wake↔boat coupling uniform
- Foam saturating sources; aerated backscatter; fBm+Worley lace modulation
- Spray: bow slam sheets, rooster tail, click splash; HG lighting
- Benchmarks: `straight`, `sturn`; HUD GPU times with `?gputime`
- Unit tests: 51 passed; e2e GPU / scenes / benchmark

## Partial / known issues

- Foam lace still somewhat cellular at some angles
- Boat shading flat white; top/sunset underexposed
- Wake hard to read in shaded follow-cam at distance (use debug η or top)
- Water query latency ~1–2 frames (HUD reports age)
- No automatic adaptive quality

## Next concrete actions

1. **M5:** Far-wake coarse continuation or labelled finite lifetime past the 256 m sponge; cross-wake / second impulse-boat scenario test.
2. Soften foam pattern further or add anisotropic streak bias along jet direction.
3. Per-sky exposure defaults; simple boat albedo/roughness map (authored, licensed).
4. M6 refraction / underwater fog after above-water exposure balance.

## Blocked

- None hard-blocked. Full DigiPro R2 / R8 source adaptation skipped deliberately (licence); independent approximations used instead.
