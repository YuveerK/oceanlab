# OceanLab

Research-driven **real-time ocean + boat** demo in the browser: Three.js **r187 WebGPU/TSL**, Rapier 0.21, Vite 8. Spectral FFT seas, a **dispersive local wake** (with a non-dispersive baseline for comparison), foam/prop wash, spray, and a playable outboard craft.

This is an engineering prototype. It does **not** claim photorealism, exact paper reproduction, or unlocked frame-rate guarantees. See [`docs/validation.md`](docs/validation.md) and [`docs/research.md`](docs/research.md) for measured results and attribution.

![Straight wake](docs/images/wake-straight-follow.png)

## Requirements

- Node.js 20+ recommended
- Browser with **WebGPU** (Chrome/Edge 113+, or current Firefox/Safari where WebGPU is enabled)
- Hardware GPU strongly recommended for the full demo

## Setup

```bash
npm ci
npm run dev          # http://localhost:5173
npm run build
npm run typecheck
npm test             # Vitest unit tests
npm run test:e2e     # Playwright (Chrome channel by default — see playwright.config.ts)
npm run benchmark    # straight + S-turn with GPU timestamps
```

Useful URL flags: `?defaults`, `?gputime`, `?bench=straight|sturn`.

GPU e2e tests that cannot obtain a WebGPU adapter **skip** with a reason (they do not silently pass).

## Controls

| Input | Action |
| --- | --- |
| W | Throttle up (lever moves toward full ahead while held; it stays where you leave it) |
| S | Throttle down. **While moving ahead, S brakes:** the lever swings to astern, the gearbox pauses in neutral (~0.35 s) while the propeller stops, then reverse thrust slows the boat and eases off as it slows. The boat stops in neutral; keep holding S ~0.7 s to start reversing. (W does the same when moving astern.) |
| A / D | Steer: the outboard swivels ±30°; its propeller wash leaves along the engine and bends onto the boat's track |
| Space | Neutral (lever to 0) |
| C | Cycle camera (follow / orbit / top / free) |
| R | Reset simulation |
| P | Pause |
| F | Toggle HUD / GUI |
| Click water | Impulse ripple |
| Drag / wheel | Orbit / zoom (orbit & free) |

GUI folders separate **physical** sea/wake parameters from **artistic** rendering sliders (choppiness, foam strength, debug views).

Lighting: sky presets **Clear midday** (`day`), Morning, Afternoon, Dawn, Sunset, Overcast and Storm come from a physical daylight model (ESRA sun and sky irradiance, CIE sky luminance). Exposure is fixed per preset by incident-light metering, with no auto-exposure. Rendering-folder controls:
- **Exposure comp. (EV)**;
- **Tone mapping** (Neutral by default; AgX and ACES available);
- **Sun intensity ×**;
- **Sky / environment ×**;
- **Atmospheric haze ×**.

`?tonemap=agx|aces|neutral` overrides the tone mapper.

## Presets

Sea: Calm, Gentle, Moderate (default), Rough, Storm — wind/fetch/swell via JONSWAP + optional swell component (`src/presets/SeaStates.ts`).

Wake mode: **spectral (dispersive)** default, or **baseline** wave equation (`§7.1`).

## Architecture (overview)

```mermaid
flowchart LR
  Spectrum --> Cascades
  Cascades --> OceanMaterial
  Hull --> WakeSolver
  WakeSolver --> OceanMaterial
  WakeSolver --> FoamSolver
  FoamSolver --> OceanMaterial
  Cascades --> WaterQuery
  WakeSolver --> WaterQuery
  WaterQuery --> BoatPhysics
  BoatPhysics --> Rapier
  SprayDriver --> SpraySystem
```

Details: [`docs/architecture.md`](docs/architecture.md).

## Tests & evidence

| Suite | What |
| --- | --- |
| `npm test` | FFT, spectrum, CDLOD, hull/boat, wake CPU |
| `tests/e2e/gpu.spec.ts` | GPU FFT/cascade/wake parity, Kelvin/Mach gallery |
| `tests/e2e/scenes.spec.ts` | Calm/moderate/storm + wake captures → `docs/images/` |
| `npm run benchmark` | Frame + GPU timing JSON under `docs/` / `test-results/` |

On an RTX 2080 SUPER @ 1600×900 / 144 Hz: ~**144 FPS** (vsync), GPU ≈ **0.9 ms render + 1.8 ms compute**. Kelvin angles track R7’s Froude narrowing but measure ~10–15% low — see validation doc.

## Documentation

| Doc | Content |
| --- | --- |
| [`docs/research.md`](docs/research.md) | R1–R8 mapping, reproduction vs approximation |
| [`docs/architecture.md`](docs/architecture.md) | Data ownership, passes, coordinates |
| [`docs/implementation-status.md`](docs/implementation-status.md) | Milestone checklist |
| [`docs/validation.md`](docs/validation.md) | Numerical + visual evidence |
| [`docs/performance.md`](docs/performance.md) | Benchmark numbers |
| [`docs/asset-licenses.md`](docs/asset-licenses.md) | Dependencies and original assets |

## Known limitations

- Foam modulation can still look cellular; boat material is flat white
- Sun glitter is filtered (sub-pixel facets become a smooth sheen), so sun-facing views show a broad bright patch rather than individual sparkles beyond ~50 m
- Local wake/foam live on a **256 m** patch with a sponge — no far-wake continuation yet (M5)
- No coastline, underwater camera, or scene planar reflections yet (M6)
- Empirical planing / foam / spray rates are tuned approximations, not CFD

## Research attribution

Implements ideas from Tessendorf [R1], directional spectra practice [R2]/[R3]/[R4], Arc Blanc–style panel hydrostatics [R3], and Rabaud & Moisy wake-angle analysis [R7]. Whitecap coverage is Jacobian-inspired [R8]. Interactive water is a **perturbation-only spectral potential-flow wake**, not a reproduction of Xue et al. hybrid patches [R4] or wave particles [R5]. Full citations and fidelity labels: [`docs/research.md`](docs/research.md).

## Verification and measurement (Phase 3)

| Command | Produces |
| --- | --- |
| `npx playwright test tests/e2e/validation.spec.ts` | deterministic scenario captures (13 scenarios × 3 cameras) → `docs/images/validation/`, `docs/validation-scenarios.json` |
| `npx playwright test tests/e2e/videos.spec.ts` | short clips (foam advection, quarter waves/sheets, hull contact, glint/reflection) → `docs/videos/` |
| `npx playwright test tests/e2e/perf-subsystems.spec.ts` | per-subsystem frame cost at 1440p → `docs/bench-subsystems.json` |
| `npx playwright test tests/e2e/resolution.spec.ts` | 1440p/4K × quality matrix → `docs/bench-resolution.json` |
| `STRESS_MIN=10 npx playwright test tests/e2e/stress.spec.ts` | 10-minute stability run → `docs/stress-10min.json` |
| `/depthrepro.html` (dev server) | standalone three r187 depth-copy reproduction |

Runtime commands for scripted/deterministic use: `lockstep:1`, `quality:low|medium|high|ultra`,
`autoquality:1`. Debug views (GUI → Rendering → Debug view) include per-contribution normals,
roughness, foam age/turbulence/bubbles, breaking, surface velocity, pressure, grid boundaries and
the planar boat reflection. Status by verification level: `docs/implementation-status.md`.
