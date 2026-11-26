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
| W / S | Throttle / reverse |
| A / D | Steer |
| Space | Neutral |
| C | Cycle camera (follow / orbit / top / free) |
| R | Reset simulation |
| P | Pause |
| F | Toggle HUD / GUI |
| Click water | Impulse ripple |
| Drag / wheel | Orbit / zoom (orbit & free) |

GUI folders separate **physical** sea/wake parameters from **artistic** rendering sliders (choppiness, foam strength, exposure, debug views).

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
- Top-down and low-sun views often need higher exposure
- Local wake/foam live on a **256 m** patch with a sponge — no far-wake continuation yet (M5)
- No coastline, underwater camera, or scene planar reflections yet (M6)
- Empirical planing / foam / spray rates are tuned approximations, not CFD

## Research attribution

Implements ideas from Tessendorf [R1], directional spectra practice [R2]/[R3]/[R4], Arc Blanc–style panel hydrostatics [R3], and Rabaud & Moisy wake-angle analysis [R7]. Whitecap coverage is Jacobian-inspired [R8]. Interactive water is a **perturbation-only spectral potential-flow wake**, not a reproduction of Xue et al. hybrid patches [R4] or wave particles [R5]. Full citations and fidelity labels: [`docs/research.md`](docs/research.md).
