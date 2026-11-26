# Validation

Hardware evidence below is from a Windows desktop with an **NVIDIA Turing** adapter (RTX 2080 SUPER class), Google Chrome, canvas **1600×900**, `devicePixelRatio = 1`, display refresh **144 Hz** (vsync-capped). Seed for default sea state: **1337**. Simulation fixed step: **1/60 s**.

Commands:

```bash
npm test                 # unit (Vitest)
npx playwright test      # e2e (Chrome channel; needs WebGPU)
npx playwright test tests/e2e/gpu.spec.ts
npx playwright test tests/e2e/scenes.spec.ts
```

GPU numerical tests that lack an adapter **skip** with a reason; they do not auto-pass.

---

## Numerical gates (spec §13)

| Test | Result | Evidence |
| --- | --- | --- |
| FFT oracle (GPU vs CPU DFT/FFT) | **Pass** — rel. RMS ≤ 1.7e−7 for N≤512 | `tests/e2e/gpu.spec.ts` |
| Cascades GPU vs CPU | **Pass** — worst rel. RMS ~3.7e−7 @ t=3000.3 s | same |
| Real / Hermitian surface | **Pass** | `tests/unit/spectrum.test.ts`, sampler tests |
| Spectral variance / Hs | **Pass** — expected cascade variance within 6% of analytic m0 | `spectrum.test.ts` |
| Dispersion (single mode) | **Pass** — ω² = g k tanh(kh) on CPU spectral wake | `tests/unit/wake.test.ts` |
| Flat / calm sea | **Pass** — Hs→0 with wind=0; no NaNs in smoke | presets + smoke |
| Impulse / CFL / superposition / damping | **Pass** (baseline §7.1) | `wake.test.ts` |
| Wake GPU vs CPU | **Pass** — rel. RMS (η,φ) **2.62e−5** (64², 120 steps) | gpu.spec |
| Baseline GPU vs CPU | **Pass** — rel. RMS **7.70e−7** | gpu.spec |
| Baseline Mach cone | **Pass** — 29.53° vs asin(c/U)=30° | gpu.spec |
| Buoyancy ~1.46 m³ | **Pass** (within 10% after settle) | `hull.test.ts`, `boat.test.ts` |
| Controls / planing | **Pass** unit tests | `boat.test.ts` |
| Wake persistence (stop / S-turn) | **Pass** visually | scenes below |
| Wake geometry vs [R7] | **Pass trend**, angles ~10–15% low | table below |
| Propeller wash ≠ geometric wake | **Pass** (separate foam field) | FoamSolver |
| Foam bounds / fade | **Partial** — clamped [0,1], saturating sources; no dedicated unit oracle yet | FoamSolver |
| Build / typecheck | **Pass** | `npm run build` |

### Kelvin / Mach ([R7])

Axisymmetric Gaussian pressure, L = 8 m, deep water. Angle from envelope maxima (not hardcoded).

| Fr | U (m/s) | Measured | R7 Eq. (3) | Extra |
| --- | --- | --- | --- | --- |
| 0.5 | 4.43 | **16.80°** | 19.43° | λ_c = 12.59 m vs λ_g = 12.57 m |
| 1.0 | 8.86 | **9.59°** | 11.24° | |
| 2.0 | 17.72 | **5.22°** | 5.69° | |

![Kelvin gallery](images/kelvin-gallery.png)

---

## Scene captures

Produced by `tests/e2e/scenes.spec.ts` into `docs/images/`.

| Scenario | Image | Notes |
| --- | --- | --- |
| Calm | ![calm](images/sea-calm.png) | Wind 0, Hs 0; flat reflections |
| Moderate | ![moderate](images/sea-moderate.png) | Default JONSWAP |
| Storm | ![storm](images/sea-storm.png) | U10 ≈ 20 m/s, Hs ≈ 6.7 m spectral |
| Straight wake (follow) | ![straight](images/wake-straight-follow.png) | ~33 kn, foam + spray |
| Straight wake (top η) | ![straight η](images/wake-straight-top-eta.png) | Debug mode 5, dispersive pattern |
| S-turn (follow) | ![sturn](images/wake-sturn-follow.png) | Persistent foam trail |
| S-turn (top η) | ![sturn η](images/wake-sturn-top-eta.png) | Curved wake history |
| Stopped wake | ![stopped](images/wake-stopped-top.png) | Foam/wake remain after throttle cut |

Pending / not captured as dedicated stills: two-boat cross-wake, 10-minute stress soak, coastal/underwater (M6), device-loss recovery.

---

## Known limitations (validation-relevant)

- Measured Kelvin angles sit systematically below R7 Eq. (3); documented, not force-fitted.
- Foam lace still reads somewhat cellular at grazing angles (procedural modulation).
- Top-down / sunset views can look underexposed (single global exposure).
- Boat mesh is untextured white (placeholder material).
- Far-wake beyond the 256 m patch is not continued (M5).
