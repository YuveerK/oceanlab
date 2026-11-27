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

## Boat/water interaction regression coverage

- `boat.test.ts`: flotation, righting, acceleration, coasting, turning, timestep-independent
  airborne gravity, and following a 0.35 m amplitude / 6 s travelling swell.
- `hull.test.ts`: water-relative drag invariance under a uniform current and matching forces
  between an automatically clipped panel and its explicitly clipped submerged geometry.
- `water-providers.test.ts`: separate height prediction and vertical particle velocity,
  floating-origin continuity, and full-hull fallback after stale, invalid, or relocated queries.
- `propulsion.test.ts`: submerged propeller disk area and gradual thrust recovery on re-entry.
- `gpu.spec.ts`: hull queries compared with an independent CPU FFT and bilinear reconstruction,
  including choppy slopes/height rate; rejects readbacks pending at reset. Comparing against
  unfiltered analytic Fourier samples would also measure texture filtering error, particularly
  in short-wave velocities, so the oracle reconstructs the same sampled surface.
- `boat-water.spec.ts`: real GPU-coupled acceleration, sustained turn, reset, and moderate sea
  recovery, with a near-wake crest/trough gate and shader error checks. Captures go to
  `test-results/screens/boat-water-*.png` and `wake-spray-follow.png` / `wake-spray-side.png`.
- `gpu.spec.ts` also checks that rotating the hull 90 degrees rotates its wake pressure
  sources by the same angle, preventing mirrored/misaligned shoulders during turns.
- Propeller-wash GPU queries check measurable surface relief, rotational consistency,
  zero displacement ahead of the propeller, and zero near-field forcing with throttle off.
  `spray.test.ts` checks opposite outward emission at four hull headings.

The model remains a real-time panel/linear-wave approximation. These checks establish
numerical consistency and bounded responses, not CFD accuracy or validation against a
specific boat's measured sea trials.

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

### Before / after (identical cameras, `scenes.spec.ts`)

Before = commit 172d085 (`docs/images/before/`), after = this overhaul (`docs/images/`).

| View | Before | After |
| --- | --- | --- |
| Straight, follow | ![](images/before/wake-straight-follow.png) | ![](images/wake-straight-follow.png) |
| Straight, top | ![](images/before/wake-straight-top.png) | ![](images/wake-straight-top.png) |
| S-turn, follow | ![](images/before/wake-sturn-follow.png) | ![](images/wake-sturn-follow.png) |
| S-turn, top | ![](images/before/wake-sturn-top.png) | ![](images/wake-sturn-top.png) |
| Stopped, top | ![](images/before/wake-stopped-top.png) | ![](images/wake-stopped-top.png) |

Against the reference photographs: the after captures show the diverging white arms, a dense
fragmenting centre wash and dark channels between them, as in the aerial reference. They do not yet
show the curling, breaking quarter waves at the transom corners seen in the low stern-view reference
(breaking is a threshold proxy on a linear solver), and the boat is a placeholder model.

### Reproducible scenario matrix (improvement plan §13)

`npx playwright test tests/e2e/validation.spec.ts` resets the simulation for each scenario, drives it
with scripted controls (a proportional lever controller for the fixed-speed runs), pauses, and
captures three fixed cameras: **overhead drone** (`top:80`), **low stern** and **close waterline**,
into `docs/images/validation/<scenario>-<view>.png`. Metrics go to
[`validation-scenarios.json`](validation-scenarios.json). Seas are seeded presets; capture timing is
real-time driven, so frames differ slightly between runs.

| Scenario | Sea | Speed at capture | Pitch | Wetted m² | Notes |
| --- | --- | --- | --- | --- | --- |
| stationary-engine-off | calm | 0.0 kn | −0.1° | 9.9 | at rest, stable (regression test in `boat-water.spec.ts`) |
| low-speed-thrust | calm | 2.4 kn | −0.6° | 9.3 | prop wash active at low speed |
| straight-05kn | photo | 4.0 kn | −4.0° | 9.9 | displacement regime |
| straight-15kn | photo | 13.0 kn | 5.6° | 6.1 | hump / transition (bow-up trim) |
| straight-25kn | photo | 23.5 kn | 0.8° | 3.9 | planing |
| straight-35kn | photo | 34.6 kn | 4.1° | 1.9 | planing, narrow wake |
| rapid-acceleration | photo | 23.6 kn at 4 s | 2.0° | 3.5 | |
| coasting | photo | 25.0 kn | −3.7° | 4.5 | thrust 0: hull waves remain, prop wash fades |
| emergency-deceleration | photo | 20.3 kn | −1.2° | 6.1 | full reverse thrust |
| sharp-turn | photo | 26.1 kn | −0.4° | 2.0 | roll 13.7° into the turn |
| s-turn | photo | 21.6 kn | 3.7° | 4.8 | was 3.1 kn before yaw damping (hull spun out) |
| gentle-swell | gentle | 35.0 kn | 1.2° | 2.8 | |
| rough | rough | 30.1 kn | 3.8° | 3.3 | no hopping |

The fixed-speed controller undershoots slightly at low targets (5 kn → 4.0 kn, 15 kn → 13 kn) because
the lever only sets thrust; the labels give the intended speed.

Numerical checks added with the overhaul (`gputest.sim.ts`): wake **resolution convergence** at 1, 0.5
and 0.25 m cells (centreline wavelength vs λ = 2πU²/g within 0.2 / 0.2 / 1.2 %, wake angle 16.8° at
all three), and the idle-stability e2e regression.

Pending / not captured as dedicated stills: two-boat cross-wake, 10-minute stress soak, coastal/underwater (M6), device-loss recovery.

---

## Known limitations (validation-relevant)

- Measured Kelvin angles sit systematically below R7 Eq. (3); documented, not force-fitted.
- Boat mesh is untextured white (placeholder material); a GLTF hull can be loaded with `?boat=<url>`, but none ships.
- The near-field bow-wave crest is an empirical term, and breaking is a threshold proxy.
- No screen-space or boat reflections; no soft-particle depth fade (renderer depth-copy limitation).
- Far-wake beyond the 256 m patch is not continued (M5).

## Phase 3 (improvement-v2) verification

### Deterministic scenario harness

`tests/e2e/validation.spec.ts` now runs in lockstep (one fixed step per rendered frame, camera and sky
on simulation time), resets and pauses in a single call, advances by step count, uses CPU water for the
hull, seeded RNGs, order-independent (atomic) spray deposits, no periodic sky refresh, and hides the
HUD. **Repeatability, two consecutive runs:** all 13 scenario metric rows identical (speed, pitch,
roll, wetted area, thrust, load). Images: 0 of 39 byte-identical; at most 5.7 % of pixels differ by
more than 32/255, all in low stern views where GPU spray particles overlap (particle blending order
and sub-step emission sweep are not deterministic). Before the harness rework the same comparison
gave 2 differing metric rows and up to 70 % of pixels changed.

### Wake measurements (overhead captures, 80 m altitude, ≈ 0.093 m/px)

Foam = brightness > 200 in connected regions ≥ 12 px inside ±12 m of the track (removes sun-glint
speckle). These are **image measurements of this renderer**, not comparisons with the reference
photographs, whose boat size, speed, camera and weather are unknown.

| Run | 5 m behind | 10 m | 20 m | 30 m | 40 m | Foam patch size median / 90th |
| --- | --- | --- | --- | --- | --- | --- |
| 15 kn | 5.6 m, 90 % | 4.1 m, 100 % | 6.1 m, 90 % | 15.7 m, 58 % | 10.8 m, 47 % | 0.48 / 1.28 m |
| 25 kn | 4.7 m, 83 % | 5.2 m, 100 % | 2.8 m, 100 % | 11.5 m, 36 % | 8.7 m, 41 % | 0.48 / 1.14 m |
| 35 kn | 4.9 m, 44 % | 5.7 m, 90 % | 0.9 m, 100 % | 5.1 m, 66 % | 12.4 m, 25 % | 0.47 / 1.25 m |

(width of the foam envelope, % of that width covered.) The wake widens and fragments with distance;
the narrow 20 m readings at 25/35 kn are gaps between intermittent breaking events on the arms. The
apparent foam half-angle at 35 kn is ≈ 6°, inside the Rabaud–Moisy narrowing regime; the resolved-wave
angle discrepancy (measured ≈ 10–15 % below R7 Eq. 3) is unchanged and not force-fitted.

### Visual checks performed (captures + clips)

- Boat reflection: debug view `boat reflection` and on/off captures in calm water (mirror image
  present with reversed-Z after the MirrorCamera fix; empty before it).
- Sun glint: total mss = Cox–Munk; glint breaks into many highlights in the photo preset (clip
  `docs/videos/sun-glint-reflection.webm`).
- Breaking/sheets/re-entry: `quarter-waves-sheets.webm`, `stern-low-wake.webm`; S-turn overhead shows
  the outer arm as separate breaking patches (previously a solid ribbon).
- Foam advection: `foam-advection-overhead.webm` (pattern moves and stretches with the flow).
- Hull contact: `hull-contact-waterline.webm`, waterline captures (contact shadow, refraction of the
  submerged hull, no water inside the boat).
- Water-only photo preset and calm benchmark: calm remains exactly flat (Hs 0) with boat waves.

### Not achieved / remaining gaps against the reference photographs

- No truly overturning crests or curling lips: the height field cannot overturn; "curling quarter
  waves" are approximated by breaking-crest sheet particles above an echelon crest pattern.
- Near the stern the dense wash still reads as smooth white sheets at close range; the reference shows
  more volumetric, bubbly texture there.
- Foam feature sizes (≈ 0.5 m median) are set largely by the shader pattern scales, not measured.

## Lighting overhaul: before/after captures

- **Harness:** `tests/e2e/lighting.spec.ts`.
  - Photo sea, lockstep, deterministic hull water, throttle 0.75, paused at step 840 (≈ 32 kn), HUD hidden.
  - Five fixed cameras: stern follow, overhead (70 m), waterline, front three-quarter, low horizon.
  - `SKY=<preset>` selects the sky; `TONEMAP=` selects the tone mapper; `LIGHT_OUT=` sets the output folder.
  - Writes PNGs plus `<sky>-state.json` (tone mapper, exposure, sun irradiance, speed).
- **Images:** `docs/images/lighting/` (after, every preset); `docs/images/lighting/before/` (old pipeline, same state); `docs/images/lighting/tonemap/{agx,aces}/` (new pipeline under the other operators).
- **Statistics:** computed on display-referred, sRGB-encoded Rec.709 luma.
  - Clipped = any channel ≥ 0.995.
  - Saturation = (max − min) / max per pixel, averaged.

![Luminance histograms](images/lighting/histograms-day.png)

### Clear midday, identical state

The before and after columns differ in the whole pipeline. Before: ACES, Preetham luminance, grey sun clamp. After: Neutral plus the daylight model.

| View | Before: median luma | After: median luma | Before: % clipped | After: % clipped | Before: mean saturation | After: mean saturation |
| --- | --- | --- | --- | --- | --- | --- |
| stern follow | 0.78 | 0.33 | 0.00 | 0.00 | 0.39 | 0.55 |
| overhead | 0.07 | 0.07 | 0.00 | 0.00 | 0.87 | 0.88 |
| waterline | 0.89 | 0.54 | 0.10 | 0.12 | 0.24 | 0.47 |
| front three-quarter | 0.92 | 0.63 | 0.07 | 0.12 | 0.21 | 0.40 |
| low horizon | 0.77 | 0.40 | 0.00 | 0.00 | 0.37 | 0.57 |

- **Before:** most pixels sat in the 0.85–0.97 band, and the sky and the water at grazing angles were milky.
- **After:** the histograms spread over the whole range. The 99th percentile stays at 0.79–0.97, so sunlit hull and foam remain bright without clipping. The 1st percentile is 0.06–0.12 (Neutral does not crush shadows).
- **Clipping:** at most 0.12 %, only in sun glints.
- **Sky probe:** with the environment cube read back, horizon luminance is 1.6× the 40–90° sky (measured clear skies: 1.3–3). The overcast zenith is 2.3× its horizon (Moon–Spencer: 3×).

### Tone mappers, same scene (clear midday, new light levels)

| View | Neutral: p1 | Neutral: p50 | Neutral: sat | AgX: p1 | AgX: p50 | AgX: sat | ACES: p1 | ACES: p50 | ACES: sat |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| stern follow | 0.069 | 0.33 | 0.55 | 0.083 | 0.45 | 0.40 | 0.030 | 0.41 | 0.47 |
| waterline | 0.059 | 0.54 | 0.47 | 0.078 | 0.60 | 0.31 | 0.030 | 0.64 | 0.36 |
| front three-quarter | 0.120 | 0.63 | 0.40 | 0.173 | 0.65 | 0.25 | 0.090 | 0.71 | 0.30 |
| low horizon | 0.075 | 0.40 | 0.57 | 0.095 | 0.51 | 0.39 | 0.040 | 0.49 | 0.48 |

- **AgX** lifts the blacks and desaturates: the sky goes grey-pale and the scene looks hazy.
- **ACES** crushes the shadows (p1 ≈ 0.03) and shifts the blues.
- **Neutral** keeps the blue sky and deep-blue water. It is the default.

### Presets (Neutral, default exposure)

| Preset | Exposure comp. | Median luma per view (stern / overhead / waterline / front / horizon) | Worst % clipped |
| --- | --- | --- | --- |
| Clear midday (`day`) | 0 EV | 0.33 / 0.07 / 0.54 / 0.63 / 0.40 | 0.12 |
| Morning | 0 EV | 0.47 / 0.08 / 0.58 / 0.51 / 0.57 | 0.01 |
| Afternoon | 0 EV | 0.44 / 0.07 / 0.76 / 0.70 / 0.57 | 3.8 (front three-quarter: broad sun glitter) |
| Overcast | 0 EV | 0.58 / 0.12 / 0.79 / 0.70 / 0.74 | 0.00 |
| Sunset | −1.5 EV | 0.22 / 0.02 / 0.58 / 0.44 / 0.35 | 1.6 (sun glitter path) |

Dawn uses −1 EV. Its captures were checked during tuning, not stored.

### Regression checks after the lighting change

- **Unit tests:** 89 passed, 1 skipped (vitest). Includes 8 daylight tests.
- **E2E:** `gpu`, `boat-water`, `smoke`, `gltf` and `adaptive-quality` specs, 6 tests passed. The simulation numerics are unchanged: wake GPU/CPU parity, Kelvin angles and convergence.
- **Performance:** `perf-subsystems` "full (high)" at 2560×1440 measured 61.4 fps, frame p50 16.2 ms, p95 19.0 ms, GPU render 0.08 ms. The baseline was 61 fps, 16.2 ms, 20.6 ms, 0.07 ms. No regression: the sky shader runs only for background pixels and for the cube refresh, every 60 s.

### Known lighting limitations

- **Glitter:** sun glitter is filtered (Cox–Munk residual roughness). Beyond ~50 m it is a smooth bright sheen, not individual sparkles, so sun-facing afternoon views clip up to ~4 %.
- **Sky colour:** the chromaticity compression (exponent 0.75) and the aerial-haze tint were judged visually against photographs. They are not fitted to measured spectra.
- **No luminance measurements:** absolute luminances were not compared with field measurements; the model components (ESRA, CIE) are standard.
