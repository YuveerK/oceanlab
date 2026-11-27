# Research notes

Primary references from the OceanLab implementation brief (§17), linked to the modules, equations and verification status that this codebase actually uses. **Reproduction / approximation / inspiration** are stated per item. Papers are not a licence to copy accompanying source; every algorithm here is an independent implementation.

Unread or only partially inspected sources are marked. Where internet access was available during this build, abstracts and HTML/PDF summaries were consulted; full equation transcriptions for R2/R5/R8 remain based on secondary summaries plus the brief and should be treated accordingly.

---

## R1 — Tessendorf, *Simulating Ocean Water* (2004 course notes)

- **Link:** [Author-hosted PDF](https://jtessen.people.clemson.edu/reports/papers_files/coursenotes2004.pdf)
- **Used for:** Gaussian complex amplitudes `h̃₀(k)`, time evolution `h̃(k,t) = h̃₀ e^{−iωt} + h̃₀*(−k) e^{iωt}`, horizontal displacement via `i k̂ h`, normals from the displacement Jacobian, Hermitian real-valued surface.
- **Modules:** `src/ocean/Spectrum.ts`, `src/ocean/WaterSampler.ts`, `src/ocean/WaveCascades.ts`, `src/ocean/ReferenceFFT.ts`, `src/gpu/GpuFFT.ts`
- **Status:** **Reproduction** of the standard Tessendorf pipeline for the global ocean (not of any particular demo codebase). Cascades (1024 / 128 / 16 m at 256²) are an engineering extension for multi-scale coverage.
- **Verified:** CPU DFT/FFT oracle, GPU Stockham IFFT parity (rel. RMS ~1e−7), Hermitian residual near precision, variance/Hs tests.

## R2 — Horvath, *Empirical Directional Wave Spectra for Computer Graphics* (DigiPro 2015)

- **Link:** [SIGGRAPH DigiPro 2015 open-access index](https://www.siggraph.org/sites/default/files/open-access-digipro-2015.html)
- **Used for:** Directional empirical spectra / finite-depth TMA ideas as motivation for JONSWAP + Donelan–Banner spreading.
- **Modules:** `src/ocean/Spectrum.ts` (spreading models)
- **Status:** **Inspiration / approximation.** Full DigiPro paper formulas were not independently re-derived line-by-line in this session; the concrete JONSWAP α, ωₚ, γ and Donelan–Banner / cos-2s implementations follow Arc Blanc [R3] §3.1 and Xue et al. [R4] eq. 4–6 (cited in code). Spreading ∫D dθ = 1 is unit-tested.

## R3 — *Arc Blanc: a real time ocean simulation framework* (JCGT 14(1), 2025)

- **Links:** [JCGT PDF](https://jcgt.org/published/0014/01/05/paper.pdf) · [arXiv:2503.03326](https://arxiv.org/abs/2503.03326)
- **Used for:** Overall ocean + hull interaction architecture; JONSWAP / Donelan–Banner spectrum setup; clipped-panel hydrostatics idea (ch. 4).
- **Modules:** `src/ocean/Spectrum.ts`, `src/physics/Hydrodynamics.ts`, `src/physics/BoatPhysics.ts`
- **Status:** **Architecture inspiration + partial equation use.** Hydrostatics are an independent closed-form clip of hull triangles against the sampled surface (Archimedes + righting moments). Dynamic planing pressure is **empirical** (documented in Hydrodynamics.ts), not a CFD reproduction of Arc Blanc. A 2026 journal correction to derivative equations (brief §17) was **not verified against a corrected PDF in this session** — treat Arc Blanc derivative formulas as unread for our wake solver (we do not use their wake formulation).
- **Verified:** Flat-water displacement volume ≈ m/ρ, heel recovery, thrust/turn unit tests.

## R4 — Xue et al., *Real-Time Interactive Hybrid Ocean* (arXiv:2511.02852, 2025 preprint)

- **Link:** [arXiv:2511.02852](https://arxiv.org/abs/2511.02852)
- **Used for:** Fetch-limited JONSWAP parameters and cos-2s spreading (eq. 4–6) as cited in `Spectrum.ts`. The paper’s hybrid FFT + wave-particle **replacement patch** is **not** implemented.
- **Status:** **Partial equation use** for the wind-sea spectrum. Interactive wake is a separate perturbation-only spectral potential-flow field (see below), **not** a reproduction of R4. Preprint status; independently validated only via our own Hs / spreading / FFT tests.

## R5 — Yuksel et al., *Wave Particles* (SIGGRAPH 2007)

- **Link:** [Author project page](https://www.cemyuksel.com/research/waveparticles/)
- **Status:** **Not implemented.** Inspected at the architectural level only. Local interaction uses a heightfield / spectral patch instead of wave particles. Remains a backlog option for M5+ if a particle-based local solver is preferred.

## R6 — Jeschke & Wojtan, *Generalizing Shallow Water Simulations with Dispersive Surface Waves* (2023)

- **Links:** [NVIDIA project](https://research.nvidia.com/labs/prl/shallow-water-simulation/) · [Publication](https://research.nvidia.com/publication/2023-08_generalizing-shallow-water-simulations-dispersive-surface-waves)
- **Status:** **Inspiration only / not implemented.** The paper partitions bulk shallow-water flow from dispersive surface waves. Our default open-ocean depth is 500 m; we use linear finite-depth dispersion `ω² = g k tanh(kh)` inside the wake FFT, not a shallow-water / dispersive hybrid. Relevant for a future coastal milestone (M6).

## R7 — Rabaud & Moisy, *Ship Wakes: Kelvin or Mach Angle?* (PRL 110, 214503, 2013)

- **Links:** [DOI](https://doi.org/10.1103/PhysRevLett.110.214503) · [arXiv:1304.2653](https://arxiv.org/abs/1304.2653)
- **Used for:** Finite-size wake angle model Eq. (3); Gaussian moving pressure experiment; envelope angle measurement via maxima of `|ζ|`.
- **Modules:** `src/wake/KelvinAnalysis.ts` (`rabaudMoisyAngle`, `wakeEnvelope`, `fitWakeAngle`), `src/wake/SpectralWakeCpu.ts`, `src/wake/WakeSolver.ts`, `src/gputest.sim.ts` (`kelvinExperiment`)
- **Status:** **Validated approximation.** We implement the same linear deep-water potential-flow framework and the R7 measurement protocol (complex amplitude `|η + iH|`, `Ĥ = √(G/g) φ̂`). We do **not** hardcode a universal V-angle; the propeller foam trail is a separate field and is not used to fake geometry.
- **Measured (GPU, L = 8 m, axisymmetric Gaussian P ∝ exp(−2π² r²/L²)):**

  | Fr | Measured half-angle | R7 Eq. (3) | Notes |
  | --- | --- | --- | --- |
  | 0.5 | 16.80° | 19.43° | ~14 % low; λ_centreline 12.59 m vs λ_g = 12.57 m |
  | 1.0 | 9.59° | 11.24° | ~15 % low; Mach-like narrowing |
  | 2.0 | 5.22° | 5.69° | ~8 % low |

  Gallery: `docs/images/kelvin-gallery.png`. Trend matches R7 (Kelvin → Mach narrowing); absolute angles sit systematically ~10–15 % below Eq. (3) under our envelope fitter / pressure filter / sponge — documented, not retuned to force agreement.

## R8 — Dupuy & Bruneton, *Real-time Animation and Rendering of Ocean Whitecaps* (2012)

- **Links:** [Author repository](https://github.com/jdupuy/whitecaps) · [DBLP](https://dblp.org/rec/conf/siggrapha/DupuyB12.html)
- **Used for:** Jacobian-based whitecap coverage idea and distant foam filtering motivation.
- **Modules:** `src/rendering/OceanMaterial.ts`, cascade foam channel in `WaveCascades.ts`
- **Status:** **Inspiration / approximation.** Whitecaps use a Jacobian threshold with hysteresis and lifetime on cascade textures; vessel foam is a separate density field (§9). Procedural Worley/fBm lace **modulates** density and does not replace it. Source code from the author repo was **not** copied (licence check: treat as unread for redistribution).

---

## Interactive wake (this project’s choice)

**Chosen solver:** linear spectral potential-flow heightfield on a world-anchored periodic patch (`SpectralWakeCpu` / `WakeSolver`), with a §7.1 non-dispersive baseline (`BaselineWaveCpu`) kept for comparison and Mach-cone tests.

| Aspect | Decision |
| --- | --- |
| Coupling to FFT ocean | **Perturbation-only:** `η_total = η_global + window · η_wake` (not an R4 replacement patch) |
| Dispersion | `G = k tanh(kh)`, `ω = √(gG)`; exact per-mode update about hydrostatic equilibrium `η_p = −P̂/g` |
| Hull forcing | Analytic hull bottom immersion as pressure head, CPU-normalised so Σ head·dA ≈ F_y/(ρg) |
| Boundaries | Moving Chebyshev sponge + hard clear for r > 0.97 |
| Baseline (§7.1) | `η_tt + μ η_t = c² ∇²(η + head)`, symplectic Euler, CFL substeps |

Wave particles [R5] and R4 hybrid patches remain backlog. Foam / spray are **not** the geometric wake.

---

## Engineering references (APIs verified against pinned versions)

- **three@0.187** WebGPURenderer + TSL (`StorageTexture`, `uniformArray`, `mx_worley_noise_vec2`, `resolveTimestampsAsync`, `trackTimestamp`)
- **@dimforge/rapier3d-compat@0.21** 3D rigid body forces/impulses
- Vite 8, Vitest 5, Playwright 1.65 (Chrome channel for hardware WebGPU on Windows)

---

## Improvement plan §12 — what is implemented, approximated, or unsuitable

Status of each reference against the photorealism overhaul (2026-11). "Implemented" means the
method's mathematics is in the code and tested; "approximated" means an independent, simpler
model inspired by it; "unsuitable" means evaluated and rejected for a browser/WebGPU budget.
Links were taken from the plan and the earlier research pass; they were not re-fetched for this update.

| Reference | Status | Where / how |
| --- | --- | --- |
| Tessendorf, *Simulating Ocean Water* [R1] | **Implemented** | `Spectrum.ts`, `WaveCascades.ts`: JONSWAP + spreading, 3 band-limited cascades (no double counting — `defaultBands`), choppy displacement, Jacobian. Calm preset is exactly flat (wind 0, swell 0). |
| Yuksel, *Wave Particles* [R5] | **Not used** | The spectral wake is exact for linear dispersion on a periodic patch; wave particles would add a second local model without improving the photographed (planing, breaking) regime. |
| Jeschke & Wojtan 2023 [R6] | **Approximated (idea only)** | Its "bulk flow + dispersive surface waves" split motivates our split into a linear dispersive wake (`WakeSolver`) plus empirical non-linear near-field terms (bow wave, prop wash, turbulence). Their shallow-water bulk solver is **unsuitable** here: open-ocean depth, and planing-hull flow is not shallow-water flow. |
| Bruneton, Neyret & Holzschuch 2010 | **Implemented (core idea)** | `OceanMaterial`: per-cascade footprint fade; the removed slope variance is added to GGX roughness (α² = α₀² + Σσ²), so geometry → normals → BRDF transition with distance without aliasing. Their full analytic sea-BRDF integration is not used. |
| Dupuy & Bruneton, whitecaps [R8] | **Approximated** | Jacobian-threshold whitecaps with hysteresis/lifetime on the cascades; vessel foam is a separate advected field. No code copied (licence). |
| Rabaud & Moisy, *Kelvin or Mach* [R7] | **Implemented + validated** | Wake angle vs Froude number measured in `gputest.sim.ts` (Fr 0.5/1/2) and at three grid resolutions (convergence test). Speed-dependent angle; not forced to 19.47°. |
| NVIDIA WaveWorks / Triton SDK | **Unsuitable (closed, native)** | Proprietary C++/DirectX/CUDA SDKs, not usable in a browser. Used only as a qualitative bar (FFT cascades + local wake + foam + spray is the same architecture class). |
| Three.js TSL / StorageTexture docs | **Implemented** | All GPU work is TSL compute on `StorageTexture`/storage buffers (three r187). |

### Methods from the plan, by status

**Implemented and measured**

- Finite-depth dispersion ω² = g k tanh(kh) in the wake (exact per-mode update); centreline
  wavelength matches λ = 2πU²/g within 0.2–1.2 % at 1, 0.5 and 0.25 m cells.
- Nested multiresolution wake: 0.5 m far field (256 m) + 0.125 m near field (32 m) around the hull,
  same solver and forcing, blended with a smooth window (`NearWake.ts`). Visual/foam/spray use both;
  hull queries use the far field only (see architecture: near-field self-feedback was unstable).
- Semi-Lagrangian advection–decay foam with sources (∂F/∂t + u·∇F = S − λF; diffusion is the
  scheme's own numerical diffusion, not an explicit D∇²F term) plus an advected second state:
  mass-weighted foam age, turbulence intensity k, subsurface air, and a breaking-intensity proxy.
- Spray: gravity, quadratic drag with physical radius, wind, droplet vs mist populations, water
  collision, and re-entry foam deposition.
- Beer–Lambert body colour: deep reflectance R∞ = 0.33 b_b/(a + b_b) plus a sea-floor term
  exp(−K·H·(1 + 1/μ_v)) along the two-way optical path; four optical presets.

**Approximated (empirical, documented as such)**

- Near-field bow wave (`BowWave.ts`), prop-wash relief and sub-grid turbulence (`WakeDetail.ts`),
  laid along the boat's recorded track. Real bow-wave formation is non-linear (spray-root jets,
  breaking) and needs CFD; the 0.125 m linear grid improves the resolved part but does not break.
- Breaking detection: slope/height thresholds near the Stokes limit, not a breaking criterion.
- Turbulence: a scalar intensity that drives curl-noise eddies; no resolved vortex dynamics.
- Bubble scattering: spectrally flat backscatter increase from the subsurface-air field.

**Not implemented / unsuitable in this budget**

- MacCormack/BFECC foam advection: **not implemented or tested.** Rationale for deferring: foam is
  a saturating, source-dominated field and its visible detail comes from the shader's fragmentation
  model, so the semi-Lagrangian scheme's diffusion has not been the limiting artefact. A limited
  BFECC would be the next step if trails look too smeared at long range.
- Screen-space reflections and boat-in-water reflections: three r187's viewport depth/colour copy
  fails with the reversed 32-bit depth buffer used here (`depth32float → depth24plus` mismatch,
  observed when trying soft particles), so SSR and depth-faded particles are blocked on that bug
  or on a renderer change. Environment (sky) reflections are used.
- 3D Navier–Stokes / multiphase CFD: out of scope by design (plan §10).

---

## Phase 3 (improvement-v2) — research and feasibility

### Depth-copy "blocker" (3C): root cause, reproduction, fix

**Reproduction:** `depthrepro.html` / `src/depthrepro.ts` (three r187, WebGPU, Chrome 158, RTX 2080
SUPER). A plane in front of a box reads `viewportDepthTexture()` and shows the depth gap as colour.
Matrix over `reversedDepthBuffer` × `antialias` × depth-texture type:

| reversedDepthBuffer | MSAA | DepthTexture type | Result |
| --- | --- | --- | --- |
| false | off/on | default (UnsignedInt → depth24plus) | works |
| false | off/on | FloatType (depth32float) | fails: "copyFramebufferToTexture: Source and destination formats do not match. depth24plus depth32float" |
| true | off/on | default | fails: "… depth32float depth24plus" |
| true | off/on | **FloatType** | **works** |

So the failure is not multisampling, resolve, pass ordering or a sampled/attached feedback loop:
`viewportDepthTexture()` copies the framebuffer depth into a shared `DepthTexture` whose default type
does not match a reversed-Z (`depth32float`) depth buffer. **Workaround (used):** pass a `FloatType`
`DepthTexture` (`src/rendering/SceneDepth.ts`). Upstream: the shared default should follow the
renderer's depth format; not yet reported upstream from here.

**Second reversed-Z defect: `reflector()`.** With `reversedDepthBuffer: true` the planar reflection
rendered nothing (debug view `boat reflection`: coverage 0 everywhere); with it off the boat
reflected correctly. ReflectorNode builds its oblique near-plane projection (Lengyel 2005) with
standard-depth formulas, and the renderer's reversed-Z path then recomputes or misreads that matrix.
**Fix (used):** `src/rendering/MirrorCamera.ts` is handed to the reflector as its virtual camera and
rebuilds the projection just before the mirror pass: standard WebGPU perspective → oblique clip at the
water plane → reversed-Z by z' = w − z (row 3 := row 4 − row 3, which reproduces three's reversed
perspective exactly for the unclipped case). Verified by the reflection debug view and on/off captures.
Reversed-Z is kept: the scene spans 0.1 m to 1000 km.

Approaches considered for reflections: SSR was not chosen (the boat often reflects from outside the
screen, e.g. low stern views, so SSR misses exactly the visible case and needs a fallback anyway).
**Chosen:** three's `reflector()` planar reflection at half resolution, with its virtual camera
restricted to layer 0 (hull, outboard), composited by coverage and distorted by the surface slope;
the sky stays the roughness-aware environment map. Refraction uses the scene colour/depth copies
(`viewportSharedTexture` + float depth). Soft spray uses the same float depth.

### Breaking waves (3D): evaluated methods

| Method | Cost / suitability here | Decision |
| --- | --- | --- |
| Localized SPH / PBF | 10⁵–10⁶ particles for a few m³ at cm resolution; surface reconstruction pass; stiff time step. Exceeds a 2–4 ms budget alongside the existing solvers. | Not implemented |
| Localized FLIP/APIC | Grid + particles + pressure projection in a moving 3D box; also needs surface reconstruction and coupling to the height field. | Not implemented |
| Height-field breaking (Thürey et al. 2007) | Detects steep crests on a height field and emits particles; height field itself never overturns. | **Adopted in spirit**: detection on the existing wake height field, sheets as particles |
| Height field + particles (Chentanez & Müller 2010; Huang et al. 2021 "Ships, Splashes, and Waves on a Vast Ocean") | Height field carries waves; particles carry detached sheets/droplets that return mass and momentum to it. | **Adopted, simplified**: sheets/droplets are emitted with local flow velocity, fly ballistically with drag, and on re-entry deposit foam/air; mass/momentum is not returned to the height field (one-way) |
| Explicit advected sheets (ribbon meshes) | Coherent sheets need topology management for stretching/tearing. | Approximated by elongated, velocity-aligned sheet particles that fragment into droplets |

**Breaking detection** (`FoamSolver`, per cell): (a) steepness |∇η| against the Stokes/Miche limit on
a crest — physically motivated; (b) kinematic ratio B = u·ĝ / c (surface particle speed over local crest
speed c = |η_t|/|∇η|), onset ≈ 0.85 following Barthelemy et al. (2018, J. Fluid Mech. 841) — physically motivated, but u
is the *linear* surface velocity so B is under-estimated near breaking; (c) surface convergence −∇·u —
empirical; (d) the near-field bow-wave crest term — empirical. Hull impact velocity and transom
separation drive the spray/sheet emitters (`SprayDriver`), not the foam criterion.

**Lifecycle as implemented:** crest formation (resolved + near-field bow wave, echelon crests at
λ ≈ 3.5 m) → breaking initiation (criteria above) → sheet detachment (sheet particles with inherited
crest velocity, not attached to the boat) → stretching (velocity-aligned, growing sprites) →
fragmentation (sheet dies at a randomised break-up age; hidden droplets on the same trajectories
appear) → re-entry (atomic deposit into the foam grid) → foam + subsurface air + turbulence
(foam solver second state) → dissipation (decay times, far history). Energy: no unbounded injection —
the height field is not displaced by sheets, so no positive feedback with the hull; the self-field
mask and idle-stability test are unchanged.

### Ocean optics (3B)

- **Slope statistics:** total mean-square slope (resolved cascades + BRDF residual) matches Cox &
  Munk (1954), mss = 0.003 + 5.12·10⁻³ U, at every preset (e.g. photo, U = 5 m/s: 0.0271 resolved +
  0.0015 residual = 0.0286). A fourth cascade (2 m patch, λ ≈ 1.6–25 cm) carries the gravity–capillary
  band with dispersion ω² = (gk + σk³/ρ) tanh kh; its amplitude is calibrated down where the
  saturation-range tail would exceed Cox–Munk (light winds). It shades normals only and moves into
  roughness with distance (Bruneton et al. 2010 filtering, already in place).
- **Water-leaving radiance:** L_w = R·E_d/Q·(1 − F)/n², Q = 3.5 sr, n = 1.333, with E_d = sky·(1 −
  0.066) + sun·cosθs·(1 − F(θs)) — energy-consistent with the reflected term F·L_sky. Previously
  R·E_d/π·0.54, i.e. about 2.4× brighter, which made the water pale ("blue plastic").
- **Not measured:** absolute radiance against field data; presets remain representative IOPs.

### Foam transport (3E)

CPU reference + tests (`src/foam/FoamAdvect.ts`, `tests/unit/foam-advect.test.ts`): bounds, uniform
translation, solid-body rotation, exponential decay, Gaussian diffusion σ² = σ0² + 2Dt, mass error and
floating-origin continuity. Measured on a 0.25 m grid, 3 s translation of a σ = 0.8 m blob: peak
0.46 (semi-Lagrangian) vs 0.83 (limited MacCormack); variance growth 0.77 vs 0.03 m². So the
"brush-stroke" smearing was, to a large part, semi-Lagrangian numerical diffusion. The GPU solver
now uses the limited MacCormack scheme (predictor pass + corrector, Selle et al. 2008 limiter) with
an explicit turbulent diffusion D = 0.01 + 0.25 k m²/s, and the foam *pattern* is advected with the
flow (two-phase advected texture coordinates, Neyret 2003) instead of being fixed in world space.

### Turbulence (3E)

Coherent eddies: Lamb–Oseen vortices shed alternately from the transom corners at the Kármán
frequency f = St·U/B (St ≈ 0.21) and from the propeller-jet edges in proportion to thrust (so the
wash churns at rest under thrust and not when coasting); cores grow by eddy viscosity and circulation
decays (τ = 6 s). Circulation magnitudes are empirical. Sub-grid curl noise remains, scaled by √k.

## Lighting, exposure and tone mapping (lighting overhaul, 2026-11)

### Audit of the previous pipeline

| Check | Finding |
| --- | --- |
| Tone mapping | Applied **once**, by the renderer's output pass (ACES Filmic, exposure 0.55). No material or post pass tone-maps again. |
| Gamma / colour space | Output colour space sRGB, applied once by the output pass. No shader applies a manual `pow(1/2.2)`. Textures are generated in linear space. |
| Clipping | Under 0.1 % of pixels clipped in all five capture views. The scene was **not** blown out in the strict sense. |
| What made it look overexposed | Median display luminance 0.77–0.92 in the views facing the sun or horizon, and low saturation (0.21–0.39). |
| Sun | Irradiance clamped to a grey [15.07, 15.07, 15.07]: no colour, and no link to the sky's level. |
| Sky (Preetham) | Horizon/zenith luminance ≈ 15; measured clear skies give 2–4. |
| Sky irradiance | Diffuse/direct horizontal ratio ≈ 0.31; clear days give 0.12–0.15. |
| Overcast | As bright as a clear sky. |
| Environment / PMREM | Built from the same Preetham sky, so the water reflected a horizon about 4× too bright. That is the "milky" water at grazing angles. |
| Water optics | Fresnel F0 = 0.0204 (n = 1.333) and the energy-consistent water-leaving radiance (Ocean optics 3B above) were correct. They were fed wrong sky radiance. |

Conclusion: the problem was the **light levels**, not the exposure or a double transform. Lowering global exposure would have darkened the boat and foam while leaving the sky/sun ratio wrong. Lowering the ocean colour would have broken the Fresnel balance. Neither was done.

### Daylight model (`src/rendering/Daylight.ts`)

- **Direct normal irradiance:** ESRA / Kasten Linke-turbidity formulation (Rigollier, Bauer & Wald 2000):
  - DNI = 1361 · exp(−0.8662 · T_L · m · δ_R(m));
  - m from Kasten & Young (1989); δ_R from Kasten (1996);
  - T_L = turbidity + 1.
- **Diffuse horizontal irradiance:** the ESRA clear-sky diffuse model from the same paper, with the same T_L:
  - E_dh = 1361 · Trd(T_L) · Fd(h).
  - The Liu & Jordan relation was tried first. It gave about 20 % less diffuse light than ESRA.
- **Sky luminance distribution:** CIE Standard General Sky (ISO 15469 / CIE S 011).
  - Clear sky uses type 12; with haze it moves to type 13.
  - A partly cloudy sky is the **sum** of a clear part and an overcast type-1 part. Each part's zenith luminance is solved numerically so that its integral matches its share of E_dh.
  - Interpolating the CIE parameters between types was tried first. The interpolation is strongly non-linear: at 10 % overcast it already removed the horizon brightening, leaving the horizon darker than the sky at 25° elevation.
- **Sky colour:** Preetham's single-scattering spectrum is used for chromaticity only, compressed as (ratio)^0.75 and renormalised to unit luminance. The original is too saturated toward red/blue because multiple scattering is missing.
  - Tested exponents: 0.25 (grey sky), 0.5 (grey-teal), 0.75 (natural blue). The choice was judged against photographs and the clear-sky chromaticity data above, not measured.
  - The low sky (< 10°) blends toward a pale blue-white aerial haze (≈ 9000 K). Toward the sun the haze takes the sun's colour (forward Mie scattering), which produces the warm low-sun glow.
- **Sun colour:** spectral beam transmittance at 0.61 / 0.55 / 0.465 µm.
  - Rayleigh τ = 0.008735 λ^−4.08 (Leckner 1978).
  - Ångström aerosol τ = β λ^−1.3, with β ≈ 0.04 (T_L − 2) (empirical mapping).
  - Resulting green/red ratio: 0.93 at 38°, 0.47 at 4°, 0.29 at 2.5°.
  - Preetham extinction with the sunset preset's Rayleigh ×2.2 gave a magenta-red sun (green/red 0.08), pink foam and pink glints.
- **Scene units:** W/m² ÷ 190.
- **Unit tests:** `tests/unit/daylight.test.ts` checks measured clear-day ranges, the CIE ratios, Moon–Spencer overcast, energy closure for clear and partly cloudy skies, the horizon brightening under partial cloud, and the overcast global irradiance ratio.

### Exposure

- **Metering:** fixed incident-light metering per preset, `exposure = 4.2 / E_global`, clamped to 0.25–12. This is the hand-held meter / "sunny 16" approach: a mid-grey under the preset's light maps to the same display value.
- **No auto exposure:** nothing adapts per frame, so nothing pumps.
- **Per-preset compensation:** each preset carries `exposureEV`, a default compensation added to the meter.
  - Clear midday, morning, afternoon, overcast: 0 EV.
  - Dawn: −1 EV. Sunset: −1.5 EV.
  - At dusk a photographer exposes for the bright sky; a meter would lift the scene back to midday brightness.
- **Manual controls:** the user's EV compensation, sun ×, sky/environment × and haze × act on top. They are labelled artistic controls.

### Tone mapping comparison

All three operators were run on identical scenes (same state, same five cameras). Statistics are in `docs/validation.md`.

- **ACES Filmic:** crushes the shadows (1st-percentile luminance 0.028 in the first comparison) and shifts the hues of saturated blues.
- **AgX:** desaturates everything. The sky turns grey-pale and the scene looks hazy.
- **Khronos PBR Neutral:** keeps hue and saturation up to about 0.8 and compresses only the highlights. The water reads as deep blue and the sky as blue.

Neutral is the default. AgX and ACES stay selectable.
