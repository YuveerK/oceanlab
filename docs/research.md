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
