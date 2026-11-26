# OceanLab — Research-driven real-time ocean engine

**Implementation brief for Cursor Agent / Claude Opus 5.5 (Medium)**  
**Revision:** 1.0 · 26 November 2026  
**Target:** Desktop browser, Three.js + WebGPU + TypeScript  
**Primary goal:** A visually convincing, physically plausible, interactive ocean with a controllable speedboat, persistent wakes, propeller wash, foam, ripples, spray and water–hull interaction.

---

## 0. Instructions for the coding agent

Act as a senior real-time graphics engineer, numerical simulation engineer, and TypeScript architect. Build the application in this repository, not just a plan, mockup, or tutorial. Use this document as the source of truth. The objective is a research-informed, working browser application, with a path towards game-quality visuals. It is not a claim to reproduce Rockstar's proprietary RAGE implementation or a naval-engineering-certified fluid solver.

1. Inspect the existing repository, package manager, README, and project rules first. Preserve unrelated user files. If empty, initialise a Vite + TypeScript project. Use npm unless an existing lockfile indicates another package manager.
2. Check the actual installed Three.js version and current official API documentation before writing code. Pin compatible dependency versions and commit the lockfile. Never invent TSL nodes, WebGPU methods, or shader APIs.
3. Read the primary references in §17. Maintain `docs/research.md` with paper links, relevant equations/sections, implementation decisions, limitations, and verification status. Check for newer directly relevant peer-reviewed work or updated preprints; report which methods are actually implemented. Do not treat an abstract as sufficient to reproduce a solver. If internet access is unavailable, use the references in this brief and explicitly document unread sources.
4. Implement in vertical slices according to §15. After each slice, run typechecking, tests, build, and a browser smoke test when possible. Keep the application runnable throughout. Use agent tools for actual file edits and command execution. Do not stop after scaffolding or leave essential functionality as TODOs.
5. Prefer correctness and observable progress over premature complexity. Implement the simplest real numerical solution, validate it, then upgrade. Do not describe Gerstner waves as FFT, cosmetic sprites as fluid coupling, or nondispersive ripple grids as physically accurate deep-water wakes.
6. Avoid asking for routine decisions: use the defaults below. Ask only if blocked by credentials, permissions, or truly irreversible choices. Do not download unlicensed assets or introduce paid services. No external API keys should be needed.
7. Use measured evidence: capture screenshots, run deterministic scenarios, collect frame timings, and distinguish measured from estimated numbers. If WebGPU cannot run in the agent's browser, do not claim visual or GPU validation; provide a reproducible manual test and continue with CPU/reference tests.
8. Maintain `docs/implementation-status.md` with completed, partial, planned, blocked items and the next concrete action. Update it after every milestone. When context or time is limited, finish the current working slice and record the exact remaining work. Never silently downgrade the target or claim completion for unimplemented features.
9. Keep the project independent of AI at runtime. AI is a coding/research aid. Neural solvers are optional experiments only after baseline numerical methods are validated.

### Initial response and execution

Briefly state repository findings, chosen versions, planned first slice, and any blockers, then execute. For a fresh repository, the first deliverable is a locally runnable scene with real displacement, lighting, camera controls, and a working capability check. Then proceed through the remaining required milestones as far as the current session permits. Do not merely return sample code in chat.

## 1. Product vision and quality bar

Create a full-screen interactive marine sandbox. A user should be able to drive a speedboat across a large ocean, accelerate, stop, turn sharply, encounter waves, and watch the water retain and disperse the disturbances left behind. The ocean should be compelling even when the boat is absent.

Visual reference: real footage of tropical coastal water, open sea, and moving powerboats; next-generation game water is a qualitative target. Use physically grounded optics rather than saturated blue paint, excessive bloom, opaque white wake decals, or repetitive sine patterns.

### Required MVP (milestones 0–4)

- Real WebGPU-backed spectral ocean with at least two frequency-separated FFT cascades, preferably three.
- Camera-relative ocean mesh LOD, continuous waves, dynamic wind and sea-state controls.
- Controllable boat with a procedural fallback model; pitch, roll, buoyancy, drag, thrust and steering.
- World-space persistent disturbance field: bow/stern waves, interacting ripples, turning wakes and disturbances from clicks or floating bodies.
- Dynamic advected foam and propeller wash, spray particles, water shading with Fresnel, sun glint and sky reflections.
- Follow camera, orbit/free camera, pause/reset, settings and performance/debug HUD.
- Deterministic seeds, documented controls, numerical tests and reproducible benchmarks.

### Advanced target (milestones 5–7)

- Dispersive or wave-particle wake solver, with explicit tests against deep-water dispersion and wake-angle behaviour.
- Research-grade spectral coupling of local interaction patches to the global wave field; persistent far wakes when a local domain moves.
- More accurate submerged-hull forces, planing approximation, improved spray and surface currents.
- Depth-dependent water optics, real scene reflection/refraction, submerged camera, caustics and shoreline interactions.
- Adaptive quality, performance regression suite, multiple boats and extensible API.

Do not make the advanced target a prerequisite for the first playable demo. Full-ocean 3D Navier–Stokes, CFD-grade cavitation, fully resolved turbulence, breaking-wave topology and true multiphase flow are out of scope for the baseline browser engine. Local 3D particle fluids are optional future research.

## 2. Stack and browser constraints

| Component | Decision |
| --- | --- |
| Language | TypeScript, strict mode, ES modules |
| Build | Vite, current supported Node LTS, pinned dependencies |
| Rendering | Three.js `WebGPURenderer`, `three/webgpu`, `three/tsl` |
| Compute | TSL compute kernels first; WGSL only where TSL demonstrably cannot express a required algorithm efficiently |
| Physics | Rapier 3D WASM (`@dimforge/rapier3d-compat` or a verified equivalent); custom hydrodynamic forces |
| UI | Native DOM/CSS and optional lil-gui; do not introduce React unless repository already requires it |
| Tests | Vitest for numerical/unit tests; Playwright for browser/integration tests |
| Assets | Procedural boat and sky by default; optional locally licensed GLB/HDRI with attribution |
| Deployment | Static Vite build, localhost in development, HTTPS in production |

Use one coherent GPU resource ownership model. Prefer TSL resources owned by the Three.js renderer. A separate `navigator.gpu.requestDevice()` does NOT create resources directly shareable with Three.js's device. If native WGSL is needed, first establish a documented, version-compatible integration with the same device and resource lifecycle; avoid private renderer fields unless isolated in a version-pinned adapter with tests and an explicit rationale. Do not rely on unsupported shader features or silently perform expensive CPU transfers.

Check secure context, `navigator.gpu`, adapter/device availability, renderer initialisation, storage buffer/texture limits, texture formats and optional features (e.g. timestamp-query, float filtering). A renderer falling back to WebGL does not mean compute shaders will work. Show a useful capability/error screen if true WebGPU is unavailable; optional explicitly labelled reduced WebGL/Gerstner mode is not required. Handle device loss, context teardown, resize, page visibility changes and shader compilation errors. Do not enable experimental flags as a normal user requirement.

### Setup commands (adapt to existing repository)

```bash
npm create vite@latest . -- --template vanilla-ts
npm install three @dimforge/rapier3d-compat lil-gui
npm install -D @types/three vitest @playwright/test
npm run dev
```

Check compatibility of `three` and its typings; install only necessary packages. Add `typecheck`, `test`, `test:e2e`, `build`, and `benchmark` scripts. Keep source maps and readable diagnostics in development. Do not overwrite an existing project using the scaffolding command.

## 3. Coordinate system, units and engine contracts

- Right-handed Three.js world, Y up, X/Z horizontal. Boat local forward is +Z (document camera orientation and any GLB transform).
- SI units: metres, seconds, kilograms, newtons, radians, m/s. Gravity 9.81 m/s²; seawater density approximately 1025 kg/m³. Never mix knots, km/h and m/s inside the solver.
- Ocean mean height y=0. Use a seeded PRNG, stable simulation time, and a fixed 1/60 s physics step. Rendering is independent of physics; interpolate transforms for smoothness. Clamp frame delta after tab suspension and cap catch-up substeps, recording dropped simulation time.
- Maintain absolute world positions on CPU (double precision JS numbers) and camera-relative positions on GPU. Floating-origin rebasing must preserve wave phase, wake history, foam, physics and camera. Snap geometry/clipmap origins without snapping actual wave positions.
- Distinguish Eulerian world position from undisplaced surface coordinates. When horizontal choppy displacement is enabled, height at a world point requires an approximate inverse mapping (e.g. 2–4 fixed-point iterations with convergence checks). Do not render one surface and query a materially different one for buoyancy without documenting the approximation.

Suggested internal contracts (custom project APIs, not Three.js APIs):

```ts
interface SeaState {
  windSpeed10m: number;
  windDirectionRad: number;
  fetchM: number;
  significantWaveHeightM?: number;
  peakPeriodS?: number;
  depthM: number;
  choppiness: number;
  seed: number;
}
interface WaterSample {
  height: number;
  normal: { x: number; y: number; z: number };
  velocity: { x: number; y: number; z: number };
  sampleTime: number;
  valid: boolean;
}
interface Disturbance {
  x: number; z: number;
  directionX: number; directionZ: number;
  radiusM: number;
  strength: number; // document units per solver; do not mix force and height
  kind: 'hull' | 'propeller' | 'impact' | 'ripple';
  time: number;
}
interface OceanEngine {
  initialize(): Promise<void>;
  updateSeaState(state: SeaState): void;
  step(dt: number): void;
  queueDisturbance(event: Disturbance): void;
  sampleWater(x: number, z: number, t: number): WaterSample;
  resize(width: number, height: number): void;
  dispose(): void;
}
```

Specify whether `sampleWater` is a CPU approximation or a cached GPU query; it must never hide a synchronous per-call GPU readback. Use typed data and explicit lifetimes rather than global mutable state.

## 4. Suggested code organisation

```text
oceanlab/
  src/
    main.ts
    core/           App.ts, Clock.ts, Capabilities.ts, ResourceTracker.ts
    gpu/            ComputeBackend.ts, TslBackend.ts, GpuProfiler.ts
    ocean/          OceanEngine.ts, Spectrum.ts, Complex.ts, ReferenceFFT.ts
                    GpuFFT.ts, WaveCascade.ts, OceanClipmap.ts, WaterSampler.ts
    interaction/    DisturbanceQueue.ts, LocalWaveGrid.ts, WavePackets.ts
                    PatchManager.ts, FoamField.ts, SurfaceCurrent.ts
    physics/        PhysicsWorld.ts, Boat.ts, Hull.ts, Buoyancy.ts
                    Hydrodynamics.ts, Propulsion.ts, Controls.ts
    effects/        SprayParticles.ts, SplashEmitter.ts
    rendering/      OceanMaterial.ts, WaterOptics.ts, ReflectionPass.ts
                    RefractionPass.ts, UnderwaterPass.ts, Sky.ts
    shaders/        (TSL modules and isolated WGSL, if needed)
    camera/         FollowCamera.ts, OrbitCamera.ts, FreeCamera.ts
    ui/             Hud.ts, Settings.ts, DebugViews.ts
    presets/        SeaStates.ts, QualityPresets.ts
    style.css
  tests/            unit/, integration/, e2e/
  benchmarks/       scenarios.ts, baseline.json (measured only)
  docs/             research.md, architecture.md, implementation-status.md
                    validation.md, performance.md, asset-licenses.md
  public/assets/
  README.md
```

Adapt names as needed, retaining separation between numerical simulation, physics, shading, GPU integration and UI. Avoid huge classes. Each solver should expose a testable CPU reference or mathematical invariant and a GPU implementation where appropriate.

## 5. Simulation pipeline and scheduling

Conceptual dataflow:

```mermaid
flowchart TD
  Input[Input and weather] --> Clock[Fixed-step clock]
  Clock --> Global[Global FFT cascade evolution]
  Clock --> Boat[Boat rigid body and hydrodynamic forces]
  Samples[Cached GPU samples / CPU reference] --> Boat
  Boat --> Sources[Hull, propeller and impact sources]
  Sources --> Local[Local wave / wake field]
  Global --> Surface[Surface composition]
  Local --> Surface
  Sources --> Foam[Foam, current and spray]
  Surface --> Foam
  Surface --> Samples
  Surface --> Draw[Water material and clipmap rendering]
  Foam --> Draw
  Boat --> Draw
  Sky[Sky / lighting / scene passes] --> Draw
```

Per fixed simulation step: consume controls; evaluate current-time water samples; clear previous applied forces according to Rapier API; apply buoyancy, damping, propulsion and steering; step rigid bodies; generate bounded disturbances using previous/current boat state; advance local wave, foam and spray solvers. Per render: evolve global FFT to consistent simulation/render time as needed, compose fields, build normals/mips, render opaque scene and optional offscreen passes, render ocean and particles, then HUD. GPU steps may be batched, but their ordering and logical timestamps must remain consistent. A one-step lag in coupling is acceptable initially if measured and stable.

Do not make CPU wait for GPU completion on every animation frame. For GPU sample feedback, dispatch a compact gather of hull points, asynchronously read back a ring of small staging buffers, timestamp the data, and use a low-latency CPU prediction when samples are stale. Never map the entire ocean texture every frame. Pause/reset must reset all fields, event queues, particles and clock coherently.

## 6. Global spectral ocean — required

### 6.1 Reference spectrum

Implement seeded Gaussian complex amplitudes and a verified directional spectrum. Start with Phillips for an FFT correctness baseline only; switch the default to JONSWAP with directional spreading. Use Tessendorf [R1], Horvath [R2], and the frequency-domain setup in [R4].

For angular frequency `ω` in rad/s, JONSWAP has the form:

```text
S(ω) = α g² ω⁻⁵ exp[-(5/4)(ωp/ω)⁴] γ^r
r = exp[-(ω-ωp)²/(2 σ² ωp²)]
σ = 0.07 below ωp, 0.09 above ωp (standard starting convention)
Sdir(ω,θ) = S(ω) D(ω,θ), integral D dθ = 1
ω² = g k tanh(k d)                  # finite depth; deep water: ω² = g k
cg = dω/dk                         # group velocity, deep water: 0.5 ω/k
P(kx,kz) = Sdir(ω,θ) (dω/dk) / k   # polar-to-Cartesian density conversion
Δk = 2π / L
```

`k = |(kx,kz)|` in rad/m. Exclude k=0, guard invalid depth and wind/fetch, prevent division by zero. If using Hz instead of rad/s, apply the correct 2π conversion. Implement a documented fetch/peak-frequency parameterisation and directional distribution from the selected paper. Use either wind/fetch-driven energy or a target Hs normalisation (not two independent contradictory controls). Verify discrete energy using `Hs ≈ 4 sqrt(m0)` where m0 is surface elevation variance. Apply smooth spectral band windows; total energy weights should sum to one in overlapping frequency bands. Account for Δkx Δkz, the FFT normalisation convention and the two travelling components; test the realised variance, rather than guessing factors of N or 2.

### 6.2 Evolve the spectrum and transform

```text
h(k,t) = h0(k) exp(iωt) + conjugate(h0(-k)) exp(-iωt)
η(x,z,t) = IFFT2[h(k,t)]
∂η/∂x = IFFT2[i kx h(k,t)]
∂η/∂z = IFFT2[i kz h(k,t)]
```

Implement horizontal displacement using the selected Tessendorf sign convention, e.g. spectral `-i k/kAbs * h` with consistent Fourier convention and choppiness multiplier. Derive displacement derivatives for normals and Jacobian. Treat zero/Nyquist modes correctly (especially odd derivative terms and self-conjugate bins). Use one frequency indexing convention, document it, and apply checkerboard correction only if using centred frequency ordering.

Build a tiny Float64 CPU direct DFT oracle and radix-2 FFT reference. Compare GPU against CPU at N=8,16,32 using deterministic complex inputs. Then implement a separable GPU IFFT (Stockham autosort or correctly bit-reversed radix-2 butterflies) with ping-pong storage, one pass per stage unless legal workgroup barriers suffice, no cross-workgroup assumptions. Pack compatible complex fields to reduce dispatches and bandwidth after correctness. Normalise exactly once per dimension or once by N²; ensure float precision/format is adequate. Read back only in tests or diagnostic sampling. Update final displacement, slopes and Jacobian textures with appropriate texture filtering and mipmaps.

### 6.3 Cascades and mesh

| Cascade | Domain side | Baseline grid | Responsibility |
| --- | ---: | ---: | --- |
| C0 | 1024 m | 256² | Long swell |
| C1 | 128 m | 256² | Wind waves |
| C2 | 16 m | 256² | Fine gravity waves / slope detail |

These are initial values, not validated optimums. Each has frequency bands limited by its domain and Nyquist wavenumber. Use shared wind/spectrum with smooth overlap windows and independent deterministic phases. Avoid repeating patterns through cascades and carefully chosen orientation/phase offsets; preserve world-space continuity. Geometry displacement and shading-only high-frequency detail should be separated based on sampling footprint. Do not displace vertices with frequencies the mesh cannot resolve.

Use concentric mesh rings or a projected grid / clipmap, with near geometry resolution appropriate for the hull and smooth horizon. Handle cracks via stitched indices or morphing; do not expose obvious skirts. Camera follows across the world while shader samples remain anchored in world coordinates. Derive normal using displaced surface tangents (cross product, correct orientation); slope-only normal is a documented approximation where horizontal displacement is negligible. The surface must not collapse or invert catastrophically at high choppiness.

## 7. Interactive water and wake generation — required + research upgrade

### 7.1 Baseline local wave field

Start with a world-aligned 512² grid covering 128 m × 128 m (quality-adjustable), centred near the boat with additional trailing coverage when feasible. Store height perturbation η and previous height or vertical velocity in ping-pong float buffers/textures. A linear damped wave equation is an acceptable first numerical implementation:

```text
∂²η/∂t² + μ ∂η/∂t = c² ∇²η + s(x,z,t)
v_next = v + dt [c² laplacian(η) - μ v + s]
η_next = η + dt v_next
```

Here `v` is vertical perturbation velocity (m/s), `c` is the chosen wave speed (m/s), `μ` is damping (1/s), and `s` is acceleration (m/s²). Use a 5-point Laplacian with dx²/dz² denominators; use consistent units. For equal cell spacing, respect the 2D explicit-wave CFL bound `c dt / dx <= 1/sqrt(2)` with a safety margin and appropriate damping/integrator limits. Use substeps as required; do not clamp an unstable field and call it stable. Validate an impulse, superposition and attenuation against the CPU reference.

Use a smooth absorbing boundary/sponge, not periodic wrapping for this local field. Scroll the domain by whole-cell offsets using a ring mapping or copy/ping-pong; preserve overlapping world-space values, clear exposed cells, and avoid resampling blur or discontinuities. Camera movement must not move water disturbances. Implement a debug view of the domain boundary. For long-lived wakes leaving the grid, retain a coarse trailing patch or world-space wave/foam particles; otherwise explicitly label the finite simulated lifetime. Preserve history when a vessel stops or turns.

Inject smooth bounded pressure-like disturbances along the submerged bow, shoulders and stern, based on displacement, velocity relative to water, local immersion and acceleration. Use compact Gaussian-like footprints and volume-balanced positive/negative sources where appropriate to avoid unphysical mean height growth. Resample the swept hull path when boat movement exceeds a grid cell to prevent dotted trails; normalise total injected strength per distance/time. Add click impulses and floating object emitters. Support multiple source events by batched GPU buffers, gather or safe accumulation; avoid data races when multiple invocations write the same texel.

Compose `η_total = η_global + window * η_disturbance` for this **perturbation-only baseline**. Derive normals from both fields; account for the window derivative near boundaries. This is not a reproduction of [R4]. The baseline wave equation is nondispersive and cannot reproduce the full deep-water Kelvin wave spectrum. Do not ship it as the final physically plausible wake solver without implementing §7.2.

### 7.2 Dispersive wake / wave-particle upgrade

Use [R3], [R4], [R5], [R6], [R7] to choose and validate one advanced solver:

- Option A (recommended): local wave-packet/particle representation with frequency buckets. Emit packets from a moving hull pressure footprint; each stores world position, direction, k/ω, amplitude/energy, phase, envelope width and lifetime. Propagate the envelope with group velocity and oscillatory phase with the dispersion relation; directional spreading, damping, splitting/merging and energy normalisation must be explicit. Rasterise or gather packet kernels into local height/slope maps using GPU spatial bins and bounded capacity. Do not loop through every packet for every pixel.
- Option B: dispersive heightfield solver following Jeschke & Wojtan, including the paper's decomposition/correction scheme. A conventional shallow-water PDE alone has nondispersive speed sqrt(gd) and is insufficient. Implement and test the actual dispersion correction before claiming paper fidelity.
- Alternative first dispersive prototype: spectral local linear response with moving hull pressure forcing and a validated dispersion relation. Derive the forcing sign/normalisation from the governing equations; mitigate periodic wrap or use appropriate padded boundaries. Explain limitations and patch transitions.

A full implementation of [R4] is a **replacement** patch for the background, with common directional spectrum and boundary injection of compatible wave particles; its energy must not be added on top of an already present identical background. Implement either that replacement method (blend interfaces smoothly and match spectral statistics) or a separately derived perturbation-only approach. Document which one. Compare variance, spectral energy and slope across patch boundaries and ensure calm-sea/no-object tests do not create energy. Use the current corrected [R3] paper where applicable.

Validate wake formation for straight motion, acceleration, stopping, tight turns, reverse, wake crossing and two boats. Use Froude number `Fr = U / sqrt(g Lwaterline)` for test cases. The ideal steady deep-water Kelvin outer half-angle is about 19.47°, while the dominant visible wave angle can narrow at high Fr. Do not hardcode a universal V-angle. Measure angles and wavelengths from top-down debug captures; compare dispersion and qualitative trends against [R7]. A propeller foam trail is distinct from the wave system and should not be used to fake the wake geometry.

## 8. Boat physics and water coupling

Implement a 6-DOF dynamic Rapier rigid body (translation and rotation), using a simple convex hull or compound colliders, explicit mass and inertia consistent with collider configuration. Start with a 6 m powerboat, beam 2.2 m, approximate mass 1500 kg including payload, 16–32 hull samples. Use a clean procedural model that visually matches the sampled hull. A boat is not a kinematic object with decorative bobbing.

At each sample, transform its local point to world coordinates, sample the ocean at world X/Z, and compute immersion and water-relative velocity including angular velocity `v_point = v_cm + ω × r`. Approximate local displaced volume using a sample's assigned cross-sectional area times clamped immersion. Partition hull volume so sample volumes do not double-count. Apply buoyancy upward at each sample's world position:

```text
V_i = A_i clamp(η_world - y_i, 0, d_i_max)
F_b,i = ρ g V_i up
F_drag,i ≈ -0.5 ρ C_d A_projected |v_rel| v_rel
```

Use immersion-dependent areas and coefficients, separate longitudinal and lateral resistance, vertical damping for slamming stability, bounded forces and correct force-at-point API. Avoid negative damping and double gravity. Tune centre of mass, inertia and hydrostatic restoring forces so the boat floats at a plausible draft and rights itself. At rest, total displaced volume should approach mass/density (~1.46 m³ for 1500 kg). Check forces and torque in a flat-water test. Sample water velocity from the same spectrum or a documented approximation (surface time derivative alone is not the full horizontal fluid velocity).

Add thrust at the stern along propeller orientation, rudder/outboard steering authority dependent on relative water speed and thrust, throttle ramp, reverse, and speed-dependent resistance. Start with max thrust around 8–12 kN as a tuning parameter, not a claim about a specific boat. Add planing lift/trim only after displacement-hull mode is stable, clearly mark it as an empirical approximation. For advanced hull hydrodynamics, read [R3] and clip hull triangles against the sampled surface to estimate submerged volume/pressure and apply distributed forces.

Coupling: water drives boat forces; boat movement/immersion generates water pressure sources and foam. This is an approximate bidirectional visual simulation, not strict momentum-conserving CFD. Do not claim conservation unless demonstrated. Stationary boat should still respond to passing swell; throttle without movement can produce wash; engine-off drifting boat should not continuously generate powered propeller foam.

## 9. Foam, propeller churn, turbulence and spray

### 9.1 Persistent foam field

Use a GPU scalar foam-density field (0..1) tied to world space and a velocity/current field. Separate ambient whitecaps and vessel foam so sea-state changes do not erase existing wake foam. Suggested pass:

```text
F_advected(x) = sample(F_previous, x - u(x) dt)
F_next(x) = clamp(F_advected exp(-dt/τ) + dt source(x), 0, 1)
```

Semi-Lagrangian advection is acceptable initially; document numerical diffusion and use bounded higher-order corrections only if necessary. Velocity should include wind drift, approximate wave/current transport and local propeller flow, not just boat motion. Use persistent patch scrolling as in §7. Use different persistence for fine bubbles, dense churn and wave-crest foam; e.g. 4–20 seconds as tunable visual parameters. Foam persists after throttle release and gradually spreads/dissipates.

For whitecaps, derive the horizontal displacement Jacobian:

```text
J = (1 + ∂Dx/∂x)(1 + ∂Dz/∂z) - (∂Dx/∂z)(∂Dz/∂x)
compression = 1 - J
```

Inject foam when compression exceeds a calibrated threshold with smooth transitions and hysteresis. This is a breaking-likelihood proxy, not a simulation of overturning crests. Use [R8] to guide filtered coverage and distant foam appearance. Use procedural multiscale foam textures/noise only to modulate a physically driven density field, not to replace it. Avoid pure white emissive foam: lighting, scattering, wetness and roughness should affect the result.

### 9.2 Propeller wash

Generate a distinct rearward jet field from propeller position/orientation and throttle/load. Inject a dense bubble core and a widening turbulent plume with stochastic but seeded vortical flow. Use velocity advection and diffusion-like mixing; keep magnitude bounded. Add stern and hull foam from water-relative speed and immersion; bow foam from wave impact. At zero throttle, powered churn stops; existing churn remains. At reverse, direction changes. A turning boat leaves a curved trail at prior positions, not a texture rotating with the boat. Keep the visual turbulence model labelled as approximate, not resolved propeller cavitation.

### 9.3 Spray particles

GPU-resident particle pool (fixed capacity; initial 20k–100k). Emit at bow impact, hull sides, breaking crests and propeller spray when thresholds are met. Store position, velocity, lifetime, size, seed and type. Integrate gravity, wind and drag; detect water re-entry against sampled surface, retire particles and optionally inject bounded secondary ripples/foam. Use instanced sprites or suitable point billboards with size/opacity fade, sunlight and depth testing; avoid dense full-screen alpha overdraw. Cap spawn rate, recycle particles, avoid per-particle JS allocations. Fine mist may use lower-resolution rendering. Spray is not a volume-conserving liquid phase in MVP.

## 10. Photorealistic shading and environment

Build a custom TSL node material or verified Three.js material extension. Use linear-light calculations; sRGB for colour textures, linear data for simulation textures. Tone-map and convert output once (ACES or neutral filmic, calibrate exposure). Do not double-apply colour conversions.

### Surface optics

- Fresnel: water IOR approximately 1.333; `F0=((1.333-1)/(1.333+1))²≈0.0204`; Schlick `F=F0+(1-F0)(1-clamp(N·V,0,1))⁵` above water. Underwater uses reversed interface and total internal reflection; use appropriate exact or approximate dielectric equations.
- Direct sun: physically based GGX microfacet specular with roughness derived from unresolved slope variance and foam. Render extended sun disk/glitter without firefly aliasing. Avoid giant uniform reflection highlights.
- Reflection: initially procedural sky/HDR environment reflection, then scene reflections via validated planar reflection or screen-space reflection (with sky fallback for misses/occluded/offscreen rays). Planar reflections approximate a mean plane and cannot exactly represent choppy geometry. Do not claim ray tracing unless actually implemented.
- Refraction: render opaque scene colour/depth into a separate target; sample with refracted direction/normal, depth-aware rejection to avoid foreground leakage; never sample the same target currently being written. Use stable reconstruction of world/view depth for water thickness.
- Absorption: `T_rgb = exp(-σa_rgb * pathLengthM)` (Beer–Lambert), use different absorption/scattering presets for clear tropical water, open ocean and turbid coastal water. Depth is optical path length, not raw non-linear depth-buffer difference. Add volume in-scattering approximation and colour-dependent attenuation. Avoid flat blue surface colouring.
- Approximate light transmission into thin illuminated wave crests; distinguish a visual approximation from true volumetric scattering.
- Combine displaced normals, band-limited micro-ripples and foam roughness. Prevent high-frequency shimmer through mipmaps, normal/slope filtering and appropriate pixel footprint. Match geometric silhouette and shading; do not hide incorrect motion with excessive normal noise.

### Environment and camera

Use coherent procedural sky, sun position, horizon/aerial perspective and optional low-cost clouds. Sky reflection and direct lighting must agree. Daylight default should be natural; add dawn, sunset, overcast and storm presets. Smooth sea-state transitions by blending compatible spectral states over time instead of reseeding every frame. Add optional seafloor (clear shallow demo), underwater fog and caustics only after above-water quality is solid. Caustics can start as refracted-surface focusing approximation with filtering; label artistic patterns if used. Shoreline phase uses varying bathymetry, wet/dry boundaries and a shallow/dispersive solver; geometry mask alone is not a breaking-wave solution. [R6] and [R9] are useful here.

## 11. User experience

Full-viewport canvas, unobtrusive dark translucent HUD, readable controls, no unnecessary dashboard surrounding the scene. Use mouse/keyboard; optional touch/gamepad after core. Start in a beautiful playable daylight scene with visible boat and ocean, not a black canvas or debug view. Provide a loading overlay for pipeline/WASM warmup and actionable error messages.

| Input | Behaviour |
| --- | --- |
| W / S | Throttle / brake or reverse |
| A / D | Steer |
| Space | Return throttle to neutral |
| C | Cycle follow, orbit, free/top-down cameras |
| Mouse drag / wheel | Orbit / zoom when relevant |
| R | Reset boat and simulation (confirm in UI if destructive to presets) |
| P | Pause / resume |
| F | Toggle HUD |
| Left click in ripple mode | Inject world-space water disturbance |

Prevent controls from triggering when typing in UI. Handle blur and keyup to avoid stuck throttle. Smooth follow camera with independent damping and avoid clipping below the ocean unless underwater mode is selected. Display speed (knots or km/h), throttle, heading, wind, sea state and FPS. Provide sliders for wind, direction, fetch/peak period or Hs, choppiness, damping, foam lifetime, thrust, time of day, resolution and quality. Clearly distinguish physical parameters and artistic controls. Add a one-click calm-water test, rough sea preset, straight-run benchmark and S-turn benchmark. Persist settings locally with schema/version and safe defaults; reset is deterministic. No backend, login or external data necessary.

Debug modes: displacement, slope/normal, spectrum energy, Jacobian, local height/velocity, boundary weight, foam density, current vectors, buoyancy points/forces, packet counts, simulation time and stale sample age. Debug overlays must be optional and not distort benchmark timings.

## 12. Performance and resource management

Target machine: desktop Chromium-class browser with WebGPU and an RTX 3080-class GPU. Initial target 2560×1440 at 60 FPS; 4K stretch. These are goals, not measured claims. Default internal resolution can be 0.8–1.0 and capped devicePixelRatio; render UI at native CSS resolution. CPU and GPU execute partly in parallel, so report their timings separately.

| GPU subsystem | Initial 60 FPS budget |
| --- | ---: |
| FFT and field generation | 2.5 ms |
| Local wakes / water interaction | 2.0 ms |
| Foam and spray | 1.5 ms |
| Water shading | 3.0 ms |
| Reflection and refraction | 2.0 ms |
| Opaque scene and atmosphere | 3.0 ms |
| Post-processing | 1.0 ms |
| Headroom | 1.67 ms |
| **Total** | **16.67 ms** |

| Quality | FFT per cascade | Local grid | Max spray | Reflection |
| --- | ---: | ---: | ---: | --- |
| Low | 128² | 128² | 5k | Sky only |
| Medium | 256² | 256² | 20k | Sky + optional reduced scene |
| High | 256² | 512² | 100k | Half-resolution hybrid |
| Ultra | 512² | 1024² | 250k | Higher-resolution hybrid |

Choose actual caps from adapter limits and profiling. Prefer High on capable desktop, Medium on uncertain hardware. Track all resource memory (dimensions × format bytes × layers × ping-pong × mip overhead), dispatch counts, draw calls, particle counts, FPS, p50/p95/p99 frame time, CPU simulation time and GPU timestamp timings if supported. If unsupported, show unavailable rather than mislabel CPU submit time as GPU time. Warm up shaders before capturing benchmark data. Avoid `queue.onSubmittedWorkDone()` or full buffer mapping each frame.

Optimise after profiling: reuse GPU pipelines, textures, bind groups and typed arrays; avoid per-frame allocation; fuse compatible passes; pack FFT fields; coalesce memory; use workgroup shared memory when safe; precompute twiddles and static spectrum terms; GPU instancing; frustum culling; lower resolution for fog/reflections/particles; avoid transparent overdraw. Dispatch only active domains. Handle disposal of every texture, buffer, material, geometry, event listener and worker. Repeated quality changes/reset must not leak resources.

Adaptive quality: use smoothed frame-time measurements, hysteresis, minimum dwell period (e.g. 3–5 s) and safe transitions. Reduce reflection/post resolution and render scale first when GPU shading is expensive; reduce particle counts and solver resolution only with explicit stability and continuity handling. Do not reduce fixed physics timestep precision simply to make FPS appear higher. Maintain a locked quality mode for reproducible tests.

## 13. Validation and acceptance criteria

Numerical tests are mandatory. Visual appearance alone is not sufficient. Tolerances below are suggested initial engineering gates; document rationale and adjust only with evidence. Preserve original failing cases when changing thresholds.

| Test | Acceptance target |
| --- | --- |
| FFT oracle | GPU IFFT agrees with CPU DFT/FFT at small N; relative RMS error <= 1e-4 for f32 where appropriate; absolute tolerance near zero |
| Real-valued surface | Hermitian symmetry and imaginary residual near numerical precision |
| Spectral variance | Ensemble Hs within 10–15% of target after normalisation, with seed count and sampling window recorded |
| Dispersion | Single-mode phase/group behaviour matches analytic prediction; advanced solver target <5% phase-speed error across resolved test band |
| Flat sea | Zero/near-zero wind and zero disturbance produce stable flat surface; no NaNs or drift |
| Impulse propagation | Wave expands outward; measured propagation matches selected baseline solver; no wrap from opposite boundary |
| Superposition | Linear solver agrees with sum of separate impulses within numerical tolerance |
| Stability | 10-minute stress scenario with maximum supported settings: no NaN/Inf, runaway amplitudes or device errors |
| Patch boundary | No obvious seam, height/normal jumps or energy double-counting; test stationary and scrolling domains |
| Buoyancy | 1500 kg boat settles near 1.46 m³ displaced volume (within 10% after settling); stable roll/pitch and recovery |
| Boat controls | Acceleration, braking, steering and reverse respond smoothly; no direct visual-only bobbing |
| Wake persistence | After stopping, previous wake remains and decays; after S-turn, old wake stays at prior world positions |
| Wake geometry | Advanced solver shows divergent/transverse behaviour where appropriate and speed-dependent dominant angle; compare with [R7] |
| Propeller wash | Depends on thrust/immersion; decays after release; separate from geometric wave field |
| Two-way response | Passing wave alters hull forces and moving hull perturbs water; test independently |
| Foam | Bounded [0,1], advects with current, fades after source removal, not attached to boat |
| Performance | Record 60 s warmed run at fixed quality, resolution, GPU/browser; initial desktop goal median <=16.67 ms, p95 <=20 ms; report misses |
| Lifecycle | Resize, pause, reset, quality change, device-loss fallback and unsupported browser handled without uncaught errors |
| Build | Clean `npm ci`, typecheck, unit tests, production build; browser tests where supported |

### Deterministic benchmark scenarios

1. Calm ocean: stationary camera and then orbit, no boat motion; verify reflections and surface detail.
2. Straight speed run: fixed seed, accelerate 0→target speed over 10 s, hold 20 s, stop 10 s; top-down and follow cameras.
3. S-turn: fixed throttle and alternating steering; inspect world-space persistence.
4. Cross-wake: two boats or impulse sources cross; verify interaction and no destructive patch seams.
5. Rough ocean: wind/storm preset, boat moving against and across swell; inspect buoyancy, spray and foam.
6. Long travel: cross clipmap and local grid boundaries, force origin rebase, check phase and history continuity.
7. Shallow coast/underwater (advanced only): approach shoreline; verify depth optics and solver behaviour.

Record seed, simulation dt, duration, hardware, browser/version, resolution, quality, FPS distribution, GPU timings if available, screenshot paths and known limitations in `docs/validation.md` and `docs/performance.md`. Keep screenshots of calm, moderate, storm, straight wake, turn wake and stopped wake. A screenshot or test that was not actually produced must be marked pending. Browser tests should fail clearly on shader errors; in a headless software renderer, do not treat performance as representative hardware evidence. Do not auto-pass GPU tests silently if no adapter exists; report skipped with reason.

## 14. Extensibility, testing and engineering hygiene

Expose a small reusable engine API for registering bodies, sea states and disturbances. Separate input, simulation, rendering and diagnostics. Use deterministic test fixtures and seeded particle randomness. Validate settings at boundaries; clamp unsafe ranges with explanation. Avoid global unhandled promises. Log structured errors. Keep imports and shader code documented with units and reference IDs. Prefer minimal packages; no external runtime CDNs, tracking or telemetry. Add licences/attribution for all borrowed assets or adapted code. Research papers are not blanket licences for their source code. Check project licences before copying; use independent implementations where unclear.

## 15. Implementation sequence and milestone gates

| Milestone | Implement | Gate before advancing |
| --- | --- | --- |
| 0: Foundation | Vite, renderer init, capabilities, clock, scene, sky, controls, tests | Browser scene loads or clear capability error; build passes |
| 1: Spectral ocean | CPU DFT/FFT, GPU IFFT, spectrum, cascades, displacement/normals, clipmap | FFT test, Hs test, visible multi-scale waves, no obvious tiling/cracks |
| 2: Vessel | Boat mesh, Rapier, fixed steps, hull sampling, thrust/drag, camera | Flat-water equilibrium, playable steering, natural pitch/roll |
| 3: Interaction | Local wave grid, impulses, moving hull sources, patch scrolling, wake feedback | Stable propagation, stop/S-turn persistence, true geometric disturbance |
| 4: Whitewater & MVP finish | Persistent foam, churn, spray, water optics, HUD, presets | Polished playable demo, all MVP acceptance tests, measured baseline |
| 5: Dispersive wakes | Wave particles or validated dispersive solver, spectrum coupling | Dispersion/angle/seam tests, multi-boat/cross-wake scenarios |
| 6: Advanced water | Refraction, scene reflection, underwater, depth, coast, hull refinement | Depth and transition tests, no feedback artifacts, documented approximations |
| 7: Optimise & package | Adaptive quality, profiling, regression tests, docs, deployment | Reproducible clean build, evidence report, final limitations |

Do not postpone optical quality entirely until milestone 6; implement coherent sky/Fresnel/sun from milestone 1 and refine progressively. Each milestone ends with an actual runnable build, a concise change log and test evidence. If a solver is replaced, keep its reference tests and a controlled comparison where feasible. Prioritise milestones 0–4 before ambitious shoreline or neural experiments.

## 16. Deliverables and definition of done

- Source code in repository, pinned dependencies and lockfile, working `npm run dev` / `npm run build`.
- README with installation, compatibility, controls, presets, architecture diagram, test and benchmark commands, known limitations and research attribution.
- `docs/research.md`: references linked to exact modules, equations and paper sections; reproduction vs approximation vs inspiration clearly identified.
- `docs/architecture.md`: data ownership, shader/compute pass dependency graph, coordinate conventions and resource lifecycles.
- `docs/validation.md` and `docs/performance.md`: actual test results and screenshots or explicit unavailable/skipped status.
- `docs/implementation-status.md`: status per milestone and acceptance criterion. MVP completion must not be presented as full advanced completion.
- Browser demo with controllable boat and dynamic, persistent water response; no placeholder controls or fake numerical metrics.

When reporting back, include files changed, run commands, tests actually executed, performance actually measured, blockers, current fidelity/limitations, and the next milestone. No unsupported claims of photorealism, 60 FPS, exact paper reproduction, or RAGE equivalence.

## 17. Research and technical references

Core links checked on 26 November 2026 against public search results and accessible source descriptions; this brief is a synthesis, not a full reproduction review of every paper. The coding agent must read full methods, check corrections, and verify any newer versions before implementing. Do not invent section numbers, formulas or benchmarks. Respect source licences.

### Primary research

| ID | Reference | Implementation relevance |
| --- | --- | --- |
| R1 | Jerry Tessendorf, *Simulating Ocean Water*, foundational course notes. [Author-hosted notes (2004 PDF)](https://jtessen.people.clemson.edu/reports/papers_files/coursenotes2004.pdf) · [Author's report index](https://jtessen.people.clemson.edu/reports/index.html) | Spectral evolution, FFT, horizontal displacement, normals, wave statistics. |
| R2 | Christopher J. Horvath, *Empirical Directional Wave Spectra for Computer Graphics*, DigiPro 2015. [SIGGRAPH proceedings index](https://www.siggraph.org/sites/default/files/open-access-digipro-2015.html) | Directional empirical spectra, finite-depth TMA and spreading. Consult full paper for actual formulas. |
| R3 | *Arc Blanc: a real time ocean simulation framework*, JCGT 14(1), 2025. [Journal PDF](https://jcgt.org/published/0014/01/05/paper.pdf) · [arXiv:2503.03326](https://arxiv.org/abs/2503.03326) | Overall ocean and hull interaction architecture. Prefer the latest journal revision; a 2026 correction to derivative equations on p. 79 has been reported. Verify the correction directly. |
| R4 | Xue, Ren, Hong, Ni, Xiao & Dong, *Real-Time Interactive Hybrid Ocean: Spectrum-Consistent Wave Particle-FFT Coupling*, 2025 preprint. [arXiv:2511.02852](https://arxiv.org/abs/2511.02852) | Global FFT with local replacement patches, shared spectrum, boundary particle injection, frequency buckets. Preprint status; independently validate. |
| R5 | Cem Yuksel et al., *Wave Particles*, SIGGRAPH 2007. [Author project page and demonstrations](https://www.cemyuksel.com/research/waveparticles/) | Interactive surface waves, local disturbances and object coupling. |
| R6 | Stefan Jeschke & Chris Wojtan, *Generalizing Shallow Water Simulations with Dispersive Surface Waves*, 2023. [NVIDIA research project](https://research.nvidia.com/labs/prl/shallow-water-simulation/) · [Publication](https://research.nvidia.com/publication/2023-08_generalizing-shallow-water-simulations-dispersive-surface-waves) | Dispersive heightfield and shallow/deep wave interaction; does not directly solve all breaking effects. |
| R7 | Marc Rabaud & Frédéric Moisy, *Ship Wakes: Kelvin or Mach Angle?*, Physical Review Letters 110, 214503 (2013). [DOI](https://doi.org/10.1103/PhysRevLett.110.214503) · [arXiv](https://arxiv.org/abs/1304.2653) | Froude scaling, distinction between theoretical outer wake and dominant visible angle. |
| R8 | Jonathan Dupuy & Eric Bruneton, *Real-time Animation and Rendering of Ocean Whitecaps*, 2012. [Author repository](https://github.com/jdupuy/whitecaps) · [Bibliographic record](https://dblp.org/rec/conf/siggrapha/DupuyB12.html) | Jacobian/whitecap coverage and filtering. Inspect accompanying paper and licence before adapting. |
| R9 | *Dynamic Wave Trains: A Procedural Approach to Spatially Varying Ocean Synthesis*, Computer Graphics Forum, 2026. [DOI](https://doi.org/10.1111/cgf.70495) · [Publisher](https://onlinelibrary.wiley.com/doi/10.1111/cgf.70495) | Recent procedural spatial wave control, depth-dependent reflection/refraction/diffraction, local wind and foam/spray. Compare with FFT rather than blindly mixing methods. |
| R10 | GPU Gems, chapter 1, *Effective Water Simulation from Physical Models*. [NVIDIA](https://developer.nvidia.com/gpugems/gpugems/part-i-natural-effects/chapter-1-effective-water-simulation-physical-models) | Gerstner prototype, analytical normals and surface rendering; fallback/reference, not the final FFT method. |

### Official engineering documentation

- Three.js [WebGPU renderer guide](https://threejs.org/manual/pages/webgpurenderer), [TSL reference](https://threejs.org/docs/pages/TSL.html), [StorageTexture](https://threejs.org/docs/pages/StorageTexture.html), [examples](https://threejs.org/examples/) (search for ocean, compute texture, storage buffer, particles). Match examples to pinned release.
- [WebGPU specification](https://gpuweb.github.io/gpuweb/), [WGSL specification](https://gpuweb.github.io/gpuweb/wgsl/), [MDN WebGPU overview](https://developer.mozilla.org/en-US/docs/Web/API/WebGPU_API), [GPU capability entry point](https://developer.mozilla.org/en-US/docs/Web/API/GPU).
- Rapier [JavaScript getting started](https://rapier.rs/docs/user_guides/javascript/getting_started_js/), [3D RigidBody API](https://www.rapier.rs/javascript3d/classes/RigidBody.html), [forces and impulses guide](https://rapier.rs/docs/user_guides/javascript/rigid_body_forces_and_impulses/). Verify examples are 3D, not 2D.
- [Vite](https://vite.dev/guide/), [Vitest](https://vitest.dev/guide/), [Playwright](https://playwright.dev/docs/intro).

### Existing browser implementations to inspect (not mandatory dependencies)

- [Poseidon](https://github.com/owenyuwono/poseidon): Three.js WebGPU/TSL FFT ocean and optics; inspect cascade and shading structure.
- [WebGPU Ocean](https://github.com/iodiot/webgpu-ocean): multi-cascade GPU FFT and whitecaps in TSL; inspect resource layouts, dispatches, mipmaps and shader code.
- [Three.js official examples](https://threejs.org/examples/): prioritise release-matched patterns over third-party snippets.

The third-party projects were identified from public descriptions; they have not been executed or benchmarked for this brief. Check current code, licences and dependency versions before adapting. Do not clone an entire demo as a substitute for implementing the required interactions.

### Future research backlog (optional)

Explore local 3D FLIP/PBF or MPM for short-lived breaking waves and hull splashes, data-driven turbulence closures, neural residual approximations of validated high-resolution simulations, more accurate hull pressure and shallow-water wet/dry fronts. Search recent SIGGRAPH/SIGGRAPH Asia, Eurographics, SCA, JCGT and arXiv publications; prefer reproducible papers and code. Establish a conventional solver baseline and error/performance comparisons before adding machine learning. No neural inference is required for the product.

## 18. Cursor kickoff prompt

Paste the following into Cursor Agent with this file attached or referenced using `@OceanLab-Cursor-Implementation-Spec.md`:

> Read the entire OceanLab implementation specification. You are responsible for implementing this research-driven real-time ocean engine in the current repository. Inspect the workspace and verify the installed/current Three.js WebGPU/TSL APIs and primary research references. Follow the milestone gates, numerical validation, and performance constraints. Start coding immediately after a concise repository assessment. Build the actual runnable application, not a static design or plan. Prioritise a genuine spectral GPU FFT ocean, a controllable physics-driven boat, world-space persistent interactive wakes, propeller wash, foam and spray, and realistic water optics. Implement a simple validated interaction solver first, then upgrade to dispersive wake simulation and spectral coupling as specified. Run tests and build after each milestone, capture real browser evidence where possible, and maintain the implementation status and research notes. If a capability or research detail cannot be verified, record the limitation rather than inventing an API or claiming success. Keep working through the milestones as far as possible in the current session, without breaking the runnable project. Report completed and incomplete work accurately, with run commands and test evidence.

For subsequent sessions:

> Read @OceanLab-Cursor-Implementation-Spec.md and @docs/implementation-status.md. Inspect the current code, run the existing tests, identify the earliest incomplete milestone or failing acceptance criterion, and implement the next vertical slice. Preserve verified functionality, update research/status docs, and provide evidence from actual commands. Do not repeat completed work or substitute cosmetic effects for the required numerical solver.

---

**Guiding principle:** Build water that behaves plausibly first, then make its behaviour beautiful. Use the GPU to keep the global ocean affordable and concentrate interactive computation where water and objects actually meet.
