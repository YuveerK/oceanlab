# Architecture

## Coordinate conventions

| Quantity | Convention |
| --- | --- |
| World axes | Y-up, right-handed; +X east, +Z south-ish in the boat’s spawn frame |
| Units | SI metres, seconds, kg, Newtons |
| Ocean origin | Floating origin rebased in `ORIGIN_QUANTUM` steps when the boat drifts far from (0,0); cascades/wake/foam/spray register `rebaseHooks` |
| Wake / foam UV | World-anchored: cell centres at `(i+½)dx`; sample with `xz / L` and Repeat wrapping |
| Boat local | Outboard at stern (−X), bow +X; hull bottom analytic `hullBottomLocal` / TSL `hullBottomY` |

## Data ownership

```
App
 ├─ FixedClock (1/60 s fixed step, α for render)
 ├─ WaveCascades          → displacement / slope / foam cascade StorageTextures
 ├─ OceanSurface + CDLOD  → mesh patches, OceanMaterial
 ├─ Environment (Sky)     → procedural sky + PMREM env map
 ├─ CameraRig             → follow / orbit / top / free
 ├─ WakeSystem
 │    ├─ WakeSolver       → wakeTexture (η,ηx,ηz,ηt), flowTexture (ux,uz,head,0)
 │    └─ FoamSolver       → foamTexture (foam, churn, jetx, jetz)
 ├─ BoatSystem
 │    ├─ BoatPhysics + Rapier
 │    └─ GpuWaterQuery    → async readback of η, slopes, head, wake velocity
 ├─ SprayDriver → SpraySystem (GPU particle pool)
 ├─ BenchmarkRunner
 └─ Hud / lil-gui Settings
```

Simulation systems register on `stepHooks` (fixed dt), `frameHooks` (per display frame), `resetHooks`, `rebaseHooks`. Rendering samples the latest GPU textures; physics uses an aged GPU query with documented latency in the HUD.

### Hull/water sampling contract

The ocean's horizontal choppy displacement is inverted before sampling the background sea.
Wake displacement, wake normals, and vessel foam are evaluated at the resulting **world**
position in both the renderer and the physics query. They do not travel sideways with the
background sea's parametric grid. Spray uses the same inverse mapping when testing re-entry.

Each query returns height, two world-space slopes, the height rate at a fixed world position,
two horizontal orbital velocities, wake height, and vertical orbital velocity. Height prediction
uses the height rate; hydrodynamic drag uses orbital velocity. For background displacement
`X = q + lambda D(q,t)`, the height rate is `eta_t - lambda dot(grad_world eta, D_t)`.
The existing own-pressure compensation remains an approximation: hull queries add back the
static pressure head so the boat does not sink into its own pressure patch. It is not rendered
as additional water height, and its derivatives are not included in the first-order predictor.

**Self-field mask.** The wake pressure patch is a wake *generator*; the hull's own flow is already
in its planing-pressure model. Above ~2 m/s the query fades the wake/flow/detail coupling inside the
hull footprint (+ margin), because the static add-back over-corrects at speed (the free surface
cannot form the static depression under a fast patch) and the speed-dependent Kelvin sources acted
back on the hull. Measured in calm water at 34 kn: pitch −11°, wet 8.5 m² coupled vs 1.1°, 2.8 m²
masked. At rest the add-back is unchanged. Limitation: at planing speed the hull does not feel old
wake directly beneath itself.

**Hull-scale wave filter** (`BoatPhysics.smoothWater`). At planing speed (≥ ~10 m/s, blended from
3 m/s) heights and water velocities at the hull vertices are replaced by a least-squares plane fit
plus 10 % / 5 % of the residual. A planing hull rides ~0.1 m deep; raw per-vertex samples let every
wave shorter than the hull dewet panels and swing the orbital vertical velocity past U·trim, so the
quasi-static panel model hopped clear of the water (gentle sea, 35 kn: 7 % of steps airborne → 0 %,
`tests/unit/boat.test.ts`). The fitted plane (`waterPlane`) also feeds the wake solver's hull
footprint and the foam/spray sources, replacing a single sea sample at the boat centre that often
lay below the hull in a 1 m sea and zeroed the hull load (no wake, no foam).

Readbacks older than 250 ms, invalid values, or a hull moving more than 1.5 m from its query
positions trigger CPU sampling for the entire hull. Reset/sea changes invalidate both cached
and pending results by generation. CPU and GPU choppiness settings are synchronized.

Hull panels carry interpolated water velocity through waterline clipping. Drag is evaluated
at each submerged centroid using water-relative tangential speed. Rapier advances by exactly
the requested step divided by the substep count; gravity remains a Rapier force only.
Propeller thrust scales with the submerged circular disk area, becoming zero when fully dry.

### Wake relief and spray appearance

**Sawtooth facets on the wake arms (fixed).** Two causes, both in `OceanMaterial`: (1) sub-metre
near-field detail (bow-wave crest, prop wash, turbulence) displaced vertices on coarse 1–2 m CDLOD
patches, so the crest was drawn as triangle teeth; that detail now displaces only vertices with
spacing ≲ 0.25–0.7 m and reaches coarser patches through the per-pixel normals; (2) the crest
transmission term divided the per-vertex total height by the background sea's height scale, which
is ~0 in calm water, so it saturated and painted mesh triangles as light-blue bands; it now uses
the per-vertex sea height plus the per-pixel local wake height on a fixed 0.4 m scale.

**Track coordinates** (`BowWave.trackFrame`): the near-field bow wave and prop-wash relief are laid
out along the boat's recorded path — 24 world points spaced 1.5 m (`WakeSystem.updateTrack`, rebased
with the floating origin), entry 0 always the current position — using the nearest polyline segment.
Once drawn, a piece of the pattern stays where the boat actually went. The earlier version used a
turning circle from the instantaneous heading and smoothed yaw rate; in a moderate sea the hull's
±0.05 rad/s yaw oscillation pivoted the whole pattern and swung the arms 1–2 m side to side 30 m
back. The search runs once per pixel (`trackAt` reuses it for finite-difference normals and time
offsets; exact within a segment). Measured cost ≈ 1 ms/frame at 1600×900 (13.8 → 14.9 ms). Vessel-foam lace is now
fragment noise plus thin ridged filaments stretched along the wake track (the Worley cell network
read as cracked glaze). Sea preset `photo`: 5 m/s breeze, 0.25 m swell, open-ocean optics.

The hull pressure footprint is anti-aliased: each wake cell averages `HULL_SS`² (3×3) sub-samples
of the hull bottom, and the head tapers to zero over the last 0.7 m before the transom (pressure is
atmospheric where the flow leaves the stern). With one sample per cell the square transom snapped
from cell to cell, pulsing the load ±10 % at U/dx (≈ 20 Hz at 20 kn) and radiating a regular
"washboard" of ripples down the wake. The CPU load-normalisation mirror (`footprintVolume`) uses
the same sub-samples and taper.

The moving pressure sources use the boat's forward/starboard rotation columns, so shoulder
waves stay aligned in turns. Bow/stern sources and shoulder lobes produce the resolved wake;
`WakeDetail.ts` adds a bounded, evolving sub-grid height field driven by persistent churn and
churn. Rendering, hull queries (including slopes and temporal velocity), and spray re-entry
share this detail. Its amplitudes (a few centimetres of boils and chop) are artistic
approximations sized to what a small planing hull leaves behind, not metre-scale swell.
Foam gathers on rising steep wake crests, and small curl-noise eddies erode the propeller core's
edges without displacing the whole trail.

Wake strength: the hull-load normalisation cap is 30 (was 8). At planing speed most of the weight is
carried by dynamic lift over a shallow footprint, so load/footprint ≈ 10–20; the old cap starved the
wake of about half the boat's load. High wake crests (η ≳ 6 cm) also seed persistent foam in the
foam solver, leaving the streaky lace seen between the arms behind real planing boats.

Near-field bow wave (`src/wake/BowWave.ts`, empirical): the solver's 0.5 m cells cannot form the
steep crest that climbs the hull and peels off it, so a steady boat-frame pattern adds water piled at
the bow stagnation line, a crest from the bow contact station diverging at ≈ 19° (displacement)
narrowing to ≈ 11° (planing), an inner trough, and decay over ~25 m into the solver's arms.
Amplitude ≈ 0.26 m at planing (`WakeSolver.uBowWave`). The pattern is laid out in track coordinates (arc length along
the turning circle from the smoothed heading rate `uTurnRate`, and offset across it), so in a turn
the arms bend with the track instead of swinging rigidly with the hull; the outer arm grows (+55 %)
and the inner arm weakens (−45 %) in hard turns. The two arms are summed as separate smooth
profiles; mirroring one profile with |z| folded the inner troughs along the centreline and the
crease rendered as a thin straight line trailing the stern. It is part of the rendered surface and
normals, adds crest whitewater in the shader, and seeds persistent foam in the foam solver; hull
queries see it only through the self-field mask (i.e. not under the hull at speed). Hull load is
smoothed over 0.6 s so riding over waves does not stamp pulses into the trail.

Transom-corner spray (`SprayDriver`): the flow separating from the chines at the transom throws an
outward/upward sheet into the quarter waves; emitted along the aft 0.8 m of each chine at planing
speed. The spray pool is 65 536 particles (bow + quarter + rooster tail exceed 32 768 at ~1 s life,
and the ring allocator would overwrite live spray).

The diverging "V" arms get instantaneous crest whitewater in the shader: from the live wake
height and slope (crest ridges: η above ~4 cm and locally flat), so it rides the resolved arms,
follows turns and fades as they decay, rather than being deposited into the persistent foam
field (which would fill the inside of the V).

Vessel foam has its own appearance model in `OceanMaterial.ts` (ambient whitecaps keep theirs).
Combined density (surface foam + 1.5 × churn) acts as an age proxy: fresh churn is near-solid
white, and as density decays the coverage threshold rises, so foam erodes into patches, streaks
and finally lace. Streaks are stretched along the wake track, taken as perpendicular to the foam
density gradient and blended over four fixed world orientations by (t·a)², so the pattern never
rotates with the boat. Lace is warped Worley F2−F1 edges with varying width and broken segments;
sub-pixel detail fades with the pixel footprint. The aeration tint (bubble backscatter) is limited
to the actively churning core. The prop-wash foam source is smoothed over 0.7 s so brief
ventilation or porpoising does not chop the trail into separate blobs.

Spray births are swept over each emitter's movement during a fixed step. Short, low bow sheets
contain fine elongated droplets and softer mist clusters. Particles store physical radii
separately from display size; drag uses the physical radius with a stable decay update.
Velocity alignment, birth/death fades, and a near-camera fade prevent round bead-like sprites.
The spray remains a visual particle model and does not transfer momentum back into the water.

The engine's near-field aerated wash has its own thrust-scaled displacement profile: a shallow
transom hollow and a single low mound where the wash resurfaces (≤ 0.14 m), with no periodic
crest train, behind the steered propeller axis. This empirical
profile supplements the linear far-wake solution. It fades with throttle, is sampled by hull
queries and spray collision, and includes source motion when predicting its temporal derivative.
Unresolved turbulence is suppressed over the hull's coarse panels and grows in the trailing wake.
Spray births snap to GPU-sampled water height, preventing one side from being born submerged.
Dense droplets retain their outward momentum; the wind approximation uses 35% of U10 near the
surface, so full wind speed at 10 m does not immediately carry both sheets to the same side.

## Frame pipeline

1. **Input** — keyboard/mouse; optional scripted lever/steer (benchmarks, `runCommand`).
2. **Fixed steps** (`1/60 s`): boat forces → Rapier → wake prepare/FFT/spectral/assemble (or baseline substeps) → foam advection/sources → spray emit/integrate.
3. **Cascades** — spectrum phase at `renderTime`, GPU IFFT of 3× displacement/Jacobian fields.
4. **Queries** — water query compute dispatch; previous readback applied to hydrostatics.
5. **Origin rebase** if needed.
6. **Camera / sky / ocean morph** update.
7. **Render** — WebGPURenderer (optional timestamp queries when `?gputime` or `?bench`).
8. **HUD / benchmark stats**.

## Compute / shader dependency graph

```
Spectrum h0 (CPU, seeded)
        │
        ▼
WaveCascades IFFT ──► cascade textures ──┐
                                         ├─► OceanMaterial (vertex displace + shade)
WakeSolver:                              │
  prepare (hull head + impulses + sponge)│
  → fwd FFT → spectral step → inv FFT    │
  → assemble ──► wakeTexture, flowTexture┤
                                         │
FoamSolver ← wake + boat + wind ──► foamTexture
                                         │
GpuWaterQuery ← cascades + wake/flow ──► CPU readback → BoatPhysics
SpraySystem ← emitters + cascades + wake → sprite particles
```

## Resource lifecycles

- **StorageTextures** (HalfFloat, Linear, Repeat): wake, flow, foam ping-pong, cascade fields — created at solver construction, `dispose()` on teardown.
- **uniformArray** impulse / spray emitter slots: CPU writes values; TSL reads via `.element(k)`.
- **Rapier world**: created with the boat; reset clears velocities/pose and wake/foam/spray.
- **PMREM**: rebuilt when sky preset / sun changes.

## Modes and quality

- Wake mode: `spectral` (default) or `baseline` (`wakemode:` / GUI).
- `uWakeCoupling` disables boat←wake forces for A/B tests (`wake:0`).
- Render quality preset adjusts CDLOD / pixel ratio (see Settings); adaptive quality (M7) is not yet automatic.

## Photorealism overhaul additions (2026-11)

### Nested near-field wake (`src/wake/NearWake.ts`)

A second `WakeSolver` (256² cells, 32 m, dx = 0.125 m, pressure filter 0.15 m, one hull sample per
cell) follows the hull, trailing it by up to 5 m. Each step it receives exactly the far solver's
forcing (pose, plane, load gain, wave-making, impulses). Consumers blend
`f = mix(f_far·w_far, f_near, w_near)` with `w_near = 1 − smoothstep(0.42, 0.72, r_near)`, which
reaches zero well inside the near domain's absorbing sponge, so no grid edge is visible
(debug view `grids`). Both layers are world-anchored rings, so rebasing and recentring never move
existing wake. Rendering, foam and spray use both layers. **Hull water queries use the far field
only:** with the near layer in the query, the idle boat's own resolved short waves fed back into the
1/120 s rigid-body step and grew into a heave/pitch oscillation within ~8 s. Measured cost
(1600×900, GPU timestamps): ≈ 1–2 ms GPU compute, ≈ 2–3 ms frame time. A 512²/64 m version cost
≈ 11 ms and was rejected. Disabled on the `low` quality preset.

The breaking thresholds (crest slope 0.28–0.5, crest height 0.1–0.25 m) were raised for the fine
grid: at 0.125 m cells the resolved slopes are ~2× those on the 0.5 m grid, and the old thresholds
painted the whole near wake white.

### Foam second state (`FoamSolver`)

A second ping-pong state, advected with the same velocity as the foam, holds:

| Channel | Meaning | Update |
| --- | --- | --- |
| x | foam age (s) | mass-weighted: `age' = (age + dt)·F_old/F_new`, so fresh foam enters at age 0 |
| y | turbulence intensity k (0..1) | produced by churn and breaking, e-folding 1.5 s; drives curl-noise eddy speed ∝ √k |
| z | subsurface air (0..1) | entrained by churn and breaking, lost to bubble rise/dissolution in 3.5 s |
| w | breaking intensity | per-step proxy: resolved crest slope/height + bow-wave crest |

It is exposed as `fieldTexture`. The ocean shader uses air for bubble backscatter (milky aerated
water) and age to raise the erosion threshold and lace amount (old foam fragments further). Spray
droplets landing on the water write into a deposit buffer (no atomics; one value per cell wins),
which the next foam step turns into a source and clears.

### Water body and optics

Body reflectance adds the sea floor through the two-way optical path:
`R = R∞ + (A − R∞)·exp(−K·H·(1 + 1/μ_v))`, with K ≈ a + b_b, H the water depth and μ_v the
refracted view cosine. At the default 500 m depth the floor term vanishes. Optical presets:
deep blue ocean, clear tropical, turbid coastal, and dark coastal (CDOM-dominated).

### Hull water-exclusion

The ocean fragment shader discards fragments inside the analytic hull outline and more than 3 cm
above its bottom, using the rendered (interpolated) boat pose. Water therefore never shows inside
the cockpit or through a low freeboard, with no dark outline. It uses the analytic hydrodynamic hull,
so a GLTF model with a different hull form is masked by the analytic shape.

### Optional GLTF hull

`?boat=<url>[&boatYaw=deg]` loads a GLTF/GLB model, rotated so the bow is +X, scaled to the 6.0 m
hydrodynamic length, centred, keel at y = 0, and it replaces the procedural visual. Physics, wake
forcing and the mask keep the analytic hull. Tested with `tests/fixtures/testbox.gltf` (a 4×1×2 m
off-centre box, refitted to x ∈ [−3, 3], keel 0). No model ships with the repository.

### Water-query position prediction

GPU water queries are submitted at the hull points predicted `queryLead` seconds ahead
(v + ω×r, with `queryLead` the smoothed observed result age). Before this, at 35 kn the hull moved
≈ 1.3 m during a readback, every result failed the provider's 1.5 m distance check, and physics
silently fell back to the CPU spectral sampler, costing ≈ 80–100 ms per frame in a wind sea.
`maxAge` was raised to 0.4 s (results are extrapolated in time with ∂η/∂t).

### Yaw damping

`BoatConfig.yawDamping` (9000 N·m·s × wetted fraction) is an empirical linear yaw damping
(added-mass and cross-flow N_r) that the quadratic panel pressure lacks at low speed. Without it,
hard-over S-turns spun the hull at > 2 rad/s and stopped it (3 kn at the end of the S-turn);
with it the boat holds ≈ 21–24 kn through the S-turn.

### Quality presets and instrumentation

| Preset | Pixel ratio (≤ device) | Near-field wake | Spray rate |
| --- | --- | --- | --- |
| low | 0.75 | off | 0.5 |
| medium | 1.0 | on | 0.75 |
| high | 1.5 | on | 1 |
| ultra (4K) | 2.0 | on | 1 |

Adaptive quality (GUI toggle, `autoquality:1`) steps down after 3 s above 18 ms/frame and up after
8 s below 11 ms. The HUD shows the preset and an estimate of the simulation's own GPU buffer/texture
memory (a floor: excludes the mesh, PMREM, swap chain and driver overhead). `?noaa` disables MSAA.

### Debug views (Rendering → Debug view)

shaded, normals, jacobian, foam density, height (total), wake η, wake window, ambient height
(background sea only), surface velocity (∇φ), wave pressure (P/ρg), breaking intensity (solver
red / shader crest green), foam age, turbulence, bubbles (subsurface air), grids (far window, near
layer, foam window, far-wake cell lines). Existing HUD: GPU timestamps (`?gputime`), CPU time,
water-query age/readback. Not added: buoyancy-force vectors, thrust vector and query-location
overlays (they need a line/point overlay pass, which doesn't exist yet).

### Controls, gearbox and propeller wash (2026-11)

`Propulsion` now models a dog-clutch outboard gearbox: the lever (−1…1) selects F/N/R, the engine
must spool down to idle (2.5/s; spool-up 0.9/s) before the gear disengages, and the gearbox stays in
neutral for `shiftDelayS` = 0.35 s while the propeller stops before the opposite gear engages.
`propSpeed` (signed, τ ≈ 0.25 s) drives the visible bladed propeller (spin capped at 9 rev/s to avoid
wagon-wheel aliasing; a blur disc fades in with speed) and the HUD (gear F/N/R, prop %).

Brake-to-stop driver assist (control law, not physics): a key that opposes the boat's motion swings
the lever at 2.5/s toward the opposite gear, limited to `|v|/1.5` so thrust eases off near rest; when
speed drops below 0.3 m/s the lever is held at neutral until the key has been held another 0.7 s.
Measured on flat water from 35.8 kn holding S: stop in 5.9 s over 51 m, ending in neutral
(previously 6.5 s and the boat then accelerated astern until Space was pressed).

Propeller wash follows the drive: `uDriveAxis` (steered thrust axis) and separate forward/astern
strengths, each smoothed over 0.3 s, so a gear change fades the old wash while the new one builds.
Ahead, the near-field relief uses jet-axis coordinates for the first ~1.5 m and blends to track
coordinates by ~5 m, so the helm swings the wash at the propeller and it bends onto the curved track.
Astern, the jet runs forward under the hull (wider foam fan) and the surface boils at the transom.
Backing down against headway (`uBrake` = astern thrust × forward speed) adds a transom boil source
(churn, foam, turbulence, subsurface air), a larger lumpy surface surge, and a transom spray burst.

### Bow-wave strength history

Each recorded track point stores the bow-wave strength the hull had when it passed (`.w`, smoothed
over 0.1 s). The near-field arms use the strength interpolated at their own track station
(`trackFrameFull` → `TrackFrame.amp`); only the water pile-up at the stem uses the current value.
Waves are emitted at the bow and then propagate on their own, so when the hull leaves the water the
arms already made persist and a gap travels aft, instead of both 30 m arms vanishing at once and
reappearing on landing. The early-out uses the largest recorded strength (`uBowWaveMax`).

## Phase 3 additions (improvement-v2)

- **Deterministic captures:** `lockstep:1` runs exactly one fixed step per rendered frame with camera
  and sky on simulation time; `App.stopAtStep` pauses at an exact step. `tests/e2e/validation.spec.ts`
  resets and pauses in one call, then advances by step count only, with CPU water for the hull
  (no asynchronous readback timing) and HUD overlays hidden. Spray foam deposits use `atomicMax`
  (order-independent). Seeded RNGs for all CPU-side emission randomness.
- **Ocean surface:** 4th cascade (2 m, gravity–capillary band, normals only, calibrated to Cox–Munk);
  BRDF residual roughness = Cox–Munk mss − resolved mss (≥ 0.0015). Debug views 15–18: slope of
  swell+wind cascades, capillary cascade, wake, and roughness α.
- **Water-leaving radiance:** energy-consistent (see research.md), with localised hull terms: an
  analytic boat contact shadow (march to the sun, test the hull outline) and waterline sky occlusion.
- **Depth-aware rendering:** float scene-depth copy (`SceneDepth.ts`) for soft spray particles and
  screen-space refraction of the submerged hull (Beer–Lambert over the two-way path). The ocean is
  drawn after the boat (renderOrder 1) so the refraction copy contains the hull.
- **Boat reflection:** `reflector()` planar pass at half resolution through a layer-0-only virtual
  camera (boat); sky dome and spray are on layer 1. Composited by coverage, slope-distorted.
- **Sampler budget:** WebGPU allows 16 samplers per stage. All world-anchored ring fields (wake
  layers, flow, foam state, pattern coordinates, history) are `NearestFilter` storage textures read
  with sampler-free `textureLoad` + manual bilinear (`TexelFetch.ts`). The device requests higher
  per-stage sampled-texture and storage-buffer limits from the adapter.
- **Foam:** limited MacCormack transport (predictor + corrector passes), turbulent diffusion,
  coherent Lamb–Oseen vortices (≤ 16), two-phase flow-advected pattern coordinates (third state).
  Rendered foam texture now carries the transport velocity in .zw (flow-aligned streaks).
- **Breaking:** multi-criterion detection (steepness, kinematic ratio, convergence, bow crest) and
  echelon crest structure on the bow-wave arms (intermittent breaking, dark gaps).
- **Spray:** particle kinds droplet / mist / sheet (meta.w = 0/1/2). Sheets are elongated, glassy,
  fragment at a randomised age into droplets born hidden on the same trajectories; droplet radii are
  skewed log-normal-like. Breaking-crest sheet emitter on the bow-wave arms. Emitters: 10.
- **Far wake:** third `WakeSolver` (2 m cells, 1024 m, trailing up to ~300 m) blended beneath the far
  field by its window (`farWithCoarse`), and a 512² / 1024 m foam history (`FoamHistory.ts`, τ = 45 s)
  that relaxes to the fine foam inside its domain and continues the trail beyond it. Both off on `low`.
- **Boat:** original procedural centre-console runabout on the hydrodynamic hull surface (gelcoat
  clearcoat, non-skid, vinyl, stainless, tinted curved windscreen, shaped outboard), self-shadowing
  via a tight 2048² shadow map from the sun light.

## Lighting pipeline (lighting overhaul, 2026-11)

```
SkyParams preset ──► computeDaylight()  (Daylight.ts, CPU, once per preset change)
                       │  sunDirection, sunIrradiance (RGB), sunDiscRadiance,
                       │  zenithLuminance (clear) + zenithOvercast, CIE params, skyHorizontal
                       ▼
Environment (Sky.ts) ── × user sun / sky multipliers
   ├─ background: PhysicalSky(with sun disc)       ─► scene background
   ├─ reflection: PhysicalSky(no disc) ─► CubeCamera ─► PMREM ─► water + boat IBL
   │     (the sun is added analytically by the water BRDF, so it is not baked into the cube)
   ├─ sunIrradiance / sunDirection   ─► water BRDF, foam, boat DirectionalLight, spray
   └─ meteredExposure() × 2^EV(user)  ─► renderer.toneMappingExposure
Renderer output pass: tone mapping (Neutral default; AgX / ACES selectable) + sRGB, applied once.
```

- `PhysicalSky.ts` is a back-faced box with z forced to the far plane. Its colour comes from the Preetham chromaticity, its luminance from the CIE General Sky (clear plus overcast parts), plus aerial haze, the sun disc and procedural clouds. The clouds are lit by the same sun irradiance and local sky luminance.
- **Environment refresh:** the cube and PMREM rebuild when a preset or slider changes, and every 60 s for drifting clouds. The deterministic captures disable the refresh.
- **Overriding the tone mapper:** `?tonemap=agx|aces|neutral` overrides the setting, as the captures do.
- **Settings:** `SETTINGS_VERSION` 5 resets stored settings once, so the new defaults (Neutral, EV 0) take effect.
