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
