# Asset and code licences

OceanLab ships **no downloaded third-party art packs, HDRIs, or boat meshes from external marketplaces**. Geometry, sky, and water content are generated in code.

## Runtime dependencies (npm)

| Package | Version (pinned) | Licence (as published on npm) | Use |
| --- | --- | --- | --- |
| `three` | 0.187.0 | MIT | WebGPU renderer, TSL, math |
| `@dimforge/rapier3d-compat` | 0.21.0 | Apache-2.0 | Rigid-body physics |
| `lil-gui` | 0.21.0 | MIT | Debug UI |

Dev: Vite, TypeScript, Vitest, Playwright, `@webgpu/types`, `@types/*` — see each package’s licence file under `node_modules/`.

## Research papers

Papers cited in `docs/research.md` are **references only**. Their PDFs and any accompanying demo source are **not** redistributed in this repository. Algorithms are independently implemented. In particular, the Dupuy/Bruneton whitecaps repository [R8] was **not** vendored.

## Generated / original content in this repo

- Procedural sky and PMREM (`src/rendering/Sky.ts`, `src/rendering/Daylight.ts`). `src/rendering/PhysicalSky.ts` adapts the Preetham scattering terms and the cloud noise of three.js `SkyMesh` (MIT licence, © three.js authors), with a new luminance model.
- Analytic powerboat hull panels (`src/physics/HullGeometry.ts`, `src/rendering/BoatMesh.ts`)
- Screenshots under `docs/images/` — captured from this engine for documentation

## External runtime policy

No CDN scripts, analytics, telemetry, or API keys are required or bundled for the demo. `npm run dev` / `npm run build` serve only local assets.

## Boat model (Phase 3G)

The default boat (`src/rendering/BoatMesh.ts`) is an **original procedural model** written for this
project: hull surface from the analytic hydrodynamic hull functions (`HullGeometry.ts`), cockpit,
console, seats, rails, windscreen and outboard from three.js primitive/rounded-box/tube geometries,
PBR parameters set in code. No external meshes, textures or trademarks. Licensed with the project.

The optional `?boat=<url>` GLTF loader ships **no model**. If you load a third-party model, its
licence applies; record it here. `tests/fixtures/testbox.gltf` is a generated test fixture (a box).
