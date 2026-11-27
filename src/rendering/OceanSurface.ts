/**
 * CDLOD ocean surface: one instanced G×G patch geometry, nodes selected on the CPU each frame
 * (CdlodSelector) and uploaded as per-instance (x, z, size, half) + (morphStart, morphEnd).
 * All coordinates are scene coordinates (world minus floating origin; the origin is a multiple of
 * every periodic domain so texture lookups stay seamless across rebases).
 */
import { Box3, BufferAttribute, Frustum, InstancedBufferGeometry, Matrix4, Mesh, Object3D, Vector3, type Camera, type CubeTexture, type Texture } from 'three/webgpu';
import { reflector } from 'three/tsl';
import { CdlodSelector, DEFAULT_CDLOD, type CdlodParams } from '../ocean/CdlodSelector';
import type { WaveCascades } from '../ocean/WaveCascades';
import { createOceanMaterial, type LocalFieldInputs, type OceanMaterialHandles, type OceanRenderOptions } from './OceanMaterial';

export const GRID_CELLS = 32;
const MAX_INSTANCES = 2048;

function makeGrid(cells: number): InstancedBufferGeometry {
  const g = new InstancedBufferGeometry();
  const v = cells + 1;
  const pos = new Float32Array(v * v * 3);
  for (let z = 0; z < v; z++) {
    for (let x = 0; x < v; x++) {
      const i = 3 * (z * v + x);
      pos[i] = x / cells;
      pos[i + 2] = z / cells;
    }
  }
  const idx = new Uint32Array(cells * cells * 6);
  let o = 0;
  for (let z = 0; z < cells; z++) {
    for (let x = 0; x < cells; x++) {
      const a = z * v + x;
      const b = a + 1;
      const c = a + v;
      const d = c + 1;
      // Alternate the diagonal so morphing collapses symmetric triangles.
      if ((x + z) % 2 === 0) {
        idx.set([a, c, b, b, c, d], o);
      } else {
        idx.set([a, c, d, a, d, b], o);
      }
      o += 6;
    }
  }
  g.setAttribute('position', new BufferAttribute(pos, 3));
  g.setIndex(new BufferAttribute(idx, 1));
  g.instanceCount = 0;
  return g;
}

export class OceanSurface {
  readonly mesh: Mesh;
  readonly selector: CdlodSelector;
  readonly handles: OceanMaterialHandles;
  readonly reflection: ReturnType<typeof reflector>;
  private readonly geometry: InstancedBufferGeometry;
  private readonly frustum = new Frustum();
  private readonly projView = new Matrix4();
  private readonly box = new Box3();
  private readonly bmin = new Vector3();
  private readonly bmax = new Vector3();
  nodeCount = 0;
  overflow = false;

  /** Planar reflection plane (mean sea level, normal +Y); added to the scene by the app. */
  readonly reflectionTarget = new Object3D();

  constructor(cascades: WaveCascades, env: CubeTexture | Texture, local: LocalFieldInputs | null, params: CdlodParams = DEFAULT_CDLOD) {
    this.selector = new CdlodSelector(params);
    this.geometry = makeGrid(GRID_CELLS);
    this.reflectionTarget.rotation.x = -Math.PI / 2;
    this.reflectionTarget.name = 'oceanReflectionPlane';
    // Half-resolution planar reflection; its virtual camera only sees layer 0 (boat), see App.
    this.reflection = reflector({ target: this.reflectionTarget, resolutionScale: 0.5, bounces: false });
    this.handles = createOceanMaterial(cascades, env, GRID_CELLS, MAX_INSTANCES, local, {
      reflection: this.reflection as unknown as OceanRenderOptions['reflection'],
      refraction: true,
    });
    this.geometry.setAttribute('instA', this.handles.instanceA);
    this.geometry.setAttribute('instB', this.handles.instanceB);
    this.handles.uniforms.maxAmplitude.value = params.maxAmplitude;
    this.mesh = new Mesh(this.geometry, this.handles.material);
    this.mesh.frustumCulled = false;
    this.mesh.name = 'OceanSurface';
    // Drawn after the boat (renderOrder 0) so the refraction pass sees the submerged hull.
    this.mesh.renderOrder = 1;
  }

  update(camera: Camera): void {
    camera.updateMatrixWorld();
    this.projView.multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse);
    this.frustum.setFromProjectionMatrix(this.projView, camera.coordinateSystem);
    const fr = this.frustum;
    const box = this.box;
    const test = (x0: number, y0: number, z0: number, x1: number, y1: number, z1: number) => {
      box.min.copy(this.bmin.set(x0, y0, z0));
      box.max.copy(this.bmax.set(x1, y1, z1));
      return fr.intersectsBox(box);
    };
    const p = camera.position;
    const nodes = this.selector.select(p.x, p.y, p.z, test);
    const a = this.handles.instanceA.array as Float32Array;
    const b = this.handles.instanceB.array as Float32Array;
    const count = Math.min(nodes.length, MAX_INSTANCES);
    this.overflow = nodes.length > MAX_INSTANCES;
    for (let i = 0; i < count; i++) {
      const n = nodes[i];
      a[4 * i] = n.x;
      a[4 * i + 1] = n.z;
      a[4 * i + 2] = n.size;
      a[4 * i + 3] = n.half ? 1 : 0;
      b[2 * i] = n.morphStart;
      b[2 * i + 1] = n.morphEnd;
    }
    this.handles.instanceA.clearUpdateRanges();
    this.handles.instanceA.addUpdateRange(0, count * 4);
    this.handles.instanceA.needsUpdate = true;
    this.handles.instanceB.clearUpdateRanges();
    this.handles.instanceB.addUpdateRange(0, count * 2);
    this.handles.instanceB.needsUpdate = true;
    this.geometry.instanceCount = count;
    this.nodeCount = count;
  }

  get triangleCount(): number {
    return this.nodeCount * GRID_CELLS * GRID_CELLS * 2;
  }

  dispose(): void {
    this.geometry.dispose();
    this.handles.material.dispose();
  }
}
