/**
 * Sampler-free bilinear fetch for world-anchored ring textures.
 *
 * three r187 binds one sampler per sampled texture, and WebGPU allows only 16 samplers per shader
 * stage. The ocean shader and the water-query kernel read more fields than that, so secondary
 * fields (foam state, pattern coordinates, far history, coarse wake, flow) are read with
 * `textureLoad` (no sampler) and interpolated here. Cell centres are at (i + ½)·dx, the ring wraps
 * (n must be a power of two), matching the hardware RepeatWrapping + LinearFilter path.
 */
import { float, floor, ivec2, textureLoad, vec2 } from 'three/tsl';
import type { Node, StorageTexture, Texture } from 'three/webgpu';

export function bilinearLoad(tex: StorageTexture | Texture, xz: Node<'vec2'>, size: number | Node<'float'>, n: number): Node<'vec4'> {
  const q = xz.div(size as never).mul(n).sub(0.5);
  const f0 = floor(q);
  const f = q.sub(f0);
  const m = n - 1;
  const ix = ivec2(f0).toVar();
  const at = (ox: number, oz: number) => textureLoad(tex, ivec2(ix.x.add(ox).bitAnd(m), ix.y.add(oz).bitAnd(m))) as unknown as Node<'vec4'>;
  const fx = f.x;
  const fz = f.y;
  return at(0, 0).mul(float(1).sub(fx)).add(at(1, 0).mul(fx)).mul(float(1).sub(fz)).add(at(0, 1).mul(float(1).sub(fx)).add(at(1, 1).mul(fx)).mul(fz));
}

export { vec2 };
