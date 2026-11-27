/**
 * Nested near-field wake layer (§2 multiresolution). A second instance of the same spectral solver
 * at 0.125 m cells over 64 m follows the hull; every consumer (rendering, hull queries, foam,
 * spray) blends it over the 0.5 m far field with a smooth window that reaches zero well inside the
 * near domain's absorbing sponge, so no grid boundary is visible:
 *   f = mix(f_far · w_far, f_near, w_near),  w_near = 1 − smoothstep(0.42, 0.72, r_near)
 * Both layers solve the same linear problem with the same forcing, so in the overlap they differ
 * only by the short waves the coarse grid cannot represent (and its wider pressure filter).
 */
import { abs, float, max, mix, smoothstep } from 'three/tsl';
import type { Node, StorageTexture } from 'three/webgpu';
import { bilinearLoad } from '../rendering/TexelFetch';

export interface NearWakeLayer {
  wakeTexture: StorageTexture;
  flowTexture: StorageTexture;
  /** Grid resolution (power of two); fields are read with sampler-free texel fetches. */
  n: number;
  /** Domain side (m); cells are world-anchored like the far layer (uv = x / size). */
  size: number;
  center: Node<'vec2'>;
  /** 1 = layer active, 0 = far field only (quality setting / disabled layer). */
  on: Node<'float'>;
}

export const NEAR_BLEND: [number, number] = [0.42, 0.72];

export function nearWeight(xz: Node<'vec2'>, near: NearWakeLayer): Node<'float'> {
  const rel = xz.sub(near.center).div(near.size / 2);
  return float(1).sub(smoothstep(NEAR_BLEND[0], NEAR_BLEND[1], max(abs(rel.x), abs(rel.y)))).mul(near.on);
}

/** Blend an already-windowed far-field sample with the near layer's texture of the same kind. */
export function withNear(farValue: Node<'vec4'>, xz: Node<'vec2'>, near: NearWakeLayer | undefined, kind: 'wake' | 'flow'): Node<'vec4'> {
  if (!near) return farValue;
  const tex = kind === 'wake' ? near.wakeTexture : near.flowTexture;
  const v = bilinearLoad(tex, xz, near.size, near.n);
  return mix(farValue, v, nearWeight(xz, near));
}

/** Coarse far-wake continuation layer (2 m cells over 1024 m), world-anchored like the others. */
export interface CoarseWakeLayer {
  wakeTexture: StorageTexture;
  flowTexture: StorageTexture;
  size: number;
  /** Grid resolution (power of two). */
  n: number;
  center: Node<'vec2'>;
  on: Node<'float'>;
}

/**
 * Far field with the coarse continuation underneath: `farRaw` is the un-windowed far sample and
 * `farWin` its window weight; beyond the far patch the coarse layer (windowed by its own sponge)
 * takes over smoothly: mix(coarse·w_c, far, w_far).
 */
export function farWithCoarse(farRaw: Node<'vec4'>, farWin: Node<'float'>, xz: Node<'vec2'>, coarse: CoarseWakeLayer | undefined, kind: 'wake' | 'flow'): Node<'vec4'> {
  if (!coarse) return farRaw.mul(farWin);
  const rel = xz.sub(coarse.center).div(coarse.size / 2);
  const cw = float(1).sub(smoothstep(0.62, 0.98, max(abs(rel.x), abs(rel.y)))).mul(coarse.on);
  // Texel fetch (no sampler): see TexelFetch.ts (16-sampler per-stage limit).
  const c = bilinearLoad(kind === 'wake' ? coarse.wakeTexture : coarse.flowTexture, xz, coarse.size, coarse.n);
  return mix(c.mul(cw), farRaw, farWin);
}
