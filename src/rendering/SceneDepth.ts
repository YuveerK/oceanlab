/**
 * Scene depth for depth-aware effects (soft spray, water refraction).
 *
 * three r187's `viewportDepthTexture()` copies the framebuffer depth into a shared DepthTexture
 * whose default type (UnsignedInt → depth24plus) does not match this renderer's reversed-Z
 * `depth32float` buffer, so the copy fails ("Source and destination formats do not match") and the
 * effect renders nothing. Supplying a FloatType DepthTexture fixes it, with or without MSAA
 * (reproduction: depthrepro.html / src/depthrepro.ts; matrix and results in docs/research.md).
 * With `reversedDepthBuffer: false` the opposite applies (default type required).
 */
import { DepthTexture, FloatType, type Node } from 'three/webgpu';
import { cameraFar, cameraNear, perspectiveDepthToViewZ, viewportDepthTexture } from 'three/tsl';

export const sceneDepthTexture = new DepthTexture(1, 1);
// Must match the depth buffer format (see repro): float for reversed-Z, default otherwise.
if (!new URLSearchParams(globalThis.location?.search ?? '').has('noreversed')) sceneDepthTexture.type = FloatType;
sceneDepthTexture.name = 'sceneDepthFloat';

type DepthFn = (uv: Node<'vec2'>, level: null, tex: DepthTexture) => Node<'vec4'>;

/** View-space z (negative, metres) of the opaque scene already drawn at screen `uv`. */
export function sceneViewZ(uv: Node<'vec2'>): Node<'float'> {
  const depth = (viewportDepthTexture as unknown as DepthFn)(uv, null, sceneDepthTexture).x;
  return perspectiveDepthToViewZ(depth, cameraNear, cameraFar);
}
