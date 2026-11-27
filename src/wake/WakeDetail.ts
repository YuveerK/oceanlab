/** Small unresolved turbulent waves, driven by persistent aerated water rather than boat position.
 * Shared by rendering, hull queries and spray collision. This is a visual sub-grid model, not CFD.
 *
 * Magnitudes follow what a small planing hull actually leaves behind: the turbulent wash is a
 * centimetre-scale field of boils and ripples (not metre-scale swell), and the propeller wash is a
 * shallow transom hollow followed by a single low mound ("boil"), with no periodic crest train.
 */
import { If, exp, float, length, max, min, mix, mx_noise_float, smoothstep, vec3 } from 'three/tsl';
import type { Node } from 'three/webgpu';
import type { LocalFieldInputs } from '../rendering/OceanMaterial';
import { DEFAULT_PROPULSION } from '../physics/Propulsion';

/** Propeller station along the hull (local x, m). */
const PROP_LX = DEFAULT_PROPULSION.propLocal[0];
import { bilinearLoad } from '../rendering/TexelFetch';
import { bowWave, trackAt, trackFrameFull, type TrackFrame } from './BowWave';

/**
 * `frame`: optional track frame evaluated near xz (see BowWave.trackFrame); pass one when sampling
 * several nearby points so the track search runs once.
 */
export function wakeDetailHeight(xz: Node<'vec2'>, local: LocalFieldInputs, timeOffset = 0, frame?: TrackFrame): Node<'float'> {
  const fr = local.bowWave ? (frame ?? trackFrameFull(xz, local.bowWave)) : undefined;
  const foam = bilinearLoad(local.foamTexture, xz, local.foamDomainSize, local.foamGridN ?? 1024);
  const rel = xz.sub(local.foamDomainCenter).div(local.foamDomainSize.mul(0.5));
  const window = float(1).sub(smoothstep(0.85, 0.98, max(rel.x.abs(), rel.y.abs())));
  // The coarse hull panels cannot resolve sub-metre turbulent ripples at planing speed.
  // Grow that detail in the trailing wake, leaving the resolved solver at the contact patch.
  const trailing = smoothstep(3.6, 6, length(xz.sub(local.detailBoatPosition)));
  // Turbulent relief lives in the actively churning water; old surface foam is nearly flat.
  const energy = smoothstep(0.02, 0.6, foam.y.mul(0.95).add(foam.x.mul(0.05))).mul(window).mul(trailing);
  const height = float(0).toVar();
  // Most ocean pixels contain no vessel foam: avoid evaluating noise across the whole sea.
  If(energy.greaterThan(0.0001), () => {
    const t = local.detailTime.add(timeOffset);
    // Boils (~1.5 m) and choppy ripples (~0.4 m); a few centimetres, evolving quickly.
    const boil = mx_noise_float(vec3(xz.mul(0.7), t.mul(0.6)));
    const chop = mx_noise_float(vec3(xz.mul(2.4).add(t.mul(0.2)), t.mul(-1.6)));
    height.assign(boil.mul(0.055).add(chop.mul(0.018)).mul(energy));
  });
  // Near-field propeller wash: an empirical, thrust-driven transom hollow and a single low mound
  // where the wash resurfaces. The linear far-wake solver does not resolve this aerated jet.
  // This is actual surface displacement, shared with normals and water-contact queries.
  // Ahead: the jet leaves along the steered drive axis, then the aerated water stays where the
  // propeller left it, so the coordinates blend from the jet axis (first ~1.5 m) to the boat's
  // recorded track (beyond ~5 m). Turning the helm swings the wash at the propeller and it bends
  // back onto the curved track downstream.
  const delta = xz.sub(local.propPosition).sub(local.propMotion.mul(timeOffset));
  const aft = local.propAxis ? local.propAxis.negate() : local.propDirection;
  const alongJ = delta.dot(aft);
  // Same sign convention as the track coordinates (positive to port of the direction of travel,
  // i.e. measured against the FORWARD axis). With the aft axis the sign was flipped, so blending the
  // two made the cross-track distance pass through zero along an endless line perpendicular to the
  // boat ~3 m behind the propeller, and the wash relief was drawn along that line across the sea.
  const acrossJ = delta.y.mul(aft.x).sub(delta.x.mul(aft.y));
  const along = alongJ.toVar();
  const across = acrossJ.toVar();
  if (local.bowWave) {
    const tc = trackAt(fr!, xz.sub(local.bowWave.boatVelocity.mul(timeOffset)));
    const w = smoothstep(1.5, 5, alongJ);
    along.assign(mix(alongJ, float(PROP_LX).sub(tc.x), w));
    across.assign(mix(acrossJ, tc.y, w));
  }
  If(along.greaterThan(0).and(along.lessThan(14)).and(local.propStrength.greaterThan(0.002)), () => {
    const width = along.mul(0.08).add(0.4);
    const lateral = exp(across.mul(across).div(width.mul(width).mul(-2)));
    const window = smoothstep(0, 0.5, along).mul(float(1).sub(smoothstep(9, 14, along)));
    const strength = smoothstep(0.015, 0.28, local.propStrength);
    const amplitude = min(local.propJetSpeed.mul(0.012).add(0.05), 0.14).mul(strength);
    const hollow = exp(along.sub(0.9).pow(2).mul(-1.2)).mul(-0.7);
    const mound = exp(along.sub(3.6).pow(2).mul(-0.18));
    height.addAssign(hollow.add(mound).mul(amplitude).mul(lateral).mul(window));
  });
  // Astern: the reversed jet is driven forward under the hull. Water piles up and boils at the
  // transom and spills out around the stern quarters; backing down against headway (brake) makes
  // the boil much larger and more agitated (the stern "squats" into its own surge).
  if (local.propReverse && local.propAxis) {
    const rev = local.propReverse;
    const brake = local.propBrake ?? float(0);
    If(rev.greaterThan(0.004).and(length(delta).lessThan(6)), () => {
      const fwd = local.propAxis!;
      const a = delta.dot(fwd);
      const c = delta.x.mul(fwd.y).sub(delta.y.mul(fwd.x));
      const s = smoothstep(0.01, 0.3, rev);
      const boil = exp(a.add(0.6).pow(2).mul(-0.9)).mul(exp(c.mul(c).mul(-0.55)));
      const t = local.detailTime.add(timeOffset);
      const lumps = mx_noise_float(vec3(xz.mul(1.6), t.mul(2.2))).mul(0.5).add(0.6);
      height.addAssign(boil.mul(lumps).mul(s.mul(0.07).add(brake.mul(0.14))));
    });
  }
  if (local.bowWave) height.addAssign(bowWave(xz, local.bowWave, timeOffset, fr).x);
  return height;
}
