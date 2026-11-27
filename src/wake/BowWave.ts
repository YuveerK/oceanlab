/**
 * Near-field bow wave of a planing hull (EMPIRICAL, visual + rendering surface, not CFD).
 *
 * The spectral solver resolves the far Kelvin arms, but at 0.5 m cells and with a pressure patch it
 * cannot form the steep, narrow bow-wave crest that hugs the hull and peels off it. Photographs of
 * planing boats show: water piled up at the stagnation line under the bow, a crest climbing the hull
 * side from that point, separating from the chine and diverging at ≈ 10–12° half-angle (wider at
 * lower speed), a trough on its inner side, white water on the crest, and an amplitude that decays
 * aft as the arm spreads. This module draws that pattern along the boat's recorded path for the first
 * ~25 m and fades into the solver's arms beyond.
 *
 * Returned vec2: (surface height m, crest whitewater 0..1). Hull water queries apply the self-field
 * mask, so the hull does not feel its own bow wave (its planing model already contains that flow).
 */
import { If, Loop, abs, clamp, cos, exp, float, length, max, mix, pow, select, sign, smoothstep, tan, vec2, vec4 } from 'three/tsl';
import type { Node } from 'three/webgpu';

export interface BowWaveInputs {
  /** Boat origin (world xz). */
  boatPosition: Node<'vec2'>;
  /** Unit forward axis of the boat in world xz. */
  boatForward: Node<'vec2'>;
  /** Water-relative speed (m/s). */
  boatSpeed: Node<'float'>;
  /** Horizontal boat velocity (world xz), to move the pattern for time-offset samples. */
  boatVelocity: Node<'vec2'>;
  /** Current crest amplitude (m) at the bow. */
  amplitude: Node<'float'>;
  /** Largest amplitude recorded along the track (m); 0 disables the pattern. */
  amplitudeMax: Node<'float'>;
  /** Smoothed heading rate (rad/s); only scales the inner/outer arm strength in turns. */
  turnRate: Node<'float'>;
  /**
   * Recorded boat path, newest first: (x, z, arc length behind the boat origin, bow-wave strength
   * when the boat passed), TRACK_POINTS entries spaced TRACK_SPACING apart (entry 0 is the current
   * position and strength). See trackCoords().
   */
  track: { element: (i: Node<'int'> | number) => unknown };
}

/** Number of recorded track points (newest first) and their spacing along the path (m). */
export const TRACK_POINTS = 24;
export const TRACK_SPACING = 1.5;

/**
 * Track coordinates of a world point relative to the boat: (arc length along the boat's ACTUAL
 * recorded path, positive ahead of the boat origin; signed offset across it). Behind the boat the
 * nearest segment of the recorded polyline is used, so the near-field pattern stays fixed in the
 * world where the boat really went. (A circle extrapolated from the instantaneous heading and turn
 * rate pivoted the whole pattern with every small yaw oscillation of the hull, swinging the arms
 * 1–2 m side to side 30 m back in a moderate sea.) Ahead of the origin the boat's axis is used.
 */
export function trackCoords(xz: Node<'vec2'>, b: BowWaveInputs, timeOffset = 0): Node<'vec2'> {
  return trackAt({ at: xz, v: trackFrame(xz, b) }, xz.sub(b.boatVelocity.mul(timeOffset)));
}

/** Track coordinates at `at` plus the unit travel direction there: (lx, lzs, tx, tz). */
export interface TrackFrame {
  at: Node<'vec2'>;
  v: Node<'vec4'>;
  /**
   * Bow-wave strength recorded at this track station (m). Waves are emitted at the bow and then
   * propagate on their own: a piece of an arm keeps the strength the hull had when it passed.
   */
  amp?: Node<'float'>;
}

/**
 * Nearest-segment search (the expensive part). Evaluate once per pixel and reuse it through
 * trackAt() for nearby samples (finite-difference normals, time offsets): within one segment the
 * mapping is a rigid rotation, so the linearisation is exact.
 */
export function trackFrame(xz: Node<'vec2'>, b: BowWaveInputs): Node<'vec4'> {
  return trackFrameFull(xz, b).v;
}

/** trackFrame plus the bow-wave strength recorded at the nearest track station. */
export function trackFrameFull(xz: Node<'vec2'>, b: BowWaveInputs): TrackFrame {
  const f = b.boatForward;
  const p0 = (b.track.element(0) as unknown as Node<'vec4'>).xy;
  const d0 = xz.sub(p0);
  const lx = d0.dot(f).toVar();
  const lzs = d0.x.mul(f.y).sub(d0.y.mul(f.x)).toVar();
  const tdir = vec2(f).toVar();
  const amp = b.amplitude.toVar();
  const best = select(lx.greaterThanEqual(0), abs(lzs), float(1e9)).toVar();
  // Far from the boat nothing uses track coordinates: skip the search.
  If(length(d0).lessThan(40), () => {
    Loop(TRACK_POINTS - 1, ({ i }) => {
      const pa = b.track.element(i) as unknown as Node<'vec4'>; // newer
      const pb = b.track.element(i.add(1)) as unknown as Node<'vec4'>; // older; .z = arc behind origin
      const seg = pa.xy.sub(pb.xy);
      const len = max(length(seg), 1e-4);
      const dir = seg.div(len);
      const rel = xz.sub(pb.xy);
      const t = clamp(rel.dot(dir), 0, len);
      const dist = length(rel.sub(dir.mul(t)));
      If(dist.lessThan(best), () => {
        best.assign(dist);
        lx.assign(t.sub(pb.z));
        lzs.assign(rel.x.mul(dir.y).sub(rel.y.mul(dir.x)));
        tdir.assign(dir);
        amp.assign(mix(pb.w, pa.w, t.div(len)));
      });
    });
  });
  return { at: xz, v: vec4(lx, lzs, tdir.x, tdir.y), amp };
}

/** Track coordinates of `p` from a frame evaluated nearby. */
export function trackAt(frame: TrackFrame, p: Node<'vec2'>): Node<'vec2'> {
  const d = p.sub(frame.at);
  const t = frame.v.zw;
  return vec2(frame.v.x.add(d.dot(t)), frame.v.y.add(d.x.mul(t.y).sub(d.y.mul(t.x))));
}

export function bowWave(xz: Node<'vec2'>, b: BowWaveInputs, timeOffset = 0, frame?: TrackFrame): Node<'vec2'> {
  const out = vec2(0).toVar();
  const d = xz.sub(b.boatPosition.add(b.boatVelocity.mul(timeOffset)));
  // Early-out on the strongest recorded strength, not the current one: arms already made persist
  // while the hull is airborne (current strength 0).
  If(b.amplitudeMax.greaterThan(0.004).and(length(d).lessThan(34)), () => {
    const U = b.boatSpeed;
    const q = xz.sub(b.boatVelocity.mul(timeOffset));
    const fr = frame ?? trackFrameFull(xz, b);
    const tc = trackAt(fr, q);
    // Arms keep the strength recorded where they were made (falls back to the current strength).
    const Ah = fr.amp ?? b.amplitude;
    const lx = tc.x;
    const lzs = tc.y;
    const plane = smoothstep(4, 14, U);
    // Bow contact (stagnation) station moves aft as the hull rises onto the plane.
    const xb = mix(float(2.4), float(0.9), plane);
    // Arm half-angle: ≈ 19° (displacement) narrowing to ≈ 11° when planing.
    const tanT = tan(mix(float(0.33), float(0.19), plane));
    const dist = xb.sub(lx);
    const da = max(dist, 0);
    const zc = da.mul(tanT).add(0.95);
    // Rounded crest: outer face steeper than the inner back, but a swell, not a knife edge (a
    // 0.28 m face at 0.26 m amplitude reflected the sky as a thin bright line). Trough inside.
    const wo = da.mul(0.05).add(0.55);
    const wi = da.mul(0.07).add(0.85);
    // One arm as a smooth function of the signed across-track coordinate z (arm on the +z side).
    // The two arms are SUMMED, not mirrored with |z|: mirroring folded the inner troughs along the
    // track centreline, and that crease reflected the sky as a thin line trailing the boat.
    const arm = (z: Node<'float'>) => {
      const sa = z.sub(zc);
      const crest = exp(sa.div(select(sa.greaterThan(0), wo, wi)).pow(2).negate());
      const trough = exp(sa.add(wi.mul(2.0)).div(wi).pow(2).negate()).mul(-0.45);
      return vec2(crest.add(trough), crest);
    };
    const armA = arm(lzs);
    const armB = arm(lzs.negate());
    // Echelon structure: a divergent wave arm is a staircase of short oblique crests (each crest
    // set at ~35° to the track), not one continuous ridge. Crest spacing λe ≈ 3.5 m here — the
    // finite-hull divergent wavelength (order of the hull length), not the far-field 2πU²cos²θ/g.
    // Height is modulated gently, breaking (foam) strongly, so the shoulders break intermittently.
    const lamE = 3.5;
    const echPhase = (z: Node<'float'>) => da.mul(0.82).add(abs(z).mul(0.57)).mul((2 * Math.PI) / lamE);
    const echA = cos(echPhase(lzs)).mul(0.5).add(0.5);
    const echB = cos(echPhase(lzs).add(1.9)).mul(0.5).add(0.5);
    const env = smoothstep(-0.8, 0.6, dist).mul(pow(da.div(5).add(1), -0.55)).mul(float(1).sub(smoothstep(16, 30, dist)));
    // Turning: the hull heels into the turn and pushes water outward, so the outer arm grows and
    // the inner arm weakens. Arm A (+lzs side) is the outer arm when turnRate > 0.
    const turn = smoothstep(0.03, 0.45, abs(b.turnRate)).mul(sign(b.turnRate));
    const gainA = float(1).add(turn.mul(select(turn.greaterThan(0), float(0.55), float(0.45))));
    const gainB = float(1).sub(turn.mul(select(turn.greaterThan(0), float(0.45), float(0.55))));
    const A = b.amplitude;
    // Water piled against the bow at the stagnation line (rises up the stem and forefoot).
    const pile = exp(lx.sub(xb).sub(0.15).div(0.55).pow(2).negate()).mul(exp(lzs.mul(lzs).negate())).mul(0.55);
    const h = armA.x.mul(gainA).mul(echA.mul(0.3).add(0.7)).add(armB.x.mul(gainB).mul(echB.mul(0.3).add(0.7))).mul(env).mul(Ah).add(pile.mul(A));
    // Breaking crest: white on the crest top near the boat, thinning aft.
    const foamEnv = env.mul(float(1).sub(smoothstep(8, 22, dist)));
    const crestFoam = (c: Node<'float'>, g: Node<'float'>) => smoothstep(0.5, 0.95, c).mul(smoothstep(0.03, 0.12, Ah.mul(env).mul(g)));
    const foam = crestFoam(armA.y, gainA).mul(smoothstep(0.35, 0.85, echA)).max(crestFoam(armB.y, gainB).mul(smoothstep(0.35, 0.85, echB))).mul(foamEnv)
      .add(smoothstep(0.3, 0.8, pile).mul(smoothstep(0.05, 0.15, A)));
    out.assign(vec2(h, foam.min(1)));
  });
  return out;
}
