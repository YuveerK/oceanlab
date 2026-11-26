/**
 * CPU reference of the §7.1 baseline local wave field (non-dispersive, for comparison only):
 *     ∂²η/∂t² + μ ∂η/∂t = c² ∇²η + s,   s = c² ∇²(P/g)
 * The pressure source is the long-wave (shallow-water) form: ρ-normalised surface pressure P acts
 * like an extra head P/g, so the steady response is η = −P/g (same as the spectral solver) and the
 * source integrates to zero (volume balanced by construction).
 * Symplectic Euler, 5-point Laplacian, periodic index arithmetic (ring storage) with a sponge.
 * Stability: c Δt / Δx ≤ 1/√2 (2-D explicit CFL); callers substep with `cflSubsteps`.
 */
export interface BaselineWaveParams {
  size: number;
  n: number;
  c: number;
  damping: number;
}

/** Number of substeps keeping c Δt/Δx ≤ safety/√2. */
export function cflSubsteps(c: number, dt: number, dx: number, safety = 0.7): number {
  return Math.max(1, Math.ceil((c * dt) / dx / (safety / Math.SQRT2)));
}

export class BaselineWaveCpu {
  readonly eta: Float64Array;
  readonly vel: Float64Array;
  private readonly lap: Float64Array;

  constructor(readonly p: BaselineWaveParams) {
    const nn = p.n * p.n;
    this.eta = new Float64Array(nn);
    this.vel = new Float64Array(nn);
    this.lap = new Float64Array(nn);
  }

  get dx(): number {
    return this.p.size / this.p.n;
  }

  private laplacian(f: Float64Array, out: Float64Array): void {
    const n = this.p.n;
    const inv = 1 / (this.dx * this.dx);
    for (let z = 0; z < n; z++) {
      const zm = ((z + n - 1) % n) * n;
      const zp = ((z + 1) % n) * n;
      const zc = z * n;
      for (let x = 0; x < n; x++) {
        const xm = (x + n - 1) % n;
        const xp = (x + 1) % n;
        out[zc + x] = (f[zc + xm] + f[zc + xp] + f[zm + x] + f[zp + x] - 4 * f[zc + x]) * inv;
      }
    }
  }

  /** One step of size dt (caller ensures CFL). `head` = P/g (m); `sponge` multiplies η, v first. */
  step(dt: number, head: Float64Array | null = null, sponge: Float64Array | null = null): void {
    const { c, damping } = this.p;
    const nn = this.eta.length;
    if (sponge) {
      for (let i = 0; i < nn; i++) {
        this.eta[i] *= sponge[i];
        this.vel[i] *= sponge[i];
      }
    }
    const src = head ? new Float64Array(nn) : null;
    if (head && src) {
      for (let i = 0; i < nn; i++) src[i] = this.eta[i] + head[i];
      this.laplacian(src, this.lap);
    } else {
      this.laplacian(this.eta, this.lap);
    }
    const c2 = c * c;
    for (let i = 0; i < nn; i++) {
      this.vel[i] += dt * (c2 * this.lap[i] - damping * this.vel[i]);
      this.eta[i] += dt * this.vel[i];
    }
  }

  /** ½ Σ (v² + c² |∇η|²) dA (discrete energy, per unit density/g scaling). */
  energy(): number {
    const n = this.p.n;
    const dx = this.dx;
    const c2 = this.p.c * this.p.c;
    let e = 0;
    for (let z = 0; z < n; z++) {
      for (let x = 0; x < n; x++) {
        const i = z * n + x;
        const gx = (this.eta[z * n + ((x + 1) % n)] - this.eta[i]) / dx;
        const gz = (this.eta[((z + 1) % n) * n + x] - this.eta[i]) / dx;
        e += this.vel[i] ** 2 + c2 * (gx * gx + gz * gz);
      }
    }
    return 0.5 * e * dx * dx;
  }
}
