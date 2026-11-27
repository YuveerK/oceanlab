/**
 * Fixed-step simulation clock. Real frame time is clamped (tab switches, debugger pauses) and
 * converted to an integer number of fixed steps; the leftover fraction is exposed as `alpha`
 * for render interpolation. Simulation time is advanced only in whole steps, so results do not
 * depend on the display refresh rate.
 */
export class FixedClock {
  readonly step: number;
  readonly maxFrame: number;
  readonly maxSteps: number;
  simTime = 0;
  stepIndex = 0;
  paused = false;
  timeScale = 1;
  /**
   * Lockstep (deterministic captures): exactly one fixed step per rendered frame, independent of
   * wall-clock time, and alpha = 0. Simulation runs at the display rate, not in real time.
   */
  lockstep = false;
  private acc = 0;
  /** Steps dropped because the frame needed more than maxSteps (reported in the HUD). */
  droppedSteps = 0;

  constructor(step = 1 / 60, maxFrame = 0.1, maxSteps = 4) {
    this.step = step;
    this.maxFrame = maxFrame;
    this.maxSteps = maxSteps;
  }

  /** Returns the number of fixed steps to run this frame. */
  advance(realDt: number): number {
    if (this.paused) return 0;
    if (this.lockstep) {
      this.acc = 0;
      return 1;
    }
    const dt = Math.min(Math.max(realDt, 0), this.maxFrame) * this.timeScale;
    this.acc += dt;
    let n = Math.floor(this.acc / this.step + 1e-9);
    if (n > this.maxSteps) {
      this.droppedSteps += n - this.maxSteps;
      n = this.maxSteps;
      this.acc = 0;
    } else {
      this.acc -= n * this.step;
    }
    return n;
  }

  /** Call once per executed step. */
  tick(): void {
    this.stepIndex++;
    this.simTime = this.stepIndex * this.step;
  }

  get alpha(): number {
    return this.acc / this.step;
  }

  reset(): void {
    this.simTime = 0;
    this.stepIndex = 0;
    this.acc = 0;
    this.droppedSteps = 0;
  }
}
