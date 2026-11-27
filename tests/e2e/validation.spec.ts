import { test, expect, type Page } from '@playwright/test';
import { mkdirSync, writeFileSync } from 'node:fs';

/**
 * Reproducible validation scenarios (improvement plan §13). Each scenario starts from a reset with a
 * fixed sea preset (seeded spectrum), scripted controls and fixed cameras, then writes three views
 * (overhead drone, low stern, close waterline) to docs/images/validation/ and a metrics row to
 * docs/validation-scenarios.json.
 *
 * Deterministic: lockstep clock (one fixed 1/60 s step per rendered frame, camera and sky on sim
 * time), CPU spectral water for the hull (no asynchronous GPU readback timing), seeded seas, scripted
 * controls applied inside the simulation step, and capture moments defined by step count. Re-running
 * reproduces the same states; GPU particle sorting/blending may still differ by a few pixels.
 *
 *   npx playwright test tests/e2e/validation.spec.ts
 */
const OUT = 'docs/images/validation';

interface Scenario {
  id: string;
  sea: string;
  /** Drive the boat; resolves when the capture moment is reached. */
  run: (p: Driver) => Promise<void>;
}

interface Driver {
  cmd: (c: string) => Promise<unknown>;
  until: (t: number) => Promise<void>;
  holdSpeed: (kn: number, seconds: number) => Promise<void>;
}

const scenarios: Scenario[] = [
  { id: 'stationary-engine-off', sea: 'calm', run: async (d) => { await d.cmd('throttle:0'); await d.until(6); } },
  { id: 'low-speed-thrust', sea: 'calm', run: async (d) => { await d.holdSpeed(3, 10); } },
  { id: 'straight-05kn', sea: 'photo', run: async (d) => { await d.holdSpeed(5, 14); } },
  { id: 'straight-15kn', sea: 'photo', run: async (d) => { await d.holdSpeed(15, 14); } },
  { id: 'straight-25kn', sea: 'photo', run: async (d) => { await d.holdSpeed(25, 16); } },
  { id: 'straight-35kn', sea: 'photo', run: async (d) => { await d.cmd('throttle:1'); await d.until(16); } },
  { id: 'rapid-acceleration', sea: 'photo', run: async (d) => { await d.cmd('throttle:1'); await d.until(4); } },
  { id: 'coasting', sea: 'photo', run: async (d) => { await d.cmd('throttle:1'); await d.until(13); await d.cmd('throttle:0'); await d.until(17); } },
  { id: 'emergency-deceleration', sea: 'photo', run: async (d) => { await d.cmd('throttle:1'); await d.until(13); await d.cmd('throttle:-1'); await d.until(16); } },
  { id: 'sharp-turn', sea: 'photo', run: async (d) => { await d.cmd('throttle:1'); await d.until(11); await d.cmd('steer:1'); await d.until(15); } },
  {
    id: 's-turn', sea: 'photo', run: async (d) => {
      await d.cmd('throttle:0.85'); await d.until(9);
      for (let i = 0; i < 4; i++) { await d.cmd(`steer:${i % 2 ? -1 : 1}`); await d.until(9 + 3 * (i + 1)); }
      await d.cmd('steer:0'); await d.until(22);
    },
  },
  { id: 'gentle-swell', sea: 'gentle', run: async (d) => { await d.cmd('throttle:1'); await d.until(14); } },
  { id: 'rough', sea: 'rough', run: async (d) => { await d.cmd('throttle:0.8'); await d.until(14); } },
];

const VIEWS: Array<[string, string]> = [
  ['overhead', 'top:80'],
  ['stern-low', 'cam:orbit;view:3.14,0.12,13'],
  ['waterline', 'cam:orbit;view:1.35,0.04,8'],
];

test.describe.configure({ timeout: 1_800_000 });

test('validation scenarios', async ({ page }) => {
  await page.setViewportSize({ width: 1600, height: 900 });
  await page.goto('/?defaults');
  await page.waitForFunction(() => window.__oceanlab && (window.__oceanlab.ready || window.__oceanlab.error), null, { timeout: 120_000 });
  const err = await page.evaluate(() => window.__oceanlab!.error);
  test.skip(!!err && /WebGPU/.test(err), `No WebGPU: ${err}`);
  expect(err).toBeNull();
  // Overlays carry wall-clock text (FPS, frame ms); hide them so captures are comparable.
  await page.addStyleTag({ content: '.hud, .hud-help, .lil-gui { display: none !important; }' });
  mkdirSync(OUT, { recursive: true });
  const rows: Record<string, unknown>[] = [];
  for (const sc of scenarios) {
    const d = driver(page);
    // Reset and pause in one call: every scripted command is then applied at a known step
    // (only `until` advances the simulation), not after a variable number of page round-trips.
    await page.evaluate((sea) => {
      const a = window.__oceanlab!.app as any;
      a.runCommand(`sea:${sea};throttle:0;steer:0;cam:follow;debug:0;lockstep:1;deterministic:1`);
      a.env.cubeRefreshS = 0;
      a.resetSimulation();
      a.clock.paused = true;
    }, sc.sea);
    await sc.run(d);
    await d.cmd('pause');
    for (const [name, c] of VIEWS) {
      await d.cmd(c);
      await page.waitForTimeout(400);
      await page.screenshot({ path: `${OUT}/${sc.id}-${name}.png` });
    }
    rows.push(await page.evaluate((id) => {
      const a = window.__oceanlab!.app as any;
      const ph = a.boat.physics;
      return {
        id,
        simTimeS: +a.clock.simTime.toFixed(2),
        speedKn: +(ph.speed * 1.94384).toFixed(1),
        pitchDeg: +((ph.pitch * 180) / Math.PI).toFixed(1),
        rollDeg: +((-ph.roll * 180) / Math.PI).toFixed(1),
        wettedAreaM2: +ph.forces.wettedArea.toFixed(2),
        thrustKN: +(ph.propulsion.thrust / 1000).toFixed(2),
        hullLoad: +a.wake.solver.uHullGain.value.toFixed(2),
        waterQuery: String(a.waterQueryStatus),
      };
    }, sc.id));
    await page.evaluate(() => { const a = window.__oceanlab!.app as any; a.clock.paused = false; });
  }
  await page.evaluate(() => window.__oceanlab!.app!.runCommand('lockstep:0;deterministic:0'));
  writeFileSync('docs/validation-scenarios.json', JSON.stringify(rows, null, 2) + '\n');
  for (const r of rows) console.log(JSON.stringify(r));
});

function driver(page: Page): Driver {
  const cmd = (c: string) => page.evaluate((s) => window.__oceanlab!.app!.runCommand(s), c);
  /** Advance to step round(t·60) and pause there (exact, independent of frame rate). */
  const until = (t: number) =>
    page.evaluate(async (tt) => {
      const a = window.__oceanlab!.app as any;
      const target = Math.round(tt * 60);
      a.clock.paused = false;
      while (a.clock.stepIndex < target) {
        if (target - a.clock.stepIndex === 1) a.stopAtStep = target;
        await new Promise((r) => requestAnimationFrame(r));
      }
    }, t).then(() => undefined);
  /** Proportional lever control to a target speed (the lever sets thrust, not speed). */
  const holdSpeed = async (kn: number, seconds: number) => {
    await cmd('throttle:0.3');
    // Controller runs inside the fixed step (deterministic), removed afterwards.
    await page.evaluate((target) => {
      const a = window.__oceanlab!.app as any;
      let lever = 0.3;
      a.__speedHold = (dt: number) => {
        const kn = a.boat.physics.speed * 1.94384;
        lever = Math.min(1, Math.max(0, lever + (target - kn) * 0.024 * dt * 60 * 0.1));
        a.boat.scripted.lever = lever;
      };
      a.stepHooks.unshift(a.__speedHold);
    }, kn);
    await until(seconds);
    await page.evaluate(() => { const a = window.__oceanlab!.app as any; a.stepHooks.splice(a.stepHooks.indexOf(a.__speedHold), 1); });
  };
  return { cmd, until, holdSpeed };
}
