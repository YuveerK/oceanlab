import { expect, test } from '@playwright/test';
import { writeFileSync } from 'node:fs';

/**
 * Sustained 10-minute stress run (improvement-v2 §3I/§3J): photo sea, S-turns at full throttle
 * (wake overlaps itself, origin rebases), sampled every 30 s for frame-time percentiles, JS heap and
 * renderer resource counts. Fails on resource growth. Writes docs/stress-10min.json.
 *   STRESS_MIN=10 npx playwright test tests/e2e/stress.spec.ts
 */
const MINUTES = Number(process.env.STRESS_MIN ?? 10);
test.describe.configure({ timeout: (MINUTES * 60 + 240) * 1000 });

test('sustained stress', async ({ page }) => {
  await page.setViewportSize({ width: 1600, height: 900 });
  await page.goto('/?defaults&gputime');
  await page.waitForFunction(() => window.__oceanlab && (window.__oceanlab.ready || window.__oceanlab.error), null, { timeout: 120_000 });
  const err = await page.evaluate(() => window.__oceanlab!.error);
  test.skip(!!err, err ?? '');
  await page.evaluate(() => window.__oceanlab!.app!.runCommand('sea:photo;throttle:1;steer:0;cam:follow'));
  const samples: Record<string, unknown>[] = [];
  const t0 = Date.now();
  let k = 0;
  while (Date.now() - t0 < MINUTES * 60_000) {
    // Alternate the helm every 6 s.
    const s = await page.evaluate(async (steer) => {
      const a = window.__oceanlab!.app as any;
      a.runCommand(`steer:${steer}`);
      const frame: number[] = [];
      let last = performance.now();
      const start = last;
      while (performance.now() - start < 6000) {
        await new Promise((res) => requestAnimationFrame(res));
        const now = performance.now();
        frame.push(now - last);
        last = now;
      }
      frame.sort((x, y) => x - y);
      const info = a.renderer.info;
      const mem = (performance as unknown as { memory?: { usedJSHeapSize: number } }).memory;
      return {
        simTimeS: +a.clock.simTime.toFixed(0),
        frameMsP50: +frame[Math.floor(frame.length * 0.5)].toFixed(2),
        frameMsP95: +frame[Math.floor(frame.length * 0.95)].toFixed(2),
        frameMsP99: +frame[Math.floor(frame.length * 0.99)].toFixed(2),
        jsHeapMB: mem ? +(mem.usedJSHeapSize / 1048576).toFixed(1) : null,
        geometries: info.memory?.geometries ?? null,
        textures: info.memory?.textures ?? null,
        droppedSteps: a.clock.droppedSteps,
        speedKn: +(a.boat.physics.speed * 1.944).toFixed(1),
        water: String(a.waterQueryStatus).slice(0, 24),
      };
    }, k % 2 ? -0.7 : 0.7);
    k++;
    if (k % 5 === 0 || Date.now() - t0 >= MINUTES * 60_000) {
      samples.push({ wallS: Math.round((Date.now() - t0) / 1000), ...s });
      console.log('stress', JSON.stringify(samples[samples.length - 1]));
    }
  }
  writeFileSync('docs/stress-10min.json', JSON.stringify(samples, null, 2) + '\n');
  const first = samples[0] as { geometries: number; textures: number; jsHeapMB: number };
  const last = samples[samples.length - 1] as { geometries: number; textures: number; jsHeapMB: number };
  // Bounded resources: no growth in GPU object counts; JS heap within +40 MB of the first sample.
  if (first.geometries !== null) expect(last.geometries).toBeLessThanOrEqual(first.geometries + 2);
  if (first.textures !== null) expect(last.textures).toBeLessThanOrEqual(first.textures + 2);
  if (first.jsHeapMB !== null) expect(last.jsHeapMB).toBeLessThan(first.jsHeapMB + 40);
});
