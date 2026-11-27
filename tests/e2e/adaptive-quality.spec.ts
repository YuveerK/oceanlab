import { expect, test } from '@playwright/test';

/**
 * Adaptive quality actually works (improvement-v2 §3A/§3J): with artificial per-frame CPU load
 * pushing frames above 18 ms the preset steps down (3 s hysteresis per step); after the load is
 * removed it steps back up (8 s below 11 ms per step). The fixed physics step is unaffected.
 */
test.describe.configure({ timeout: 240_000 });

test('adaptive quality steps down under load and recovers', async ({ page }) => {
  await page.setViewportSize({ width: 1600, height: 900 });
  await page.goto('/?defaults');
  await page.waitForFunction(() => window.__oceanlab && (window.__oceanlab.ready || window.__oceanlab.error), null, { timeout: 120_000 });
  const err = await page.evaluate(() => window.__oceanlab!.error);
  test.skip(!!err, err ?? '');
  await page.evaluate(() => {
    const a = window.__oceanlab!.app as any;
    a.runCommand('sea:photo;quality:high;autoquality:1;throttle:0.6');
    // 25 ms busy-wait per frame.
    a.__load = () => { const t = performance.now(); while (performance.now() - t < 25) { /* spin */ } };
    a.frameHooks.push(a.__load);
  });
  const down = await page.evaluate(async () => {
    const a = window.__oceanlab!.app as any;
    const seq: string[] = [a.settings.quality];
    const t0 = performance.now();
    while (performance.now() - t0 < 25_000 && a.settings.quality !== 'low') {
      await new Promise((r) => setTimeout(r, 250));
      if (seq[seq.length - 1] !== a.settings.quality) seq.push(a.settings.quality);
    }
    return { seq, nearEnabled: a.wake.nearEnabled, coarseEnabled: a.wake.coarseEnabled, step: a.clock.step };
  });
  console.log('down', JSON.stringify(down));
  expect(down.seq[down.seq.length - 1]).toBe('low');
  expect(down.nearEnabled).toBe(false);
  expect(down.step).toBeCloseTo(1 / 60, 10);
  const up = await page.evaluate(async () => {
    const a = window.__oceanlab!.app as any;
    a.frameHooks.splice(a.frameHooks.indexOf(a.__load), 1);
    const seq: string[] = [a.settings.quality];
    const t0 = performance.now();
    while (performance.now() - t0 < 40_000 && a.settings.quality === 'low') {
      await new Promise((r) => setTimeout(r, 250));
      if (seq[seq.length - 1] !== a.settings.quality) seq.push(a.settings.quality);
    }
    return { seq };
  });
  console.log('up', JSON.stringify(up));
  expect(up.seq.length).toBeGreaterThan(1);
});
