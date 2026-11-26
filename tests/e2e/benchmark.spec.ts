import { test, expect } from '@playwright/test';
import { mkdirSync, writeFileSync } from 'node:fs';

/**
 * Performance benchmark: runs the scripted straight-run and S-turn scenarios at 1600×900 with GPU
 * timestamp queries and writes test-results/bench.json. Numbers depend on the machine, browser,
 * display refresh rate (frame time is vsync-capped) and headed/headless mode.
 */
for (const scenario of ['straight', 'sturn']) {
  test(`benchmark ${scenario}`, async ({ page }) => {
    test.setTimeout(150_000);
    await page.setViewportSize({ width: 1600, height: 900 });
    await page.goto(`/?defaults&gputime&bench=${scenario}`);
    await page.waitForFunction(() => window.__oceanlab && (window.__oceanlab.ready || window.__oceanlab.error), null, { timeout: 120_000 });
    const err = await page.evaluate(() => window.__oceanlab!.error);
    test.skip(!!err && /WebGPU/.test(err), `No WebGPU: ${err}`);
    await page.waitForFunction(() => window.__oceanlabBench?.result != null, null, { timeout: 120_000 });
    const result = await page.evaluate(() => window.__oceanlabBench!.result);
    mkdirSync('test-results/screens', { recursive: true });
    writeFileSync(`test-results/bench-${scenario}.json`, JSON.stringify(result, null, 2));
    await page.screenshot({ path: `test-results/screens/bench-${scenario}.png` });
    console.log(JSON.stringify(result, null, 2));
    expect(result!.frames).toBeGreaterThan(100);
  });
}
