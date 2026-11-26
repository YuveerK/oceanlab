import { test, expect } from '@playwright/test';
import { mkdirSync } from 'node:fs';

/**
 * Browser smoke test: the app boots on a real WebGPU adapter (or shows the capability error),
 * renders frames without console errors, and screenshots are saved for visual inspection.
 */
test('app boots and renders', async ({ page }) => {
  const errors: string[] = [];
  page.on('console', (m) => {
    if (m.type() === 'error') errors.push(m.text());
    if (m.type() === 'warning' || m.type() === 'error') console.log(`[browser ${m.type()}] ${m.text()}`);
  });
  page.on('pageerror', (e) => errors.push(String(e)));
  await page.setViewportSize({ width: 1600, height: 900 });
  await page.goto('/?defaults');
  await page.waitForFunction(() => window.__oceanlab && (window.__oceanlab.ready || window.__oceanlab.error), null, { timeout: 120_000 });
  const err = await page.evaluate(() => window.__oceanlab!.error);
  if (err && /WebGPU unavailable/.test((await page.textContent('h1')) ?? '')) {
    test.skip(true, `No WebGPU: ${err}`);
  }
  expect(err).toBeNull();
  await page.waitForTimeout(4000);
  mkdirSync('test-results/screens', { recursive: true });
  await page.screenshot({ path: 'test-results/screens/default.png' });
  const shots = (process.env.OCEANLAB_SHOTS ?? '').split('|').filter(Boolean);
  for (const s of shots) {
    await page.evaluate((cmd) => (window as unknown as { __oceanlabShot?: (c: string) => void }).__oceanlabShot?.(cmd), s);
    await page.waitForTimeout(2500);
    await page.screenshot({ path: `test-results/screens/${s.replace(/[^a-z0-9_-]/gi, '_')}.png` });
  }
  expect(errors, errors.join('\n')).toEqual([]);
});
