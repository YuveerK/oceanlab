import { test, expect, type Page } from '@playwright/test';
import { mkdirSync } from 'node:fs';

/**
 * Validation captures (spec §13): calm / moderate / storm seas, straight, S-turn and stopped wakes.
 * Writes docs/images/*.png. Real-time driven: the simulation advances with wall-clock frames.
 */
const OUT = 'docs/images';

async function boot(page: Page): Promise<void> {
  await page.setViewportSize({ width: 1600, height: 900 });
  await page.goto('/?defaults');
  await page.waitForFunction(() => window.__oceanlab && (window.__oceanlab.ready || window.__oceanlab.error), null, { timeout: 120_000 });
  const err = await page.evaluate(() => window.__oceanlab!.error);
  test.skip(!!err && /WebGPU/.test(err), `No WebGPU: ${err}`);
  expect(err).toBeNull();
  mkdirSync(OUT, { recursive: true });
}

const cmd = (page: Page, c: string) => page.evaluate((s) => window.__oceanlab!.app!.runCommand(s), c);
const shot = (page: Page, name: string) => page.screenshot({ path: `${OUT}/${name}.png` });

test.describe.configure({ timeout: 240_000 });

test('sea states', async ({ page }) => {
  await boot(page);
  for (const sea of ['calm', 'moderate', 'storm']) {
    await cmd(page, `sea:${sea};cam:orbit;view:3.5,0.12,24`);
    await page.waitForTimeout(5000);
    await shot(page, `sea-${sea}`);
  }
});

test('wakes: straight, S-turn, stopped', async ({ page }) => {
  await boot(page);
  await cmd(page, 'sea:gentle;throttle:1;steer:0');
  await page.waitForTimeout(18_000);
  await shot(page, 'wake-straight-follow');
  await cmd(page, 'top:140');
  await page.waitForTimeout(800);
  await shot(page, 'wake-straight-top');
  await cmd(page, 'debug:5');
  await page.waitForTimeout(500);
  await shot(page, 'wake-straight-top-eta');
  await cmd(page, 'debug:0;cam:follow;throttle:0.8');
  for (let i = 0; i < 4; i++) {
    await cmd(page, `steer:${i % 2 ? -1 : 1}`);
    await page.waitForTimeout(6000);
  }
  await cmd(page, 'steer:0;top:160');
  await page.waitForTimeout(800);
  await shot(page, 'wake-sturn-top');
  await cmd(page, 'cam:follow');
  await page.waitForTimeout(1200);
  await shot(page, 'wake-sturn-follow');
  await cmd(page, 'top:160');
  await cmd(page, 'debug:5');
  await page.waitForTimeout(500);
  await shot(page, 'wake-sturn-top-eta');
  await cmd(page, 'debug:0;throttle:0');
  await page.waitForTimeout(12_000);
  await shot(page, 'wake-stopped-top');
  await cmd(page, 'debug:5');
  await page.waitForTimeout(500);
  await shot(page, 'wake-stopped-top-eta');
});
