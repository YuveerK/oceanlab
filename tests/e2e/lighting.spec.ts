import { test, expect } from '@playwright/test';
import { mkdirSync, writeFileSync } from 'node:fs';

/**
 * Lighting / exposure captures (identical state for before/after comparisons): photo sea, sky preset
 * from SKY (default day), lockstep clock, CPU hull water, boat at ~25 kn, paused at step 840 (14 s).
 * Five cameras; writes PNGs plus renderer/lighting state to LIGHT_OUT.
 */
const OUT = process.env.LIGHT_OUT ?? 'docs/images/lighting';
const SKY = process.env.SKY ?? 'day';
const VIEWS: Array<[string, string]> = [
  ['stern-follow', 'cam:orbit;view:3.14,0.22,14'],
  ['overhead', 'top:70'],
  ['waterline', 'cam:orbit;view:1.35,0.04,8'],
  ['front-quarter', 'cam:orbit;view:0.7,0.18,13'],
  ['horizon-low', 'cam:orbit;view:2.4,0.03,22'],
];
test.describe.configure({ timeout: 300_000 });

test('lighting captures', async ({ page }) => {
  await page.setViewportSize({ width: 1600, height: 900 });
  await page.goto('/?defaults' + (process.env.TONEMAP ? '&tonemap=' + process.env.TONEMAP : ''));
  await page.waitForFunction(() => window.__oceanlab && (window.__oceanlab.ready || window.__oceanlab.error), null, { timeout: 120_000 });
  const err = await page.evaluate(() => window.__oceanlab!.error);
  test.skip(!!err, err ?? '');
  await page.addStyleTag({ content: '.hud, .hud-help, .lil-gui { display: none !important; }' });
  mkdirSync(OUT, { recursive: true });
  await page.evaluate((sky) => {
    const a = window.__oceanlab!.app as any;
    a.runCommand(`sea:photo;sky:${sky};throttle:0.75;steer:0;cam:follow;lockstep:1;deterministic:1`);
    a.env.cubeRefreshS = 0;
    a.resetSimulation();
    a.stopAtStep = 840;
  }, SKY);
  await page.waitForFunction(() => (window.__oceanlab!.app as any).clock.paused, null, { timeout: 180_000 });
  for (const [name, c] of VIEWS) {
    await page.evaluate((s) => window.__oceanlab!.app!.runCommand(s), c);
    await page.waitForTimeout(400);
    await page.screenshot({ path: `${OUT}/${SKY}-${name}.png` });
  }
  const state = await page.evaluate(() => {
    const a = window.__oceanlab!.app as any;
    const r = a.renderer;
    return {
      toneMapping: r.toneMapping, exposure: r.toneMappingExposure, outputColorSpace: r.outputColorSpace,
      sunIrradiance: a.env.sunIrradiance.toArray().map((x: number) => +x.toFixed(4)),
      sunDir: a.env.sunDirection.toArray().map((x: number) => +x.toFixed(3)),
      envIntensity: a.scene.environmentIntensity, speedKn: +(a.boat.physics.speed * 1.944).toFixed(1),
    };
  });
  writeFileSync(`${OUT}/${SKY}-state.json`, JSON.stringify(state, null, 2));
  expect(state.speedKn).toBeGreaterThan(5);
});
