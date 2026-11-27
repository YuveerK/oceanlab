import { test } from '@playwright/test';
import { mkdirSync, renameSync } from 'node:fs';

/**
 * Short real-time clips (improvement-v2 §3I): foam advection, curling quarter waves / sheet
 * fragmentation / spray re-entry (stern-quarter close-up), hull–water contact, sun glint and boat
 * reflection. Recorded with Playwright's screencast (VP8 .webm, 1280×720) into docs/videos/.
 * Real-time (not lockstep), so clips differ run to run.
 */
const OUT = 'docs/videos';
test.describe.configure({ timeout: 600_000 });

interface Clip { id: string; setup: string; seconds: number }
const clips: Clip[] = [
  { id: 'foam-advection-overhead', setup: 'sea:photo;throttle:1;steer:0.5;top:35', seconds: 8 },
  { id: 'quarter-waves-sheets', setup: 'sea:photo;throttle:1;steer:0;cam:orbit;view:2.5,0.18,9', seconds: 8 },
  { id: 'hull-contact-waterline', setup: 'sea:photo;throttle:0.8;steer:0;cam:orbit;view:1.4,0.05,7', seconds: 8 },
  { id: 'sun-glint-reflection', setup: 'sea:photo;throttle:0.3;steer:0;cam:orbit;view:0.35,0.12,14', seconds: 8 },
  { id: 'stern-low-wake', setup: 'sea:photo;throttle:1;steer:0;cam:orbit;view:3.14,0.12,13', seconds: 8 },
];

test('record clips', async ({ browser }) => {
  mkdirSync(OUT, { recursive: true });
  for (const c of clips) {
    const ctx = await browser.newContext({ viewport: { width: 1280, height: 720 }, recordVideo: { dir: OUT, size: { width: 1280, height: 720 } } });
    const page = await ctx.newPage();
    await page.goto('/?defaults');
    await page.waitForFunction(() => window.__oceanlab && (window.__oceanlab.ready || window.__oceanlab.error), null, { timeout: 120_000 });
    await page.addStyleTag({ content: '.lil-gui, .hud-help { display: none !important; }' });
    // Get up to speed off-camera, then apply the clip's camera.
    await page.evaluate((s) => { const a = window.__oceanlab!.app!; a.runCommand(s.split(';').filter((p) => !p.startsWith('top') && !p.startsWith('cam') && !p.startsWith('view')).join(';')); }, c.setup);
    await page.waitForFunction(() => window.__oceanlab!.app!.clock.simTime > 11, null, { timeout: 120_000 });
    await page.evaluate((s) => window.__oceanlab!.app!.runCommand(s), c.setup);
    await page.waitForTimeout(c.seconds * 1000);
    const video = page.video();
    await ctx.close();
    if (video) renameSync(await video.path(), `${OUT}/${c.id}.webm`);
  }
});
