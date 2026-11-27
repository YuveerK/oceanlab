import { test } from '@playwright/test';
import { writeFileSync } from 'node:fs';

/**
 * Frame-time measurement per quality preset at 2560×1440 and 3840×2160 (improvement plan §10).
 * Photo preset, 35 kn, stern camera, GPU timestamps. Writes docs/bench-resolution.json.
 * Wall-clock frame times are capped by the display refresh; GPU timestamps give work cost.
 */
test.describe.configure({ timeout: 900_000 });

test('resolution / quality matrix', async ({ page }) => {
  const rows: Record<string, unknown>[] = [];
  for (const [w, h] of (process.env.RES === '4k' ? [[3840, 2160]] : [[2560, 1440], [3840, 2160]])) {
    await page.setViewportSize({ width: w, height: h });
    await page.goto('/?defaults&gputime');
    await page.waitForFunction(() => window.__oceanlab && (window.__oceanlab.ready || window.__oceanlab.error), null, { timeout: 120_000 });
    const err = await page.evaluate(() => window.__oceanlab!.error);
    test.skip(!!err, err ?? '');
    const cmd = (c: string) => page.evaluate((s) => window.__oceanlab!.app!.runCommand(s), c);
    await cmd('sea:photo;throttle:1;steer:0;cam:orbit;view:3.14,0.3,16');
    await page.waitForFunction(() => window.__oceanlab!.app!.clock.simTime > 12, null, { timeout: 120_000 });
    for (const q of ['low', 'medium', 'high', 'ultra']) {
      await cmd(`quality:${q}`);
      const r = await page.evaluate(async () => {
        for (let i = 0; i < 60; i++) await new Promise((res) => requestAnimationFrame(res));
        const ts: number[] = [];
        let last = performance.now();
        const t0 = last;
        while (performance.now() - t0 < 5000) {
          await new Promise((res) => requestAnimationFrame(res));
          const now = performance.now();
          ts.push(now - last);
          last = now;
        }
        ts.sort((a, b) => a - b);
        const a = window.__oceanlab!.app as any;
        const mean = ts.reduce((s, x) => s + x, 0) / ts.length;
        return {
          frameMsMean: +mean.toFixed(2),
          frameMsP95: +ts[Math.floor(ts.length * 0.95)].toFixed(2),
          fps: +(1000 / mean).toFixed(0),
          gpuRenderMs: a.gpuRenderMs === null ? null : +a.gpuRenderMs.toFixed(2),
          gpuComputeMs: a.gpuComputeMs === null ? null : +a.gpuComputeMs.toFixed(2),
          pixelRatio: +a.renderer.getPixelRatio().toFixed(2),
          water: String(a.waterQueryStatus),
        };
      });
      rows.push({ resolution: `${w}x${h}`, quality: q, ...r });
      console.log(`perf ${w}x${h} ${q}`, JSON.stringify(r));
    }
  }
  writeFileSync('docs/bench-resolution.json', JSON.stringify(rows, null, 2) + '\n');
});
