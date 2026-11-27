import { test } from '@playwright/test';
import { writeFileSync } from 'node:fs';

/**
 * Per-subsystem cost (improvement-v2 §3J). Photo sea, 35 kn, stern camera, 2560×1440. Each row
 * changes one thing against the full `high` configuration and records wall-clock frame time
 * percentiles, CPU time, GPU render/compute timestamps, fixed steps per frame, water-query age and
 * the share of frames on the CPU fallback. Writes docs/bench-subsystems.json.
 *
 * GPU timestamps cover render and compute passes only; the gap to wall-clock time is investigated
 * by the `no-render` row (loop + compositor + query readback with no scene rendering at all) and
 * the `no-msaa` row.
 */
test.describe.configure({ timeout: 900_000 });

interface Variant { id: string; apply: string; url?: string }
const variants: Variant[] = [
  { id: 'full (high)', apply: '' },
  { id: 'near-field off', apply: 'a.wake.nearEnabled = false;' },
  { id: 'far-wake off', apply: 'a.wake.coarseEnabled = false;' },
  { id: 'foam semi-Lagrangian', apply: "a.wake.foam.scheme = 'semi-lagrangian';" },
  { id: 'reflection content off', apply: 'a.mirrorCamera.layers.set(31);' },
  { id: 'spray off', apply: 'a.spray.spray.enabled = false; a.spray.spray.sprite.visible = false;' },
  { id: 'no-msaa', apply: '', url: '&noaa' },
  { id: 'no-render (loop+compositor only)', apply: 'a.renderEnabled = false;' },
];

test('per-subsystem cost', async ({ page }) => {
  await page.setViewportSize({ width: 2560, height: 1440 });
  const rows: Record<string, unknown>[] = [];
  const only = process.env.VARIANTS?.split('|');
  for (const v of variants.filter((x) => !only || only.includes(x.id))) {
    await page.goto('/?defaults&gputime' + (v.url ?? ''));
    await page.waitForFunction(() => window.__oceanlab && (window.__oceanlab.ready || window.__oceanlab.error), null, { timeout: 120_000 });
    const err = await page.evaluate(() => window.__oceanlab!.error);
    test.skip(!!err, err ?? '');
    await page.evaluate(() => window.__oceanlab!.app!.runCommand('sea:photo;quality:high;throttle:1;steer:0;cam:orbit;view:3.14,0.3,16'));
    await page.waitForFunction(() => window.__oceanlab!.app!.clock.simTime > 12, null, { timeout: 120_000 });
    const r = await page.evaluate(async (apply) => {
      const a = window.__oceanlab!.app as any;
      new Function('a', apply)(a);
      for (let i = 0; i < 60; i++) await new Promise((res) => requestAnimationFrame(res));
      const frame: number[] = [];
      let cpu = 0, steps = 0, fallback = 0, age = 0, ageN = 0;
      let last = performance.now();
      const t0 = last;
      const s0 = a.clock.stepIndex;
      while (performance.now() - t0 < 6000) {
        await new Promise((res) => requestAnimationFrame(res));
        const now = performance.now();
        frame.push(now - last);
        last = now;
        cpu += a.cpuMs;
        const q = String(a.waterQueryStatus);
        if (!q.startsWith('GPU')) fallback++;
        const m = q.match(/age (\d+) ms/);
        if (m) { age += Number(m[1]); ageN++; }
      }
      steps = a.clock.stepIndex - s0;
      const sorted = [...frame].sort((x, y) => x - y);
      const pct = (p: number) => sorted[Math.min(sorted.length - 1, Math.floor(sorted.length * p))];
      const mean = frame.reduce((x, y) => x + y, 0) / frame.length;
      return {
        fps: +(1000 / mean).toFixed(1),
        frameMsP50: +pct(0.5).toFixed(2), frameMsP95: +pct(0.95).toFixed(2), frameMsP99: +pct(0.99).toFixed(2),
        cpuMs: +(cpu / frame.length).toFixed(2),
        gpuRenderMs: a.gpuRenderMs === null ? null : +a.gpuRenderMs.toFixed(2),
        gpuComputeMs: a.gpuComputeMs === null ? null : +a.gpuComputeMs.toFixed(2),
        stepsPerFrame: +(steps / frame.length).toFixed(2),
        queryAgeMs: ageN ? +(age / ageN).toFixed(0) : null,
        fallbackPct: +((100 * fallback) / frame.length).toFixed(1),
        gpuMemoryMB: +a.gpuMemoryMB().toFixed(0),
        internalResolution: `${a.renderer.domElement.width}x${a.renderer.domElement.height}`,
      };
    }, v.apply);
    rows.push({ variant: v.id, ...r });
    console.log('subsystem', v.id, JSON.stringify(r));
  }
  if (!only) writeFileSync('docs/bench-subsystems.json', JSON.stringify(rows, null, 2) + '\n');
});
