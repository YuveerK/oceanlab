import { test } from '@playwright/test';

/** Manual diagnostic (OCEANLAB_DIAG=1): boat heave/pitch/load time series with and without wake coupling. */
test('boat/wake coupling diagnostic', async ({ page }) => {
  test.skip(!process.env.OCEANLAB_DIAG, 'set OCEANLAB_DIAG=1');
  test.setTimeout(180_000);
  await page.goto('/?defaults');
  await page.waitForFunction(() => window.__oceanlab?.ready, null, { timeout: 120_000 });
  for (const coupling of [1, 0]) {
    const series = await page.evaluate(async (c) => {
      // eslint-disable-next-line @typescript-eslint/no-explicit-any
      const app = window.__oceanlab!.app as any;
      app.runCommand('sea:calm');
      app.resetSimulation();
      app.boat.query.uWakeCoupling.value = c;
      app.runCommand('throttle:1');
      const out: string[] = [];
      const t0 = performance.now();
      while (performance.now() - t0 < 16000) {
        await new Promise((r) => setTimeout(r, 200));
        const ph = app.boat.physics;
        if (performance.now() - t0 > 9000)
          out.push(
            `${ph.speed.toFixed(1)} y=${ph.state.pos[1].toFixed(3)} p=${((ph.pitch * 180) / Math.PI).toFixed(2)} V=${ph.forces.displacedVolume.toFixed(3)} Fy=${(ph.forces.force[1] / 1000).toFixed(2)} g=${app.wake.solver.uHullGain.value.toFixed(2)}`,
          );
      }
      return out;
    }, coupling);
    console.log(`--- coupling ${coupling}\n${series.join('\n')}`);
  }
});
