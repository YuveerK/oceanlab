import { expect, test } from '@playwright/test';

interface R {
  name: string;
  status: 'pass' | 'fail' | 'skip';
  detail: string;
}

test('GPU numerical tests (FFT oracle, solver parity)', async ({ page }) => {
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(String(e)));
  page.on('console', (m) => {
    if (m.type() === 'error') errors.push(m.text());
  });
  await page.goto('/gputest.html');
  await page.waitForFunction(() => window.__oceanlabGpuTests?.done === true, null, { timeout: 170_000 });
  const res = await page.evaluate(() => window.__oceanlabGpuTests!);
  console.log(`adapter: ${res.adapter}`);
  for (const r of res.results as R[]) console.log(`[${r.status}] ${r.name}: ${r.detail}`);
  const gallery = page.locator('#gallery');
  if ((await gallery.locator('figure').count()) > 0) await gallery.screenshot({ path: 'test-results/screens/kelvin.png' });
  if (errors.length) console.log('page errors:\n' + errors.join('\n'));
  const skipped = (res.results as R[]).find((r) => r.status === 'skip');
  test.skip(!!skipped, skipped ? `GPU tests skipped: ${skipped.detail}` : '');
  expect((res.results as R[]).filter((r) => r.status === 'fail')).toEqual([]);
  expect(errors.filter((e) => /error/i.test(e) && !/favicon/.test(e))).toEqual([]);
});
