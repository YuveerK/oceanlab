import { expect, test } from '@playwright/test';

test('boat stays coupled to water through acceleration, turns, and resets', async ({ page }) => {
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(String(e)));
  page.on('console', (m) => { if (m.type() === 'error') errors.push(m.text()); });
  await page.goto('/?defaults');
  await page.waitForFunction(() => window.__oceanlab?.ready || window.__oceanlab?.error);
  const error = await page.evaluate(() => window.__oceanlab!.error);
  test.skip(!!error && /WebGPU/.test(error), error ?? '');
  expect(error).toBeNull();
  await page.evaluate(() => {
    const app = window.__oceanlab!.app!;
    app.runCommand('sea:calm');
    app.resetSimulation();
    app.runCommand('throttle:1;steer:0');
  });
  await page.waitForFunction(() => window.__oceanlab!.app!.clock.simTime > 12, null, { timeout: 90000 });
  const straight = await page.evaluate(() => {
    const b = window.__oceanlab!.app!.boat!;
    return { speed: b.physics.speed, pitch: b.physics.pitch, roll: b.physics.roll, position: b.physics.state.pos, queries: b.query.completed, failures: b.query.failed, water: b.provider.status() };
  });
  console.log('straight water coupling', straight);
  expect(straight.queries).toBeGreaterThan(5);
  expect(straight.failures).toBe(0);
  expect(straight.speed).toBeGreaterThan(5);
  expect(straight.speed).toBeLessThan(28);
  expect(Math.abs(straight.roll)).toBeLessThan(0.4);
  expect(Math.abs(straight.pitch)).toBeLessThan(0.4);
  const wakeRelief = await page.evaluate(async () => {
    const app = window.__oceanlab!.app!;
    app.clock.paused = true;
    const w = app.wake.solver;
    const buf = new Float32Array(await app.renderer.getArrayBufferAsync(w.debugState.value));
    const foam = new Float32Array(await app.renderer.getArrayBufferAsync(app.wake.foam.debugState.value));
    const p = app.boat!.physics.state.pos;
    let lo = Infinity, hi = -Infinity, churn = 0;
    for (let x = p[0] - 25; x < p[0] - 4; x += w.dx) {
      for (let z = p[2] - 8; z < p[2] + 8; z += w.dx) {
        const ix = ((Math.floor(x / w.dx) % w.n) + w.n) % w.n;
        const iz = ((Math.floor(z / w.dx) % w.n) + w.n) % w.n;
        const h = buf[2 * (iz * w.n + ix)];
        lo = Math.min(lo, h); hi = Math.max(hi, h);
      }
    }
    for (let i = 1; i < foam.length; i += 4) churn = Math.max(churn, foam[i]);
    return { trough: lo, crest: hi, churn };
  });
  console.log('near-wake relief', wakeRelief);
  expect(wakeRelief.crest - wakeRelief.trough).toBeGreaterThan(0.04);
  expect(wakeRelief.crest - wakeRelief.trough).toBeLessThan(2);
  await page.screenshot({ path: 'test-results/screens/boat-water-straight.png' });
  await page.evaluate(() => { window.__oceanlab!.app!.clock.paused = false; });
  await page.evaluate(() => window.__oceanlab!.app!.runCommand('steer:0.6'));
  await page.waitForFunction(() => window.__oceanlab!.app!.clock.simTime > 16, null, { timeout: 60000 });
  const turn = await page.evaluate(() => {
    const b = window.__oceanlab!.app!.boat!.physics;
    return { roll: b.roll, heading: b.heading, speed: b.speed };
  });
  console.log('turn water coupling', turn);
  expect(turn.heading).toBeGreaterThan(0.15);
  expect(Math.abs(turn.roll)).toBeLessThan(0.6);
  await page.screenshot({ path: 'test-results/screens/boat-water-turn.png' });
  const reset = await page.evaluate(() => {
    const app = window.__oceanlab!.app!;
    app.runCommand('sea:moderate;throttle:0;steer:0');
    app.resetSimulation();
    return { latest: app.boat!.query.latest, time: app.boat!.physics.time, cpuChoppiness: app.sampler.choppiness, gpuChoppiness: app.cascades.uChoppiness.value };
  });
  expect(reset.latest).toBeNull();
  expect(reset.time).toBe(0);
  expect(reset.cpuChoppiness).toBe(reset.gpuChoppiness);
  await page.waitForFunction(() => window.__oceanlab!.app!.clock.simTime > 4, null, { timeout: 60000 });
  await page.screenshot({ path: 'test-results/screens/boat-water-waves.png' });
  await page.evaluate(() => window.__oceanlab!.app!.runCommand('throttle:1;steer:0'));
  await page.waitForFunction(() => window.__oceanlab!.app!.clock.simTime > 18, null, { timeout: 90000 });
  await page.evaluate(() => { window.__oceanlab!.app!.clock.paused = true; });
  await page.screenshot({ path: 'test-results/screens/wake-spray-follow.png' });
  await page.evaluate(() => window.__oceanlab!.app!.runCommand('cam:orbit;view:2.2,0.20,13'));
  await page.waitForTimeout(500);
  await page.screenshot({ path: 'test-results/screens/wake-spray-side.png' });
  expect(errors).toEqual([]);
});

test('idle boat stays at rest in calm water (no self-excited wake feedback)', async ({ page }) => {
  await page.goto('/?defaults');
  await page.waitForFunction(() => window.__oceanlab?.ready || window.__oceanlab?.error);
  const error = await page.evaluate(() => window.__oceanlab!.error);
  test.skip(!!error && /WebGPU/.test(error), error ?? '');
  await page.evaluate(() => {
    const app = window.__oceanlab!.app!;
    app.runCommand('sea:calm;throttle:0;steer:0');
    app.resetSimulation();
  });
  // Regression: feeding the hull's own wake back into the wake forcing plane made the idle boat
  // heave until it was thrown clear of the water after ~8 s.
  const r = await page.evaluate(async () => {
    const a = window.__oceanlab!.app!;
    const ph = a.boat!.physics;
    let maxVy = 0;
    let maxPitch = 0;
    let minVolume = 1e9;
    while (a.clock.simTime < 16) {
      await new Promise((res) => requestAnimationFrame(res));
      if (a.clock.simTime < 3) continue;
      maxVy = Math.max(maxVy, Math.abs(ph.state.linvel[1]));
      maxPitch = Math.max(maxPitch, Math.abs(ph.pitch));
      minVolume = Math.min(minVolume, ph.forces.displacedVolume);
    }
    return { maxVy, maxPitchDeg: (maxPitch * 180) / Math.PI, minVolume };
  });
  console.log('idle calm', r);
  expect(r.maxVy).toBeLessThan(0.2);
  expect(r.maxPitchDeg).toBeLessThan(2);
  expect(r.minVolume).toBeGreaterThan(1.0);
});
