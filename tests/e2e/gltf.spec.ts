import { expect, test } from '@playwright/test';

/** Optional GLTF hull: loaded, refitted to the 6 m hydrodynamic hull, procedural visual hidden. */
test('GLTF boat is fitted to the hydrodynamic hull', async ({ page }) => {
  await page.goto('/?defaults&boat=/tests/fixtures/testbox.gltf');
  await page.waitForFunction(() => window.__oceanlab?.ready || window.__oceanlab?.error);
  const error = await page.evaluate(() => window.__oceanlab!.error);
  test.skip(!!error && /WebGPU/.test(error), error ?? '');
  await page.waitForFunction(() => !!(window.__oceanlab!.app as any).boat.mesh.getObjectByName('gltfBoat'), null, { timeout: 30_000 });
  const r = await page.evaluate(() => {
    const boat = (window.__oceanlab!.app as any).boat.mesh;
    boat.updateMatrixWorld(true);
    const inv = boat.matrixWorld.clone().invert();
    const g = boat.getObjectByName('gltfBoat');
    const b = { minX: 1e9, maxX: -1e9, minY: 1e9, minZ: 1e9, maxZ: -1e9 };
    g.traverse((o: any) => {
      if (!o.isMesh) return;
      o.geometry.computeBoundingBox();
      const bb = o.geometry.boundingBox.clone().applyMatrix4(inv.clone().multiply(o.matrixWorld));
      b.minX = Math.min(b.minX, bb.min.x); b.maxX = Math.max(b.maxX, bb.max.x); b.minY = Math.min(b.minY, bb.min.y);
      b.minZ = Math.min(b.minZ, bb.min.z); b.maxZ = Math.max(b.maxZ, bb.max.z);
    });
    const proceduralHidden = boat.children.filter((c: any) => c.name !== 'gltfBoat').every((c: any) => !c.visible);
    return { ...b, proceduralHidden };
  });
  expect(r.minX).toBeCloseTo(-3, 2);
  expect(r.maxX).toBeCloseTo(3, 2);
  expect(r.minY).toBeCloseTo(0, 2);
  expect(r.minZ).toBeCloseTo(-r.maxZ, 2);
  expect(r.proceduralHidden).toBe(true);
});
