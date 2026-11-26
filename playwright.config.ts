import { defineConfig } from '@playwright/test';

/**
 * Browser tests run against the Vite dev server.
 *
 * Hardware WebGPU: Playwright's bundled headless shell lacks dxcompiler.dll on Windows, so
 * Dawn cannot create a D3D12 device and the page silently gets SwiftShader or WebGL. We default
 * to the installed Google Chrome channel (OCEANLAB_BROWSER_CHANNEL=chrome|msedge|chromium).
 * Tests print the adapter; SwiftShader results are not hardware evidence.
 */
const channel = process.env.OCEANLAB_BROWSER_CHANNEL ?? 'chrome';

export default defineConfig({
  testDir: 'tests/e2e',
  timeout: 300_000,
  fullyParallel: false,
  workers: 1,
  reporter: [['list']],
  use: {
    baseURL: 'http://localhost:5199',
    channel,
    headless: process.env.OCEANLAB_HEADED !== '1',
    viewport: { width: 1600, height: 900 },
    launchOptions: {
      args: ['--enable-unsafe-webgpu', '--ignore-gpu-blocklist', '--enable-gpu'],
    },
  },
  webServer: {
    command: 'npx vite --port 5199 --strictPort',
    url: 'http://localhost:5199',
    reuseExistingServer: true,
    timeout: 60_000,
  },
});
