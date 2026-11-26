import './style.css';
import { App, CapabilityError } from './app/App';

declare global {
  interface Window {
    __oceanlab?: { app: App | null; ready: boolean; error: string | null };
  }
}

const container = document.getElementById('app')!;
const overlay = document.getElementById('overlay')!;
const status = document.getElementById('overlay-status')!;
window.__oceanlab = { app: null, ready: false, error: null };

function fail(title: string, msg: string): void {
  overlay.classList.remove('hidden');
  const card = overlay.querySelector('.overlay-card')!;
  card.classList.add('error');
  card.querySelector('h1')!.textContent = title;
  status.textContent = msg;
  window.__oceanlab!.error = msg;
}

async function main(): Promise<void> {
  try {
    const app = await App.create(container, (s) => (status.textContent = s));
    app.buildGui();
    app.start();
    window.__oceanlab!.app = app;
    (window as unknown as { __oceanlabShot: (c: string) => void }).__oceanlabShot = (c) => app.runCommand(c);
    window.__oceanlab!.ready = true;
    overlay.classList.add('hidden');
    const bench = new URLSearchParams(location.search).get('bench');
    if (bench) setTimeout(() => app.runCommand(`bench:${bench}`), 1500);
  } catch (e) {
    if (e instanceof CapabilityError) {
      fail(
        'WebGPU unavailable',
        `${e.message}\n\nOceanLab needs a browser with WebGPU enabled (Chrome/Edge 113+, Safari 26+, Firefox 141+ on Windows) and a hardware GPU. Try updating your browser and GPU driver, enabling hardware acceleration, or opening the page over http://localhost.`,
      );
    } else {
      console.error(e);
      fail('Start-up failed', String((e as Error).stack ?? e));
    }
  }
}

void main();
