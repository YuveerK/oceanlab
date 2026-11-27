/** Small translucent HUD. Only shows measured or simulated quantities. */
export interface HudData {
  fps: number;
  frameMs: number;
  cpuMs: number;
  gpuRenderMs: number | null;
  gpuComputeMs: number | null;
  simTime: number;
  paused: boolean;
  camera: string;
  speedKn: number | null;
  throttle: number | null;
  /** Gear label F/N/R and normalised propeller speed (signed). */
  gear?: string | null;
  propSpeed?: number | null;
  headingDeg: number | null;
  windMs: number;
  windDirDeg: number;
  hsSpectral: number;
  hsRealised: number | null;
  peakPeriod: number;
  nodes: number;
  triangles: number;
  waterQuery: string;
  extra: string[];
}

export class Hud {
  readonly el: HTMLDivElement;
  private visible = true;
  private readonly help: HTMLDivElement;

  constructor(parent: HTMLElement) {
    this.el = document.createElement('div');
    this.el.className = 'hud';
    parent.appendChild(this.el);
    this.help = document.createElement('div');
    this.help.className = 'hud-help';
    this.help.innerHTML =
      '<b>W/S</b> throttle (<b>S</b> brakes to a stop; hold to reverse) · <b>A/D</b> steer · <b>Space</b> neutral · <b>C</b> camera · <b>R</b> reset · <b>P</b> pause · <b>F</b> HUD · <b>click</b> ripple · drag/wheel orbit/zoom · free cam: arrows, Q/E';
    parent.appendChild(this.help);
  }

  toggle(): void {
    this.visible = !this.visible;
    this.el.style.display = this.visible ? '' : 'none';
    this.help.style.display = this.visible ? '' : 'none';
  }

  update(d: HudData): void {
    if (!this.visible) return;
    const f = (v: number, p = 1) => v.toFixed(p);
    const lines = [
      `<span class="k">FPS</span> ${f(d.fps, 0)} <span class="dim">(${f(d.frameMs, 1)} ms frame, ${f(d.cpuMs, 1)} ms CPU${
        d.gpuRenderMs !== null ? `, GPU ${f(d.gpuRenderMs, 2)} render + ${f(d.gpuComputeMs ?? 0, 2)} compute ms` : ''
      })</span>`,
      `<span class="k">Sim</span> ${f(d.simTime, 1)} s${d.paused ? ' <b class="warn">PAUSED</b>' : ''} · <span class="k">Cam</span> ${d.camera}`,
    ];
    if (d.speedKn !== null && d.throttle !== null && d.headingDeg !== null) {
      lines.push(
        `<span class="k">Boat</span> ${f(d.speedKn, 1)} kn · ${d.gear ? `gear <b>${d.gear}</b> · ` : ''}throttle ${f(Math.abs(d.throttle) * 100, 0)}%${d.propSpeed != null ? ` · prop ${f(d.propSpeed * 100, 0)}%` : ''} · hdg ${f(((d.headingDeg % 360) + 360) % 360, 0)}°`,
      );
    }
    lines.push(
      `<span class="k">Wind</span> ${f(d.windMs, 1)} m/s → ${f(((d.windDirDeg % 360) + 360) % 360, 0)}° · <span class="k">Hs</span> ${f(d.hsSpectral, 2)} m (cascades)${
        d.hsRealised !== null ? ` / ${f(d.hsRealised, 2)} m (measured)` : ''
      } · Tp ${f(d.peakPeriod, 1)} s`,
      `<span class="k">Mesh</span> ${d.nodes} patches · ${(d.triangles / 1e6).toFixed(2)} M tris · <span class="k">Query</span> ${d.waterQuery}`,
      ...d.extra.filter(Boolean),
    );
    this.el.innerHTML = lines.join('<br>');
  }
}
