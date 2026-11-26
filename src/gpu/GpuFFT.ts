/**
 * Batched separable 2-D radix-2 Stockham FFT in TSL compute.
 *
 * Mirrors `stockhamStage` in src/ocean/ReferenceFFT.ts exactly (one dispatch per stage,
 * ping-pong between two vec2 storage buffers, no cross-workgroup assumptions). Stage
 * constants (Ns, direction, strides) are baked into each pipeline instead of using
 * uniforms, because several dispatches can share one submission and uniform writes are
 * only visible at submit time.
 *
 * Layout: complex vec2, index = field * N*N + z * N + x. After 2·log2(N) stages (even),
 * the result is back in buffer A.
 */
import { Fn, instanceIndex, instancedArray, uint, vec2 } from 'three/tsl';
import type { ComputeNode, StorageBufferNode } from 'three/webgpu';

export type FFTDirection = 1 | -1; // +1 inverse (e^{+i}), -1 forward (e^{-i})

type Buf = StorageBufferNode<'vec2'>;

/**
 * Twiddle table computed in Float64 on the CPU: entry (Ns + k) = exp(dir·iπk/Ns).
 * Shader sin/cos on some D3D12/FXC paths had ~1e-4 absolute error, which produced
 * 3e-4 relative RMS FFT error at N=512 in the GPU oracle test; the table gives ~1e-7.
 */
function twiddleTable(n: number, dir: FFTDirection): Float32Array {
  const t = new Float32Array(2 * n);
  for (let ns = 1; ns < n; ns <<= 1) {
    for (let k = 0; k < ns; k++) {
      const a = (dir * Math.PI * k) / ns;
      t[2 * (ns + k)] = Math.cos(a);
      t[2 * (ns + k) + 1] = Math.sin(a);
    }
  }
  return t;
}

export class GpuFFT {
  readonly passes: ComputeNode[] = [];
  readonly log2n: number;
  private readonly twiddles: Buf;

  constructor(
    readonly n: number,
    readonly batch: number,
    readonly bufA: Buf,
    readonly bufB: Buf,
    readonly direction: FFTDirection,
  ) {
    this.log2n = Math.round(Math.log2(n));
    if (1 << this.log2n !== n) throw new Error(`GpuFFT: N must be a power of two (${n})`);
    this.twiddles = instancedArray(twiddleTable(n, direction), 'vec2').toReadOnly() as unknown as Buf;
    let src = bufA;
    let dst = bufB;
    for (const vertical of [false, true]) {
      for (let s = 0; s < this.log2n; s++) {
        this.passes.push(this.makeStage(src, dst, 1 << s, vertical));
        [src, dst] = [dst, src];
      }
    }
  }

  private makeStage(src: Buf, dst: Buf, ns: number, vertical: boolean): ComputeNode {
    const n = this.n;
    const half = n >> 1;
    const logHalf = this.log2n - 1;
    const logNs = Math.round(Math.log2(ns));
    const count = (this.batch * n * n) >> 1;
    const twiddles = this.twiddles;

    const kernel = Fn(() => {
      const t = instanceIndex;
      const j = t.bitAnd(uint(half - 1));
      const line = t.shiftRight(uint(logHalf));
      // Horizontal: line = field*N + z, element p at line*N + p.
      // Vertical:   line = field*N + x, element p at field*N*N + p*N + x.
      const field = line.shiftRight(uint(this.log2n));
      const lane = line.bitAnd(uint(n - 1));
      const base = vertical ? field.mul(uint(n * n)).add(lane) : line.mul(uint(n));
      const stride = uint(vertical ? n : 1);

      const k = j.bitAnd(uint(ns - 1));
      const outIdx = j.shiftRight(uint(logNs)).shiftLeft(uint(logNs + 1)).add(k);

      const v0 = src.element(base.add(j.mul(stride))).toVar();
      const x = src.element(base.add(j.add(uint(half)).mul(stride))).toVar();
      const w = twiddles.element(k.add(uint(ns))).toVar();
      const v1 = vec2(x.x.mul(w.x).sub(x.y.mul(w.y)), x.x.mul(w.y).add(x.y.mul(w.x))).toVar();

      dst.element(base.add(outIdx.mul(stride))).assign(v0.add(v1));
      dst.element(base.add(outIdx.add(uint(ns)).mul(stride))).assign(v0.sub(v1));
    });

    const node = kernel().compute(count, [64]);
    node.setName(`fft${this.direction > 0 ? 'Inv' : 'Fwd'}_${vertical ? 'v' : 'h'}${ns}_n${n}`);
    return node;
  }

  dispose(): void {
    for (const p of this.passes) p.dispose();
    this.passes.length = 0;
  }
}
