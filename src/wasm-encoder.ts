// Whisper's encoder on our own WebAssembly kernels (kernels.ts), from the weights of an int8
// ONNX encoder (encoder_model_quantized.onnx, as Hugging Face's optimum quantizes it).
//
// It computes what the ONNX graph does:
//   log-mel [mels][3000] → conv1 (k 3) → GELU → conv2 (k 3, stride 2) → GELU → [1500][d]
//   + positions → layers (LayerNorm, self-attention; LayerNorm, MLP with GELU) → LayerNorm
// Each linear layer and convolution quantizes its whole input on the fly (DynamicQuantizeLinear:
// uint8, per tensor) and sums in int32 against int8 (or uint8) weights. The convolutions
// become matrix products: each output position's 3 input columns laid out as one row.
//
// Its memory: the weights once, as int8, and the activations of one window.

import { quantParams } from './kernels';
import { readModel } from './onnx';
import { Exec, type Pool } from './pool';
import { GraphWeights, placeWeights, type Linear } from './weights';

const HEAD = 64;

interface Norm {
  gamma: number;
  beta: number;
}

interface Layer {
  selfNorm: Norm;
  q: Linear;
  k: Linear;
  v: Linear;
  out: Linear;
  ffnNorm: Norm;
  fc1: Linear;
  fc2: Linear;
}

const fround = Math.fround;
const pad16 = (n: number) => Math.ceil(n / 16) * 16;

export interface EngineOptions {
  /** Threads it will run on (a Pool's): its memory is then shared, with room for each thread. */
  threads?: number;
}

/** A memory for an engine: shared (with a maximum, as threads need) or not. */
export function engineMemory(bytes: number, shared: boolean): WebAssembly.Memory {
  const pages = Math.ceil(bytes / 65536) + 1;
  return shared ? new WebAssembly.Memory({ initial: pages, maximum: pages, shared: true }) : new WebAssembly.Memory({ initial: pages });
}

export class WasmEncoder {
  readonly memory: WebAssembly.Memory;
  private exec: Exec;
  private readonly scratch: number;
  private readonly scBytes: number;
  readonly d: number;
  readonly mels: number;
  /** Input frames (3000) and output positions (1500). */
  readonly frames: number;
  readonly positions: number;
  private readonly heads: number;
  private readonly ffn: number;
  private readonly eps = 1e-5;
  private readonly qScale: number;
  private readonly conv1: Linear;
  private readonly conv2: Linear;
  private readonly layers: Layer[] = [];
  private readonly finalNorm: Norm;
  private readonly pos: number;
  // Buffers
  private readonly melq: number;
  private readonly x: number;
  private readonly h: number;
  private readonly a: number;
  private readonly q: number;
  private readonly keys: number;
  private readonly values: number;
  private readonly att: number;
  private readonly y: number;
  private readonly f: number;

  /** From an int8 ONNX encoder's bytes (they can be dropped afterwards). */
  constructor(model: Uint8Array, options: EngineOptions = {}) {
    const g = new GraphWeights(readModel(model));
    const positions = g.tensor('embed_positions.weight');
    [this.positions, this.d] = positions.dims;
    this.frames = this.positions * 2;
    const conv1 = g.quantized('/conv1/Conv');
    this.mels = conv1.weights.dims[1];
    this.heads = this.d / HEAD;
    this.ffn = g.tensor('layers.0.fc1.bias').dims[0];
    let layers = 0;
    while (g.has(`layers.${layers}.fc1.bias`)) layers++;
    this.qScale = g.constantInput('/layers.0/self_attn/Mul');
    const { d, ffn, frames, positions: T, mels } = this;
    const k1 = pad16(mels * 3);

    // One memory for everything
    let size = 0;
    const alloc = (bytes: number) => {
      const at = size;
      size += Math.ceil(bytes / 16) * 16;
      return at;
    };
    const conv1At = alloc(d * k1);
    const conv2At = alloc(d * d * 3);
    const biasAt = alloc((2 * d + layers * (5 * d + ffn)) * 4);
    const normAt = alloc((layers * 4 + 2) * d * 4);
    const plan = Array.from({ length: layers }, () => [d * d, d * d, d * d, d * d, ffn * d, d * ffn].map(alloc));
    this.pos = alloc(T * d * 4);
    this.melq = alloc(mels * frames * 2);
    this.x = alloc(Math.max(frames * k1, T * d * 3, T * ffn) * 2);
    this.h = alloc(T * d * 4);
    this.a = alloc(T * d * 4);
    this.q = alloc(T * d * 4);
    this.keys = alloc(T * d * 4);
    this.values = alloc(T * d * 4);
    this.att = alloc(Math.max(T * d * 4, frames * d * 2)); // also conv1's quantized output
    this.y = alloc(T * d * 4);
    this.f = alloc(Math.max(T * ffn, frames * d) * 4); // also conv1's output
    const threads = Math.max(1, options.threads ?? 1);
    const scratch = Exec.scratchBytes(threads, T);
    this.scratch = alloc(scratch.bytes);
    this.scBytes = scratch.scBytes;
    this.memory = engineMemory(size, threads > 1);
    this.exec = new Exec(this.memory, this.scratch, this.scBytes);
    const heap = this.memory.buffer;

    let bias = biasAt;
    const takeBias = (name: string, n: number, scale = 1) => {
      const at = bias;
      const b = g.floats(name);
      const dst = new Float32Array(heap, at, n);
      for (let i = 0; i < n; i++) dst[i] = b[i] * scale;
      bias += n * 4;
      return at;
    };
    let norm = normAt;
    const takeNorm = (name: string): Norm => {
      const gamma = norm;
      new Float32Array(heap, norm, d).set(g.floats(`${name}.weight`));
      new Float32Array(heap, norm + d * 4, d).set(g.floats(`${name}.bias`));
      norm += 2 * d * 4;
      return { gamma, beta: gamma + d * 4 };
    };
    // A MatMul's weights: ONNX's k × n, as n rows of k; its output times `times` (scale and bias)
    const linear = (at: number, prefix: string, biasName: string | null, times = 1): Linear => {
      const { weights, zeroPoint, scale } = g.quantized(prefix);
      const [k, n] = weights.dims;
      const placed = placeWeights(heap, at, weights, zeroPoint, n, k, k, (j, i) => i * n + j);
      return { w: at, n, k, scale: scale * times, zeroPoint: placed.zeroPoint, bias: biasName ? takeBias(biasName, n, times) : 0 };
    };
    // A convolution's weights: [out][in][3], as out rows of in·3 (padded to 16)
    const conv = (at: number, prefix: string, biasName: string, kPadded: number): Linear => {
      const { weights, zeroPoint, scale } = g.quantized(prefix);
      const [n, cin, kw] = weights.dims;
      const placed = placeWeights(heap, at, weights, zeroPoint, n, cin * kw, kPadded, (j, i) => j * cin * kw + i);
      return { w: at, n, k: kPadded, scale, zeroPoint: placed.zeroPoint, bias: takeBias(biasName, n) };
    };
    this.conv1 = conv(conv1At, '/conv1/Conv', 'conv1.bias', k1);
    this.conv2 = conv(conv2At, '/conv2/Conv', 'conv2.bias', d * 3);
    for (let l = 0; l < layers; l++) {
      const w = plan[l];
      const p = `/layers.${l}`;
      const m = `layers.${l}`;
      this.layers.push({
        selfNorm: takeNorm(`${m}.self_attn_layer_norm`),
        // q's scaling (0.125, a power of 2) folded into its scale and bias: exactly the same
        q: linear(w[0], `${p}/self_attn/q_proj/MatMul`, `${m}.self_attn.q_proj.bias`, this.qScale),
        k: linear(w[1], `${p}/self_attn/k_proj/MatMul`, null),
        v: linear(w[2], `${p}/self_attn/v_proj/MatMul`, `${m}.self_attn.v_proj.bias`),
        out: linear(w[3], `${p}/self_attn/out_proj/MatMul`, `${m}.self_attn.out_proj.bias`),
        ffnNorm: takeNorm(`${m}.final_layer_norm`),
        fc1: linear(w[4], `${p}/fc1/MatMul`, `${m}.fc1.bias`),
        fc2: linear(w[5], `${p}/fc2/MatMul`, `${m}.fc2.bias`),
      });
    }
    this.finalNorm = takeNorm('layer_norm');
    new Float32Array(heap, this.pos, T * d).set(g.floats('embed_positions.weight'));
  }

  /** Bytes the encoder holds (its weights and one window's activations). */
  get bytes(): number {
    return this.memory.buffer.byteLength;
  }

  /** Runs on `pool` from now on (made with this memory as its memory `mem`). */
  attach(pool: Pool, mem: number): void {
    this.exec = new Exec(this.memory, this.scratch, this.scBytes, pool, mem);
  }

  /** x[0, n) quantized as DynamicQuantizeLinear does, into this.x (minus the zero point); returns the scale. */
  private quantize(x: number, n: number, out = this.x): number {
    const [lo, hi] = this.exec.minmax(x, n);
    const { scale, zp } = quantParams(lo, hi);
    if (scale === 0) new Int16Array(this.memory.buffer, out, n).fill(0);
    else this.exec.quant(x, n, scale, zp, out);
    return scale;
  }

  private matmul(L: Linear, rows: number, xScale: number, dst: number, dstRow: number, dstHead = 0, x = this.x): void {
    this.exec.qmmRows(x, rows, L.w, L.n, L.k, fround(xScale * L.scale), L.bias, dst, dstRow, dstHead, L.zeroPoint);
  }

  /**
   * The encoder's output for one window's log-mel ([mels][frames]): [frames / 2][d] floats, a
   * view valid until the next run. Whisper was trained on 3000 frames (30 s); fewer (an even
   * number) make a shorter window, as whisper.cpp's audio_ctx does.
   */
  run(mel: Float32Array): Float32Array {
    const { d, ffn, mels, heads } = this;
    const frames = mel.length / mels;
    const T = frames / 2;
    if (!Number.isInteger(T) || frames > this.frames || frames < 2) throw new Error(`encoder: log-mel of ${mel.length} floats, expected ${mels} × an even number of frames up to ${this.frames}`);
    const heap = this.memory.buffer;
    const k = this.exec;

    // conv1: [mels][frames] → [frames][d]
    new Float32Array(heap, this.f, mel.length).set(mel);
    let s = this.quantize(this.f, mels * frames, this.melq);
    const melq = new Int16Array(heap, this.melq, mels * frames);
    const k1 = this.conv1.k;
    const x1 = new Int16Array(heap, this.x, frames * k1);
    x1.fill(0);
    for (let c = 0; c < mels; c++)
      for (let kk = 0; kk < 3; kk++) {
        const col = c * 3 + kk;
        for (let t = 0, src = c * frames + kk - 1; t < frames; t++, src++) if (src >= c * frames && src < (c + 1) * frames) x1[t * k1 + col] = melq[src];
      }
    this.matmul(this.conv1, frames, s, this.f, d * 4, 0);
    k.gelu(this.f, frames * d);

    // conv2 (stride 2): [frames][d] → [T][d]
    s = this.quantize(this.f, frames * d, this.att);
    const q1 = new Int16Array(heap, this.att, frames * d);
    const k2 = d * 3;
    const x2 = new Int16Array(heap, this.x, T * k2);
    for (let t = 0; t < T; t++)
      for (let kk = 0; kk < 3; kk++) {
        const ti = 2 * t + kk - 1;
        const row = t * k2;
        if (ti < 0 || ti >= frames) for (let c = 0; c < d; c++) x2[row + c * 3 + kk] = 0;
        else for (let c = 0, src = ti * d; c < d; c++) x2[row + c * 3 + kk] = q1[src + c];
      }
    this.matmul(this.conv2, T, s, this.h, d * 4, 0);
    k.gelu(this.h, T * d);
    k.add(this.h, this.pos, T * d);

    // layers (keys and values head by head, room for the longest window)
    const headStride = this.positions * HEAD * 4;
    for (const L of this.layers) {
      k.layernorm(this.h, T, d, L.selfNorm.gamma, L.selfNorm.beta, this.eps, this.a);
      s = this.quantize(this.a, T * d);
      this.matmul(L.q, T, s, this.q, d * 4);
      this.matmul(L.k, T, s, this.keys, HEAD * 4, headStride);
      this.matmul(L.v, T, s, this.values, HEAD * 4, headStride);
      k.attendRows(this.q, this.keys, this.values, T, heads, headStride, this.att, T, d * 4);
      s = this.quantize(this.att, T * d);
      this.matmul(L.out, T, s, this.y, d * 4);
      k.add(this.h, this.y, T * d);

      k.layernorm(this.h, T, d, L.ffnNorm.gamma, L.ffnNorm.beta, this.eps, this.a);
      s = this.quantize(this.a, T * d);
      this.matmul(L.fc1, T, s, this.f, ffn * 4);
      k.gelu(this.f, T * ffn);
      s = this.quantize(this.f, T * ffn);
      this.matmul(L.fc2, T, s, this.y, d * 4);
      k.add(this.h, this.y, T * d);
    }
    k.layernorm(this.h, T, d, this.finalNorm.gamma, this.finalNorm.beta, this.eps, this.a);
    return new Float32Array(heap, this.a, T * d);
  }
}
