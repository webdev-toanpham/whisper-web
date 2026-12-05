// Whisper's decoder on our own WebAssembly kernels (kernels.ts), from the weights of an int8
// ONNX decoder (decoder_model_merged_quantized.onnx, as Hugging Face's optimum quantizes it).
//
// ONNX Runtime Web holds such a model several times while it loads it, and on WebAssembly it
// copies the decoder's whole cache in and out at every step (110 MB of cross-attention keys
// and values for whisper-small). Here each weight is held once, as int8, in the kernels'
// memory, and the caches stay where they are written.
//
// It computes what the ONNX graph does: each linear layer quantizes its input on the fly
// (DynamicQuantizeLinear: uint8, per tensor), sums in int32 against int8 weights, then scales
// and adds its bias. One difference: the graph computes the logits in fp32 against the
// dequantized embedding; here the final hidden state is quantized to 12 bits (symmetric),
// so that the logits use the same int8 kernel. With 8 bits, as for the other layers, close
// calls between two tokens sometimes went the other way.

import { floats, readModel, scalar, uint8s } from './onnx';
import { RELAXED_SIMD, quantParams } from './kernels';
import { Exec, type Runner } from './pool';
import { engineMemory, type EngineOptions } from './wasm-encoder';
import { GraphWeights, placeWeights, writeRowSums, type Linear } from './weights';

const HEAD = 64;

interface Norm {
  gamma: Float32Array;
  beta: Float32Array;
}

interface Layer {
  selfNorm: Norm;
  q: Linear;
  k: Linear;
  v: Linear;
  out: Linear;
  crossNorm: Norm;
  crossQ: Linear;
  crossK: Linear;
  crossV: Linear;
  crossOut: Linear;
  ffnNorm: Norm;
  fc1: Linear;
  fc2: Linear;
  /** Caches: heads × positions × 64 floats each; the cross-attention's int8 (and scales) if crossInt8. */
  selfKeys: number;
  selfValues: number;
  crossKeys: number;
  crossValues: number;
  crossKeyScales: number;
  crossValueScales: number;
}

// ── Quantizing as DynamicQuantizeLinear does ──────────────────────────────────────────

const fround = Math.fround;

/** Round half to even (std::nearbyint). */
function roundEven(x: number): number {
  const f = Math.floor(x);
  const d = x - f;
  return d > 0.5 ? f + 1 : d < 0.5 ? f : f % 2 === 0 ? f : f + 1;
}

/**
 * Quantizes x[0, n) to uint8 as DynamicQuantizeLinear does (scale and zero point from its
 * range, 0 included), and writes the values minus the zero point to `out`. Returns the scale.
 */
export function quantize(x: Float32Array, n: number, out: Int16Array): number {
  let lo = 0;
  let hi = 0;
  for (let i = 0; i < n; i++) {
    const v = x[i];
    if (v < lo) lo = v;
    else if (v > hi) hi = v;
  }
  const scale = fround(fround(hi - lo) / 255);
  if (scale === 0) {
    out.fill(0, 0, n);
    return 0;
  }
  const zp = Math.min(255, Math.max(0, roundEven(fround(0 - fround(lo / scale)))));
  for (let i = 0; i < n; i++) out[i] = Math.min(255, Math.max(0, roundEven(fround(x[i] / scale)) + zp)) - zp;
  return scale;
}

/**
 * Quantizes x[0, n) to 12 bits, symmetric (±2047): finer than uint8, and int32 sums of up
 * to 8192 products with int8 weights cannot overflow. Returns the scale.
 */
export function quantizeFine(x: Float32Array, n: number, out: Int16Array): number {
  let max = 0;
  for (let i = 0; i < n; i++) max = Math.max(max, Math.abs(x[i]));
  if (max === 0) {
    out.fill(0, 0, n);
    return 0;
  }
  const scale = fround(max / 2047);
  for (let i = 0; i < n; i++) out[i] = Math.round(x[i] / scale);
  return scale;
}

/**
 * Quantizes x[0, n) as quantize() does, writing q split in two bytes, hi = q >> 7 and
 * lo = q & 127 (for qmmr). Returns the scale and zero point.
 */
export function quantizeSplit(x: Float32Array, n: number, hi: Uint8Array, lo: Uint8Array): { scale: number; zp: number } {
  let min = 0;
  let max = 0;
  for (let i = 0; i < n; i++) {
    const v = x[i];
    if (v < min) min = v;
    else if (v > max) max = v;
  }
  const p = quantParams(min, max);
  if (p.scale === 0) {
    hi.fill(0, 0, n);
    lo.fill(0, 0, n);
    return p;
  }
  for (let i = 0; i < n; i++) {
    const q = Math.min(255, Math.max(0, roundEven(fround(x[i] / p.scale)) + p.zp));
    hi[i] = q >> 7;
    lo[i] = q & 127;
  }
  return p;
}

/** erf, Abramowitz and Stegun 7.1.26 (error under 1.5e-7). */
function erf(x: number): number {
  const s = x < 0 ? -1 : 1;
  const a = Math.abs(x);
  const t = 1 / (1 + 0.3275911 * a);
  const y = 1 - ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-a * a);
  return s * y;
}

function layerNorm(x: Float32Array, norm: Norm, eps: number, out: Float32Array): void {
  const n = x.length;
  let mean = 0;
  for (let i = 0; i < n; i++) mean += x[i];
  mean /= n;
  let variance = 0;
  for (let i = 0; i < n; i++) variance += (x[i] - mean) ** 2;
  const inv = 1 / Math.sqrt(variance / n + eps);
  for (let i = 0; i < n; i++) out[i] = (x[i] - mean) * inv * norm.gamma[i] + norm.beta[i];
}

// ── The decoder ───────────────────────────────────────────────────────────────────────

export interface WasmDecoderOptions {
  /** Encoder positions (1500 for 30-second windows). */
  frames?: number;
  /** Positions the self-attention cache holds: the prompt and the tokens written (256). */
  positions?: number;
  /**
   * The cross-attention's keys and values as int8, a scale per row (default): a quarter of the
   * memory (110 MB → 28 MB for small), the same transcripts on FLEURS. false: float32.
   */
  crossInt8?: boolean;
}

export class WasmDecoder {
  readonly memory: WebAssembly.Memory;
  private exec: Exec;
  private readonly scratch: number;
  private readonly scBytes: number;
  private readonly layers: Layer[] = [];
  private readonly d: number;
  private readonly heads: number;
  private readonly vocab: number;
  private readonly maxPositions: number;
  private readonly frames: number;
  private readonly eps: number;
  private readonly qScale: number;
  private readonly finalNorm: Norm;
  private readonly positions: Float32Array;
  private readonly embed: Linear;
  private readonly embedZero: number;
  private readonly relaxed: boolean;
  private readonly crossInt8: boolean;
  /** float32 room for one cross-attention cache, before rowquant (crossInt8). */
  private readonly crossTemp: number;
  /** Activations' room: int16 (qmm), or two byte arrays of xElems (qmmr), and their zero point. */
  private readonly xElems: number;
  private zx = 0;
  // Buffers in the kernels' memory
  private readonly xq: number;
  private readonly y: number;
  private readonly q: number;
  private readonly att: number;
  // In JavaScript
  private readonly h: Float32Array;
  private readonly a: Float32Array;
  private readonly f: Float32Array;
  private t = 0;
  /** Encoder positions in this window. */
  private windowFrames = 0;

  /** From an int8 ONNX decoder's bytes (they can be dropped afterwards). */
  constructor(model: Uint8Array, options: WasmDecoderOptions & EngineOptions = {}) {
    const g = new GraphWeights(readModel(model));
    const embedTokens = g.tensor('model.decoder.embed_tokens.weight_quantized');
    const embedScale = scalar(g.tensor('model.decoder.embed_tokens.weight_scale'));
    // uint8, stored as int8 (byte − 128), so its zero point becomes zp − 128
    this.embedZero = scalar(g.tensor('model.decoder.embed_tokens.weight_zero_point')) - 128;
    const positions = g.tensor('model.decoder.embed_positions.weight');
    [this.vocab, this.d] = embedTokens.dims;
    this.maxPositions = Math.min(positions.dims[0], options.positions ?? 256);
    this.heads = this.d / HEAD;
    this.frames = options.frames ?? 1500;
    let layers = 0;
    while (g.has(`model.decoder.layers.${layers}.fc1.bias`)) layers++;
    this.qScale = g.constantInput('/model/decoder/layers.0/self_attn/Mul');
    this.eps = 1e-5;

    // Sizes, then one memory for everything
    const d = this.d;
    const vocabRows = Math.ceil(this.vocab / 4) * 4;
    const ffn = g.tensor('model.decoder.layers.0.fc1.bias').dims[0];
    let size = 0;
    const alloc = (bytes: number) => {
      const at = size;
      size += Math.ceil(bytes / 16) * 16;
      return at;
    };
    this.crossInt8 = options.crossInt8 ?? true;
    const plan = { layers: [] as { w: number[]; bias: number[]; caches: number[]; sums: number[] }[] };
    for (let l = 0; l < layers; l++) {
      const w = [d * d, d * d, d * d, d * d, d * d, d * d, d * d, d * d, ffn * d, d * ffn].map(alloc);
      const bias = [d, d, d, d, d, d, ffn, d].map((n) => alloc(n * 4));
      const self = [this.maxPositions, this.maxPositions].map((n) => alloc(this.heads * n * HEAD * 4));
      const rows = this.heads * this.frames;
      const cross = this.crossInt8 ? [rows * HEAD, rows * HEAD, rows * 4, rows * 4].map(alloc) : [rows * HEAD * 4, rows * HEAD * 4].map(alloc).concat([0, 0]);
      const sums = [d, d, d, d, d, d, d, d, ffn, d].map((n) => alloc(n * 4));
      plan.layers.push({ w, bias, caches: [...self, ...cross], sums });
    }
    this.crossTemp = this.crossInt8 ? alloc(this.heads * this.frames * HEAD * 4) : 0;
    const embedAt = alloc(vocabRows * d);
    const embedSums = alloc(vocabRows * 4);
    this.xElems = Math.max(this.frames * d, ffn);
    this.xq = alloc(this.xElems * 2);
    this.y = alloc(Math.max(vocabRows, ffn) * 4);
    this.q = alloc(d * 4);
    this.att = alloc(d * 4);
    const threads = Math.max(1, options.threads ?? 1);
    const scratch = Exec.scratchBytes(threads, Math.max(this.frames, this.maxPositions));
    this.scratch = alloc(scratch.bytes);
    this.scBytes = scratch.scBytes;
    this.memory = engineMemory(size, threads > 1);
    this.exec = new Exec(this.memory, this.scratch, this.scBytes);
    this.relaxed = (options.relaxed ?? RELAXED_SIMD) && this.exec.relaxed;
    const heap = this.memory.buffer;

    // Weights: ONNX's k × n int8 matrices, transposed into n rows of k
    const place = (at: number, path: string, biasName: string | null, biasAt: number, sumsAt: number): Linear => {
      const { weights, zeroPoint, scale } = g.quantized(`/model/decoder/${path}/MatMul`);
      const [k, n] = weights.dims;
      const placed = placeWeights(heap, at, weights, zeroPoint, n, k, k, (j, i) => i * n + j);
      if (biasName) new Float32Array(heap, biasAt, n).set(floats(g.tensor(biasName)));
      return { w: at, n, k, scale, zeroPoint: placed.zeroPoint, bias: biasName ? biasAt : 0, wsum: writeRowSums(heap, at, n, k, sumsAt) };
    };
    const norm = (name: string): Norm => ({ gamma: floats(g.tensor(`${name}.weight`)).slice(), beta: floats(g.tensor(`${name}.bias`)).slice() });
    for (let l = 0; l < layers; l++) {
      const { w, bias, caches, sums } = plan.layers[l];
      const p = `layers.${l}`;
      const m = `model.decoder.layers.${l}`;
      this.layers.push({
        selfNorm: norm(`${m}.self_attn_layer_norm`),
        q: place(w[0], `${p}/self_attn/q_proj`, `${m}.self_attn.q_proj.bias`, bias[0], sums[0]),
        k: place(w[1], `${p}/self_attn/k_proj`, null, 0, sums[1]),
        v: place(w[2], `${p}/self_attn/v_proj`, `${m}.self_attn.v_proj.bias`, bias[1], sums[2]),
        out: place(w[3], `${p}/self_attn/out_proj`, `${m}.self_attn.out_proj.bias`, bias[2], sums[3]),
        crossNorm: norm(`${m}.encoder_attn_layer_norm`),
        crossQ: place(w[4], `${p}/encoder_attn/q_proj`, `${m}.encoder_attn.q_proj.bias`, bias[3], sums[4]),
        crossK: place(w[5], `${p}/encoder_attn/k_proj`, null, 0, sums[5]),
        crossV: place(w[6], `${p}/encoder_attn/v_proj`, `${m}.encoder_attn.v_proj.bias`, bias[4], sums[6]),
        crossOut: place(w[7], `${p}/encoder_attn/out_proj`, `${m}.encoder_attn.out_proj.bias`, bias[5], sums[7]),
        ffnNorm: norm(`${m}.final_layer_norm`),
        fc1: place(w[8], `${p}/fc1`, `${m}.fc1.bias`, bias[6], sums[8]),
        fc2: place(w[9], `${p}/fc2`, `${m}.fc2.bias`, bias[7], sums[9]),
        selfKeys: caches[0],
        selfValues: caches[1],
        crossKeys: caches[2],
        crossValues: caches[3],
        crossKeyScales: caches[4],
        crossValueScales: caches[5],
      });
    }
    // The embedding: int8 = byte − 128 (byte ^ 0x80); extra rows zero.
    const emb = new Int8Array(heap, embedAt, vocabRows * d);
    const src = uint8s(embedTokens);
    for (let i = 0; i < src.length; i++) emb[i] = (src[i] ^ 0x80) << 24 >> 24;
    this.embed = { w: embedAt, n: vocabRows, k: d, scale: embedScale, zeroPoint: this.embedZero, bias: 0, wsum: writeRowSums(heap, embedAt, vocabRows, d, embedSums) };
    this.positions = floats(positions).slice();
    this.finalNorm = norm('model.decoder.layer_norm');
    this.h = new Float32Array(d);
    this.a = new Float32Array(d);
    this.f = new Float32Array(ffn);
  }

  get vocabSize(): number {
    return this.vocab;
  }

  /** Its layers, attention heads and heads' size. */
  get shape(): { layers: number; heads: number; headDim: number } {
    return { layers: this.layers.length, heads: this.heads, headDim: HEAD };
  }

  /** Bytes the decoder holds (its weights and caches). */
  get bytes(): number {
    return this.memory.buffer.byteLength;
  }

  // ── Steps ─────────────────────────────────────────────────────────────────────────

  /** x (float32, n) quantized into the kernels' memory; returns its scale. */
  private quantizeIn(x: Float32Array, n = x.length): number {
    if (!this.relaxed) return quantize(x, n, new Int16Array(this.memory.buffer, this.xq, n));
    const p = quantizeSplit(x, n, new Uint8Array(this.memory.buffer, this.xq, n), new Uint8Array(this.memory.buffer, this.xq + this.xElems, n));
    this.zx = p.zp;
    return p.scale;
  }

  /** Runs on `pool` from now on (made with this memory as its memory `mem`). */
  attach(pool: Runner, mem: number): void {
    this.exec = new Exec(this.memory, this.scratch, this.scBytes, pool, mem);
  }

  /** One row through a linear layer, into `dst` (plain) or a cache (head by head). */
  private linear(layer: Linear, xScale: number, dst: number, dstHead = 0): void {
    const scale = fround(xScale * layer.scale);
    if (this.relaxed) this.exec.qmmColsR(this.xq, this.xq + this.xElems, 1, layer.w, layer.n, layer.k, scale, layer.bias, dst, 0, dstHead, layer.zeroPoint, this.zx, layer.wsum, 7);
    else this.exec.qmmCols(this.xq, 1, layer.w, layer.n, layer.k, scale, layer.bias, dst, 0, dstHead, layer.zeroPoint);
  }

  private view(at: number, n: number): Float32Array {
    return new Float32Array(this.memory.buffer, at, n);
  }

  /** Starts a window: the encoder's output (positions × d floats), then the prompt. Returns the last position's logits. */
  start(encoderStates: Float32Array, prompt: number[]): Float32Array {
    const { d } = this;
    const frames = encoderStates.length / d;
    if (!Number.isInteger(frames) || frames > this.frames || frames < 1) throw new Error(`decoder: encoder output of ${encoderStates.length} floats, expected up to ${this.frames} × ${d}`);
    this.windowFrames = frames;
    const s = this.quantizeIn(encoderStates, frames * d);
    const head = this.frames * HEAD * 4;
    for (const L of this.layers) {
      for (const [P, cache, scales] of [[L.crossK, L.crossKeys, L.crossKeyScales], [L.crossV, L.crossValues, L.crossValueScales]] as const) {
        const scale = fround(s * P.scale);
        const dst = this.crossInt8 ? this.crossTemp : cache;
        if (this.relaxed) this.exec.qmmRowsR(this.xq, this.xq + this.xElems, frames, P.w, d, d, scale, P.bias, dst, HEAD * 4, head, P.zeroPoint, this.zx, P.wsum, 7);
        else this.exec.qmmRows(this.xq, frames, P.w, d, d, scale, P.bias, dst, HEAD * 4, head, P.zeroPoint);
        if (this.crossInt8) for (let h = 0; h < this.heads; h++) this.exec.rowquant(dst + h * head, frames, cache + h * this.frames * HEAD, scales + h * this.frames * 4);
      }
    }
    this.t = 0;
    let logits: Float32Array | null = null;
    for (const [i, token] of prompt.entries()) logits = this.step(token, i === prompt.length - 1);
    return logits!;
  }

  /** One more token: the next position's logits. */
  next(token: number): Float32Array {
    return this.step(token, true)!;
  }

  private step(token: number, withLogits: boolean): Float32Array | null {
    const { d, heads, h, a, f } = this;
    const pos = this.t;
    if (pos >= this.maxPositions) throw new Error('decoder: too many tokens');
    // The token's embedding, dequantized, and its position's
    const row = new Int8Array(this.memory.buffer, this.embed.w + token * d, d);
    for (let i = 0; i < d; i++) h[i] = fround((row[i] - this.embedZero) * this.embed.scale) + this.positions[pos * d + i];

    const y = this.view(this.y, Math.max(d, f.length));
    const q = this.view(this.q, d);
    const att = this.view(this.att, d);
    const selfHead = this.maxPositions * HEAD * 4;
    const crossHead = this.frames * HEAD * 4;
    for (const L of this.layers) {
      // Self-attention, its keys and values cached at this position
      layerNorm(h, L.selfNorm, this.eps, a);
      let s = this.quantizeIn(a);
      this.linear(L.q, s, this.q);
      for (let i = 0; i < d; i++) q[i] = fround(q[i] * this.qScale);
      this.linear(L.k, s, L.selfKeys + pos * HEAD * 4, selfHead);
      this.linear(L.v, s, L.selfValues + pos * HEAD * 4, selfHead);
      this.exec.attendHeads(this.q, L.selfKeys, L.selfValues, pos + 1, heads, selfHead, this.att);
      s = this.quantizeIn(att);
      this.linear(L.out, s, this.y);
      for (let i = 0; i < d; i++) h[i] += y[i];
      // Cross-attention, on the window's cached keys and values
      layerNorm(h, L.crossNorm, this.eps, a);
      s = this.quantizeIn(a);
      this.linear(L.crossQ, s, this.q);
      for (let i = 0; i < d; i++) q[i] = fround(q[i] * this.qScale);
      if (this.crossInt8) this.exec.attendHeads8(this.q, L.crossKeys, L.crossKeyScales, L.crossValues, L.crossValueScales, this.windowFrames, heads, this.frames * HEAD, this.frames * 4, this.att);
      else this.exec.attendHeads(this.q, L.crossKeys, L.crossValues, this.windowFrames, heads, crossHead, this.att);
      s = this.quantizeIn(att);
      this.linear(L.crossOut, s, this.y);
      for (let i = 0; i < d; i++) h[i] += y[i];
      // Feed-forward, GELU (erf)
      layerNorm(h, L.ffnNorm, this.eps, a);
      s = this.quantizeIn(a);
      this.linear(L.fc1, s, this.y);
      const n = f.length;
      for (let i = 0; i < n; i++) {
        const x = y[i];
        f[i] = x * 0.5 * (1 + erf(x / Math.SQRT2));
      }
      s = this.quantizeIn(f);
      this.linear(L.fc2, s, this.y);
      for (let i = 0; i < d; i++) h[i] += y[i];
    }
    this.t++;
    if (!withLogits) return null;
    layerNorm(h, this.finalNorm, this.eps, a);
    // the logits: 12 bits (zero point 2047), the embedding's zero point taken away by the kernel
    const xs = new Int16Array(this.memory.buffer, this.xq, d);
    const s = quantizeFine(a, d, xs);
    const E = this.embed;
    const scale = fround(s * E.scale);
    if (this.relaxed) {
      const hi = new Uint8Array(this.memory.buffer, this.xq + this.xElems, d);
      const lo = new Uint8Array(this.memory.buffer, this.xq + this.xElems + d, d);
      for (let i = 0; i < d; i++) {
        const q = xs[i] + 2047;
        hi[i] = q >> 7;
        lo[i] = q & 127;
      }
      this.exec.qmmColsR(this.xq + this.xElems, this.xq + this.xElems + d, 1, E.w, E.n, E.k, scale, 0, this.y, 0, 0, E.zeroPoint, 2047, E.wsum, 7);
    } else this.exec.qmmCols(this.xq, 1, E.w, E.n, E.k, scale, 0, this.y, 0, 0, E.zeroPoint);
    const logits = this.view(this.y, this.vocab).slice();
    return logits;
  }
}
