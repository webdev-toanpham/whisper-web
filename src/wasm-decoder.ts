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

import { kernels, type Kernels } from './kernels';
import { floats, int8s, readModel, scalar, uint8s, type OnnxGraph, type OnnxNode, type OnnxTensor } from './onnx';

const HEAD = 64;

/** A linear layer in the kernels' memory: n rows of k int8 weights. */
interface Linear {
  w: number;
  n: number;
  k: number;
  /** The weights' scale (their zero point is 0). */
  scale: number;
  /** Its bias's address, or 0. */
  bias: number;
}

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
  /** Caches: heads × positions × 64 floats each. */
  selfKeys: number;
  selfValues: number;
  crossKeys: number;
  crossValues: number;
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

// ── Reading the ONNX graph ────────────────────────────────────────────────────────────

class GraphWeights {
  private readonly nodes: OnnxNode[] = [];
  private readonly byOutput = new Map<string, OnnxNode>();
  readonly graph: OnnxGraph;

  constructor(graph: OnnxGraph) {
    this.graph = graph;
    const visit = (g: OnnxGraph) => {
      for (const n of g.nodes) {
        this.nodes.push(n);
        for (const o of n.outputs) this.byOutput.set(o, n);
        for (const a of Object.values(n.attributes)) if (a && typeof a === 'object' && 'nodes' in a) visit(a as OnnxGraph);
      }
    };
    visit(graph);
  }

  /** An initializer's possible names: merged models add "_merged_0" (before "_quantized", "_scale"…). */
  private names(name: string): string[] {
    const out = [name, `${name}_merged_0`];
    for (const suffix of ['_quantized', '_scale', '_zero_point'])
      if (name.endsWith(suffix)) out.push(`${name.slice(0, -suffix.length)}_merged_0${suffix}`);
    return out;
  }

  /** An initializer by name. */
  tensor(name: string): OnnxTensor {
    for (const n of this.names(name)) {
      const t = this.graph.initializers.get(n);
      if (t) return t;
    }
    throw new Error(`decoder: no initializer ${name}`);
  }

  hasTensor(name: string): boolean {
    return this.names(name).some((n) => this.graph.initializers.has(n));
  }

  /** A Constant node's value, by its output's name. */
  constant(output: string): number {
    const n = this.byOutput.get(output);
    const t = n?.attributes.value as OnnxTensor | undefined;
    if (!n || n.opType !== 'Constant' || !t) throw new Error(`decoder: no constant ${output}`);
    return scalar(t);
  }

  /** The int8 linear layer whose nodes are named /model/decoder/<path>/MatMul…, with its bias if any. */
  linear(path: string, bias: string | null): { weights: OnnxTensor; scale: number; bias: Float32Array | null } {
    const prefix = `/model/decoder/${path}/MatMul`;
    const mm = this.nodes.find((n) => n.opType === 'MatMulInteger' && n.outputs[0].startsWith(prefix));
    if (!mm) throw new Error(`decoder: no MatMulInteger for ${path}`);
    const weights = this.graph.initializers.get(mm.inputs[1]);
    if (!weights) throw new Error(`decoder: ${path}: weights are not an initializer`);
    const zp = this.graph.initializers.get(mm.inputs[3]);
    if (zp && scalar(zp) !== 0) throw new Error(`decoder: ${path}: weights' zero point is not 0`);
    const mul = this.byOutput.get(`/model/decoder/${path}/MatMul_quant_scales_mul:0`);
    const scaleName = mul?.inputs.find((i) => this.graph.initializers.has(i));
    if (!scaleName) throw new Error(`decoder: ${path}: no weight scale`);
    return { weights, scale: scalar(this.graph.initializers.get(scaleName)!), bias: bias ? floats(this.tensor(bias)) : null };
  }
}

// ── The decoder ───────────────────────────────────────────────────────────────────────

export interface WasmDecoderOptions {
  /** Encoder positions (1500 for 30-second windows). */
  frames?: number;
}

export class WasmDecoder {
  private readonly k: Kernels;
  private readonly memory: WebAssembly.Memory;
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
  // Buffers in the kernels' memory
  private readonly xq: number;
  private readonly y: number;
  private readonly q: number;
  private readonly att: number;
  private readonly sc: number;
  // In JavaScript
  private readonly h: Float32Array;
  private readonly a: Float32Array;
  private readonly f: Float32Array;
  private t = 0;

  /** From an int8 ONNX decoder's bytes (they can be dropped afterwards). */
  constructor(model: Uint8Array, options: WasmDecoderOptions = {}) {
    const g = new GraphWeights(readModel(model));
    const embedTokens = g.tensor('model.decoder.embed_tokens.weight_quantized');
    const embedScale = scalar(g.tensor('model.decoder.embed_tokens.weight_scale'));
    const embedZp = scalar(g.tensor('model.decoder.embed_tokens.weight_zero_point'));
    if (embedZp !== 128) throw new Error(`decoder: embedding zero point ${embedZp}, expected 128`);
    const positions = g.tensor('model.decoder.embed_positions.weight');
    [this.vocab, this.d] = embedTokens.dims;
    this.maxPositions = positions.dims[0];
    this.heads = this.d / HEAD;
    this.frames = options.frames ?? 1500;
    let layers = 0;
    while (g.hasTensor(`model.decoder.layers.${layers}.fc1.bias`)) layers++;
    this.qScale = g.constant('/model/decoder/layers.0/self_attn/Constant_2_output_0');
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
    const plan = { layers: [] as { w: number[]; bias: number[]; caches: number[] }[] };
    for (let l = 0; l < layers; l++) {
      const w = [d * d, d * d, d * d, d * d, d * d, d * d, d * d, d * d, ffn * d, d * ffn].map(alloc);
      const bias = [d, d, d, d, d, d, ffn, d].map((n) => alloc(n * 4));
      const caches = [this.maxPositions, this.maxPositions, this.frames, this.frames].map((n) => alloc(this.heads * n * HEAD * 4));
      plan.layers.push({ w, bias, caches });
    }
    const embedAt = alloc(vocabRows * d);
    this.xq = alloc(Math.max(this.frames * d, ffn) * 2);
    this.y = alloc(Math.max(vocabRows, ffn) * 4);
    this.q = alloc(d * 4);
    this.att = alloc(d * 4);
    this.sc = alloc((Math.max(this.frames, this.maxPositions) + 4) * 4);
    this.memory = new WebAssembly.Memory({ initial: Math.ceil(size / 65536) + 1 });
    this.k = kernels(this.memory);
    const heap = this.memory.buffer;

    // Weights: ONNX's k × n int8 matrices, transposed into n rows of k
    const place = (at: number, path: string, biasName: string | null, biasAt: number): Linear => {
      const { weights, scale, bias } = g.linear(path, biasName);
      const [k, n] = weights.dims;
      const src = int8s(weights);
      const dst = new Int8Array(heap, at, n * k);
      for (let i = 0; i < k; i++) for (let j = 0, s = i * n; j < n; j++) dst[j * k + i] = src[s + j];
      if (bias) new Float32Array(heap, biasAt, n).set(bias);
      return { w: at, n, k, scale, bias: bias ? biasAt : 0 };
    };
    const norm = (name: string): Norm => ({ gamma: floats(g.tensor(`${name}.weight`)).slice(), beta: floats(g.tensor(`${name}.bias`)).slice() });
    for (let l = 0; l < layers; l++) {
      const { w, bias, caches } = plan.layers[l];
      const p = `layers.${l}`;
      const m = `model.decoder.layers.${l}`;
      this.layers.push({
        selfNorm: norm(`${m}.self_attn_layer_norm`),
        q: place(w[0], `${p}/self_attn/q_proj`, `${m}.self_attn.q_proj.bias`, bias[0]),
        k: place(w[1], `${p}/self_attn/k_proj`, null, 0),
        v: place(w[2], `${p}/self_attn/v_proj`, `${m}.self_attn.v_proj.bias`, bias[1]),
        out: place(w[3], `${p}/self_attn/out_proj`, `${m}.self_attn.out_proj.bias`, bias[2]),
        crossNorm: norm(`${m}.encoder_attn_layer_norm`),
        crossQ: place(w[4], `${p}/encoder_attn/q_proj`, `${m}.encoder_attn.q_proj.bias`, bias[3]),
        crossK: place(w[5], `${p}/encoder_attn/k_proj`, null, 0),
        crossV: place(w[6], `${p}/encoder_attn/v_proj`, `${m}.encoder_attn.v_proj.bias`, bias[4]),
        crossOut: place(w[7], `${p}/encoder_attn/out_proj`, `${m}.encoder_attn.out_proj.bias`, bias[5]),
        ffnNorm: norm(`${m}.final_layer_norm`),
        fc1: place(w[8], `${p}/fc1`, `${m}.fc1.bias`, bias[6]),
        fc2: place(w[9], `${p}/fc2`, `${m}.fc2.bias`, bias[7]),
        selfKeys: caches[0],
        selfValues: caches[1],
        crossKeys: caches[2],
        crossValues: caches[3],
      });
    }
    // The embedding: uint8 with zero point 128, so int8 = byte ^ 0x80; extra rows zero.
    const emb = new Int8Array(heap, embedAt, vocabRows * d);
    const src = uint8s(embedTokens);
    for (let i = 0; i < src.length; i++) emb[i] = (src[i] ^ 0x80) << 24 >> 24;
    this.embed = { w: embedAt, n: vocabRows, k: d, scale: embedScale, bias: 0 };
    this.positions = floats(positions).slice();
    this.finalNorm = norm('model.decoder.layer_norm');
    this.h = new Float32Array(d);
    this.a = new Float32Array(d);
    this.f = new Float32Array(ffn);
  }

  get vocabSize(): number {
    return this.vocab;
  }

  /** Bytes the decoder holds (its weights and caches). */
  get bytes(): number {
    return this.memory.buffer.byteLength;
  }

  // ── Steps ─────────────────────────────────────────────────────────────────────────

  /** x (float32, n) quantized into the kernels' memory; returns its scale. */
  private quantizeIn(x: Float32Array, n = x.length): number {
    return quantize(x, n, new Int16Array(this.memory.buffer, this.xq, n));
  }

  /** One row through a linear layer, into `dst` (plain) or a cache (head by head). */
  private linear(layer: Linear, xScale: number, dst: number, dstHead = 0): void {
    this.k.qmm(this.xq, 1, layer.w, layer.n, layer.k, fround(xScale * layer.scale), layer.bias, dst, 0, dstHead);
  }

  private view(at: number, n: number): Float32Array {
    return new Float32Array(this.memory.buffer, at, n);
  }

  /** Starts a window: the encoder's output (frames × d floats), then the prompt. Returns the last position's logits. */
  start(encoderStates: Float32Array, prompt: number[]): Float32Array {
    const { d, frames } = this;
    if (encoderStates.length !== frames * d) throw new Error(`decoder: encoder output of ${encoderStates.length} floats, expected ${frames} × ${d}`);
    const s = quantize(encoderStates, frames * d, new Int16Array(this.memory.buffer, this.xq, frames * d));
    for (const L of this.layers) {
      this.k.qmm(this.xq, frames, L.crossK.w, d, d, fround(s * L.crossK.scale), 0, L.crossKeys, HEAD * 4, frames * HEAD * 4);
      this.k.qmm(this.xq, frames, L.crossV.w, d, d, fround(s * L.crossV.scale), L.crossV.bias, L.crossValues, HEAD * 4, frames * HEAD * 4);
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
    for (let i = 0; i < d; i++) h[i] = fround(row[i] * this.embed.scale) + this.positions[pos * d + i];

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
      this.k.attend(this.q, L.selfKeys, L.selfValues, pos + 1, heads, selfHead, this.att, this.sc);
      s = this.quantizeIn(att);
      this.linear(L.out, s, this.y);
      for (let i = 0; i < d; i++) h[i] += y[i];
      // Cross-attention, on the window's cached keys and values
      layerNorm(h, L.crossNorm, this.eps, a);
      s = this.quantizeIn(a);
      this.linear(L.crossQ, s, this.q);
      for (let i = 0; i < d; i++) q[i] = fround(q[i] * this.qScale);
      this.k.attend(this.q, L.crossKeys, L.crossValues, this.frames, heads, crossHead, this.att, this.sc);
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
    const s = quantizeFine(a, d, new Int16Array(this.memory.buffer, this.xq, d));
    this.linear(this.embed, s, this.y);
    return this.view(this.y, this.vocab).slice();
  }
}
