// Whisper's encoder and decoder on ONNX Runtime Web, as exported by Hugging Face's
// optimum (and converted for transformers.js): encoder_model.onnx and
// decoder_model_merged.onnx, on WebAssembly or WebGPU.
//
// The decoder keeps its cache between steps: the prompt's step computes the cross-attention
// keys and values (from the encoder's output) once; each later step adds one position to the
// self-attention cache. On WebGPU the cache stays on the GPU (gpu-buffer outputs fed back).

import type { InferenceSession, Tensor } from 'onnxruntime-web';
import { asFloat32, fromHalf, toHalf } from '../src/half';

/** The ONNX Runtime module: which build (wasm, webgpu) is the caller's choice. */
export type Ort = typeof import('onnxruntime-web');
export type Backend = 'wasm' | 'webgpu';

const inputType = (s: InferenceSession, name: string) =>
  (s as unknown as { inputMetadata?: { name: string; type?: string }[] }).inputMetadata?.find((m) => m.name === name)?.type ?? 'float32';

/**
 * Lean sessions keep less memory, for phones: WebGPU buffers are released after each run
 * instead of kept for reuse; the CPU's memory arena and patterns are off; and weights are
 * not prepacked (ONNX Runtime would keep a repacked copy of each MatMul's weights).
 */
export interface SessionMemory {
  lean?: boolean;
}

function sessionOptions(backend: Backend, mem: SessionMemory = {}) {
  return {
    executionProviders: [backend === 'webgpu' && mem.lean ? { name: 'webgpu' as const, storageBufferCacheMode: 'lazyRelease' as const } : backend],
    graphOptimizationLevel: 'all' as const,
    ...(mem.lean ? { enableCpuMemArena: false, enableMemPattern: false, extra: { session: { disable_prepacking: '1' } } } : {}),
  };
}

/** `t` (float32 or float16) as `type`, on the CPU. */
function convert(ort: Ort, t: Tensor, type: string): Tensor {
  if (t.type === type) return t;
  const data = type === 'float16' ? toHalf(t.data as Float32Array) : t.data instanceof Uint16Array ? fromHalf(t.data) : Float32Array.from(t.data as ArrayLike<number>);
  return new ort.Tensor(type as 'float32', data as Float32Array, t.dims);
}

export class Encoder {
  private readonly ort: Ort;
  private readonly session: InferenceSession;
  private readonly mels: number;

  private constructor(ort: Ort, session: InferenceSession, mels: number) {
    this.ort = ort;
    this.session = session;
    this.mels = mels;
  }

  static async create(ort: Ort, model: Uint8Array, backend: Backend, mels: number, frames: number, mem?: SessionMemory): Promise<Encoder> {
    const session = await ort.InferenceSession.create(model, {
      ...sessionOptions(backend, mem),
      freeDimensionOverrides: { batch_size: 1, feature_size: mels, encoder_sequence_length: frames },
    });
    return new Encoder(ort, session, mels);
  }

  /** The encoder's output for one window's log-mel ([mels][frames]), on the CPU. */
  async run(mel: Float32Array): Promise<Tensor> {
    const name = this.session.inputNames[0];
    const input = new this.ort.Tensor('float32', mel, [1, this.mels, mel.length / this.mels]);
    const res = await this.session.run({ [name]: convert(this.ort, input, inputType(this.session, name)) });
    return res[this.session.outputNames[0]];
  }

  release(): Promise<void> {
    return this.session.release();
  }
}

/** The decoder's shape: its layers, and their attention heads and the heads' size. */
export interface DecoderShape {
  layers: number;
  heads: number;
  headDim: number;
}

export class Decoder {
  private past: Record<string, Tensor> = {};
  private encoderStates: Tensor | null = null;
  private readonly pastNames: string[];
  private readonly kvType: string;
  private readonly statesType: string;
  private readonly cacheBranch: boolean;
  private readonly ort: Ort;
  private readonly session: InferenceSession;
  private readonly backend: Backend;
  private readonly shape: DecoderShape;

  private constructor(ort: Ort, session: InferenceSession, backend: Backend, shape: DecoderShape) {
    this.ort = ort;
    this.session = session;
    this.backend = backend;
    this.shape = shape;
    this.pastNames = session.inputNames.filter((n) => n.startsWith('past_key_values.'));
    this.kvType = this.pastNames.length ? inputType(session, this.pastNames[0]) : 'float32';
    this.statesType = inputType(session, 'encoder_hidden_states');
    this.cacheBranch = session.inputNames.includes('use_cache_branch');
  }

  static async create(ort: Ort, model: Uint8Array, backend: Backend, shape: DecoderShape, mem?: SessionMemory): Promise<Decoder> {
    // On WebGPU the cache stays on the GPU. Its outputs are named by optimum's convention
    // (one session only: on a phone, a second one at once does not fit).
    const present = Array.from({ length: shape.layers }, (_, i) => ['decoder', 'encoder'].flatMap((a) => ['key', 'value'].map((kv) => `present.${i}.${a}.${kv}`))).flat();
    const session = await ort.InferenceSession.create(model, {
      ...sessionOptions(backend, mem),
      ...(backend === 'webgpu' ? { preferredOutputLocation: Object.fromEntries(present.map((n) => [n, 'gpu-buffer' as const])) } : {}),
    });
    return new Decoder(ort, session, backend, shape);
  }

  /** Starts a window: the encoder's output, then the prompt. Returns the last position's logits. */
  async start(encoderOutput: Tensor, prompt: number[]): Promise<Float32Array> {
    this.reset();
    this.encoderStates = convert(this.ort, encoderOutput, this.statesType);
    const empty = () => new this.ort.Tensor(this.kvType as 'float32', (this.kvType === 'float16' ? new Uint16Array(0) : new Float32Array(0)) as Float32Array, [1, this.shape.heads, 0, this.shape.headDim]);
    const past = Object.fromEntries(this.pastNames.map((n) => [n, empty()]));
    return this.run(prompt, past, false);
  }

  /** One more token: the next position's logits. */
  next(token: number): Promise<Float32Array> {
    return this.run([token], this.past, true);
  }

  private async run(ids: number[], past: Record<string, Tensor>, cached: boolean): Promise<Float32Array> {
    const feeds: Record<string, Tensor> = {
      input_ids: new this.ort.Tensor('int64', BigInt64Array.from(ids, BigInt), [1, ids.length]),
      encoder_hidden_states: this.encoderStates!,
      ...past,
    };
    if (this.cacheBranch) feeds.use_cache_branch = new this.ort.Tensor('bool', [cached], [1]);
    const res = await this.session.run(feeds);

    const next: Record<string, Tensor> = {};
    for (const name of this.pastNames) {
      const out = res[name.replace('past_key_values', 'present')];
      // The cross-attention cache comes from the prompt's step; later steps' copies are dropped.
      const keep = !cached || name.includes('.decoder.');
      if (keep) next[name] = out;
      else {
        next[name] = past[name];
        if (out !== past[name]) out.dispose();
      }
    }
    if (cached) for (const name of this.pastNames) if (name.includes('.decoder.')) past[name].dispose();
    this.past = next;

    const logits = res.logits;
    const vocab = logits.dims[2];
    const last = (logits.data as Float32Array | Uint16Array).subarray((ids.length - 1) * vocab, ids.length * vocab);
    const row = asFloat32(logits.type, last).slice();
    logits.dispose();
    return row;
  }

  /** Frees the window's cache. */
  reset(): void {
    if (this.backend === 'webgpu') for (const t of Object.values(this.past)) t.dispose();
    this.past = {};
    this.encoderStates = null;
  }

  async release(): Promise<void> {
    this.reset();
    await this.session.release();
  }
}
