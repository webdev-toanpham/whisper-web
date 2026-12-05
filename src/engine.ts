// The engine: log-mel, encoder, greedy decoding, for audio of any length (30-second windows
// one after another). It runs in a worker (worker.ts), on several threads when the page is
// cross-origin isolated (a pool of helper workers, pool.ts), else on one.

import { greedy } from './greedy';
import { HOP, SAMPLE_RATE, WINDOW_FRAMES, logMel } from './mel';
import { frameEnergy, isSilent, silenceLevel, splitAudio, type SplitOptions } from './segment';
import { Pool } from './pool';
import { Tokenizer } from './tokenizer';
import { WasmDecoder } from './wasm-decoder';
import { WasmEncoder } from './wasm-encoder';

export interface EngineFiles {
  encoder: Uint8Array;
  decoder: Uint8Array;
  vocab: Record<string, number>;
  addedTokens: Record<string, number>;
  generationConfig: { suppress_tokens?: number[]; begin_suppress_tokens?: number[] };
}

/** Where the time went, for one transcription. */
export interface TranscriptStats {
  audioMs: number;
  windows: number;
  melMs: number;
  encoderMs: number;
  /** The decoder's first steps (the prompt), with the window's cross-attention keys and values. */
  promptMs: number;
  /** Tokens written, and the median time a token took. */
  tokens: number;
  tokenMs: number;
  totalMs: number;
}

/** A stretch of the audio and its text; times in seconds. */
export interface Segment {
  start: number;
  end: number;
  text: string;
}

export interface TranscribeOptions extends SplitOptions {
  /**
   * How long each window is: the audio's length plus this much silence, in seconds (default 1),
   * or 'full': 30 s, as Whisper was trained. Windows of long audio are 30 s either way.
   *
   * On FLEURS (vi, 60 recordings of about 12 s), the default is twice as fast as 'full', with
   * the same accuracy for phowhisper-base and a WER 0.5 points higher for phowhisper-small.
   */
  window?: 'full' | number;
  /** Each segment as soon as it is transcribed (long audio). */
  onSegment?: (segment: Segment) => void;
}

export interface Transcript {
  text: string;
  /** Windows of at most 30 s, cut at pauses; silent ones are left out. */
  segments: Segment[];
  stats: TranscriptStats;
}

/** Threads this page can use: several when cross-origin isolated (SharedArrayBuffer), else one. */
export function canShareMemory(): boolean {
  return typeof SharedArrayBuffer !== 'undefined' && (globalThis as { crossOriginIsolated?: boolean }).crossOriginIsolated === true;
}

const median = (x: number[]) => {
  const s = [...x].sort((a, b) => a - b);
  return s.length ? s[s.length >> 1] : 0;
};

export class Engine {
  readonly threads: number;
  private readonly encoder: WasmEncoder;
  private readonly decoder: WasmDecoder;
  private readonly pool: Pool | null;
  private readonly tokenizer: Tokenizer;
  private readonly generation: EngineFiles['generationConfig'];
  private readonly prompt: number[];

  private constructor(encoder: WasmEncoder, decoder: WasmDecoder, pool: Pool | null, files: EngineFiles) {
    this.encoder = encoder;
    this.decoder = decoder;
    this.pool = pool;
    this.threads = pool?.threads ?? 1;
    this.tokenizer = new Tokenizer(files.vocab, files.addedTokens);
    this.generation = files.generationConfig;
    this.prompt = ['<|startoftranscript|>', '<|vi|>', '<|transcribe|>', '<|notimestamps|>'].map((t) => this.tokenizer.id(t));
  }

  /**
   * `threads` threads (fewer if the page cannot share memory); `spawn` makes a helper worker
   * (helper.ts). `relaxed`: relaxed SIMD's kernels where there are some (default).
   */
  static async create(files: EngineFiles, threads: number, spawn?: () => Worker, relaxed?: boolean): Promise<Engine> {
    const n = canShareMemory() && spawn ? Math.max(1, threads) : 1;
    const encoder = new WasmEncoder(files.encoder, { threads: n, relaxed });
    const decoder = new WasmDecoder(files.decoder, { threads: n, relaxed });
    let pool: Pool | null = null;
    if (n > 1) {
      pool = await Pool.create(n, [encoder.memory, decoder.memory], spawn!);
      encoder.attach(pool, 0);
      decoder.attach(pool, 1);
    }
    return new Engine(encoder, decoder, pool, files);
  }

  /** Bytes the encoder and decoder hold. */
  get bytes(): number {
    return this.encoder.bytes + this.decoder.bytes;
  }

  /** Whether it runs relaxed SIMD's kernels. */
  get relaxed(): boolean {
    return this.encoder.relaxed;
  }

  /** The text of `audio` (16 kHz mono). */
  async transcribe(audio: Float32Array, options: TranscribeOptions = {}): Promise<Transcript> {
    const window = options.window ?? 1;
    const t0 = performance.now();
    const stats: TranscriptStats = { audioMs: (audio.length / 16) | 0, windows: 0, melMs: 0, encoderMs: 0, promptMs: 0, tokens: 0, tokenMs: 0, totalMs: 0 };
    const tokenMs: number[] = [];
    const segments: Segment[] = [];
    const tok = this.tokenizer;
    const energy = frameEnergy(audio);
    const silent = Math.max(silenceLevel(energy, 6), -65);
    for (const span of splitAudio(audio, options, energy)) {
      if (isSilent(energy, span, silent)) continue;
      stats.windows++;
      let t = performance.now();
      const samples = audio.subarray(span.start, span.end);
      // an even number of frames, at most 30 s
      const frames = window === 'full' ? WINDOW_FRAMES : Math.min(WINDOW_FRAMES, Math.max(2, 2 * Math.ceil((samples.length + window * SAMPLE_RATE) / (2 * HOP))));
      const mel = logMel(samples, this.encoder.mels, frames);
      stats.melMs += performance.now() - t;
      t = performance.now();
      const states = this.encoder.run(mel);
      stats.encoderMs += performance.now() - t;
      const tokens = await greedy(
        (ids, first) => {
          const ts = performance.now();
          const logits = first ? this.decoder.start(states, ids) : this.decoder.next(ids[0]);
          const ms = performance.now() - ts;
          if (first) stats.promptMs += ms;
          else tokenMs.push(ms);
          return Promise.resolve(logits);
        },
        { prompt: this.prompt, eot: tok.id('<|endoftext|>'), vocab: tok.size, maxTokens: 220, suppress: this.generation.suppress_tokens, beginSuppress: this.generation.begin_suppress_tokens, firstSpecial: tok.firstSpecial },
      );
      const segment = { start: span.start / SAMPLE_RATE, end: span.end / SAMPLE_RATE, text: tok.decode(tokens).trim() };
      if (!segment.text) continue;
      segments.push(segment);
      options.onSegment?.(segment);
    }
    stats.tokens = tokenMs.length + stats.windows;
    stats.tokenMs = median(tokenMs);
    stats.totalMs = performance.now() - t0;
    return { text: segments.map((s) => s.text).join(' '), segments, stats };
  }

  dispose(): void {
    this.pool?.dispose();
  }
}
