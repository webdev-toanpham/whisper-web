// whisper-web: Vietnamese speech recognition in the browser (PhoWhisper), on our own WebAssembly
// kernels: no server, no ONNX Runtime. The engine runs in a worker, on several threads when
// the page is cross-origin isolated.
//
//   const whisper = await Whisper.load({ model: 'phowhisper-base' });
//   const { text, segments } = await whisper.transcribe(await decodeAudio(file));

export { decodeAudio } from './audio';
import type { Segment, TranscribeOptions, Transcript, TranscriptStats } from './engine';
import { MODELS, type ModelFiles, type ModelName } from './models';
import type { WorkerRequest, WorkerResponse } from './worker';

export { MODELS, type ModelFiles, type ModelName, type Segment, type TranscribeOptions, type Transcript, type TranscriptStats };

export interface LoadOptions {
  /** A model by name, or its files (default: phowhisper-base). */
  model?: ModelName | ModelFiles;
  /** Threads (default: up to 4, one fewer than the cores, when the page is cross-origin isolated; else 1). */
  threads?: number;
  /** Cache API bucket for the model's files, or false (default: "whisper-web"). */
  cache?: string | false;
  /** Download progress, in bytes. */
  onProgress?: (loaded: number, total: number) => void;
  /** Relaxed SIMD's kernels where the browser has them (default): the same results, about twice as fast. */
  relaxedSimd?: boolean;
}

/** Threads Whisper uses by default here. */
export function defaultThreads(): number {
  const isolated = typeof SharedArrayBuffer !== 'undefined' && globalThis.crossOriginIsolated === true;
  return isolated ? Math.min(4, Math.max(1, (navigator.hardwareConcurrency || 2) - 1)) : 1;
}

export class Whisper {
  /** Threads it runs on, bytes its engine holds, and whether it runs relaxed SIMD's kernels. */
  readonly threads: number;
  readonly bytes: number;
  readonly relaxedSimd: boolean;
  private readonly worker: Worker;
  private next = 1;
  private readonly waiting = new Map<number, { resolve: (t: Transcript) => void; reject: (e: Error) => void; onSegment?: (s: Segment) => void }>();

  private constructor(worker: Worker, threads: number, bytes: number, relaxedSimd: boolean) {
    this.worker = worker;
    this.threads = threads;
    this.bytes = bytes;
    this.relaxedSimd = relaxedSimd;
    worker.onmessage = (e: MessageEvent<WorkerResponse>) => {
      const msg = e.data;
      if (msg.type !== 'result' && msg.type !== 'error' && msg.type !== 'segment') return;
      const job = this.waiting.get(msg.id);
      if (!job) return;
      if (msg.type === 'segment') return job.onSegment?.(msg.segment);
      this.waiting.delete(msg.id);
      if (msg.type === 'result') job.resolve({ text: msg.text, segments: msg.segments, stats: msg.stats });
      else job.reject(new Error(msg.message));
    };
  }

  /** Downloads the model (or takes it from the cache) and starts the engine. */
  static load(options: LoadOptions = {}): Promise<Whisper> {
    const model = typeof options.model === 'object' ? options.model : MODELS[options.model ?? 'phowhisper-base'];
    const worker = new Worker(new URL('./worker.ts', import.meta.url), { type: 'module' });
    return new Promise((resolve, reject) => {
      worker.onmessage = (e: MessageEvent<WorkerResponse>) => {
        const msg = e.data;
        if (msg.type === 'progress') options.onProgress?.(msg.loaded, msg.total);
        else if (msg.type === 'ready') resolve(new Whisper(worker, msg.threads, msg.bytes, msg.relaxed));
        else if (msg.type === 'load-error') {
          worker.terminate();
          reject(new Error(msg.message));
        }
      };
      worker.onerror = (e) => {
        worker.terminate();
        reject(new Error(e.message || 'whisper-web: the worker failed'));
      };
      const msg: WorkerRequest = { type: 'load', model, threads: options.threads ?? defaultThreads(), cache: options.cache ?? 'whisper-web', relaxed: options.relaxedSimd };
      worker.postMessage(msg);
    });
  }

  /** The text of `audio`: 16 kHz mono samples (copied). */
  transcribe(audio: Float32Array, options: TranscribeOptions = {}): Promise<Transcript> {
    const id = this.next++;
    const { onSegment, ...rest } = options;
    return new Promise((resolve, reject) => {
      this.waiting.set(id, { resolve, reject, onSegment });
      const msg: WorkerRequest = { type: 'transcribe', id, audio: audio.slice(), options: rest, segments: !!onSegment };
      this.worker.postMessage(msg, [msg.audio.buffer]);
    });
  }

  dispose(): void {
    this.worker.terminate();
    for (const job of this.waiting.values()) job.reject(new Error('whisper-web: disposed'));
    this.waiting.clear();
  }
}
