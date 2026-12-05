/// <reference lib="webworker" />
// The engine's worker (engine.ts), started by Whisper (index.ts): it downloads the model's files
// (cached), builds the engine, and transcribes what it is sent. Its helper workers (helper.ts),
// when the page is cross-origin isolated, are its own.

import { Engine, type Segment, type TranscribeOptions, type Transcript } from './engine';
import { fetchFile } from './files';
import type { ModelFiles } from './models';

declare const self: DedicatedWorkerGlobalScope;

/** Page → worker. */
export type WorkerRequest =
  | { type: 'load'; model: ModelFiles; threads: number; cache: string | false; relaxed?: boolean }
  | { type: 'transcribe'; id: number; audio: Float32Array; options: Omit<TranscribeOptions, 'onSegment'>; segments: boolean };

/** Worker → page. */
export type WorkerResponse =
  | { type: 'progress'; loaded: number; total: number }
  | { type: 'ready'; threads: number; bytes: number; relaxed: boolean }
  | { type: 'load-error'; message: string }
  | { type: 'segment'; id: number; segment: Segment }
  | ({ type: 'result'; id: number } & Transcript)
  | { type: 'error'; id: number; message: string };

const post = (msg: WorkerResponse) => self.postMessage(msg);
const message = (err: unknown) => (err instanceof Error ? err.message : String(err));

let engine: Engine | null = null;
let queue: Promise<void> = Promise.resolve();

async function load(model: ModelFiles, threads: number, cache: string | false, relaxed?: boolean): Promise<void> {
  const files = [model.encoder, model.decoder, model.vocab, model.addedTokens, model.generationConfig];
  const total = files.reduce((n, f) => n + f.size, 0);
  const got = files.map(() => 0);
  const [encoder, decoder, vocab, added, generation] = await Promise.all(
    files.map((f, i) =>
      fetchFile(model, f, {
        cache,
        progress: (n) => {
          got[i] = n;
          post({ type: 'progress', loaded: got.reduce((a, b) => a + b, 0), total });
        },
      }),
    ),
  );
  const json = (b: Uint8Array) => JSON.parse(new TextDecoder().decode(b));
  engine = await Engine.create(
    { encoder, decoder, vocab: json(vocab), addedTokens: json(added), generationConfig: json(generation) },
    threads,
    () => new Worker(new URL('./helper.ts', import.meta.url), { type: 'module' }),
    relaxed,
  );
  post({ type: 'ready', threads: engine.threads, bytes: engine.bytes, relaxed: engine.relaxed });
}

self.onmessage = (e: MessageEvent<WorkerRequest>) => {
  const msg = e.data;
  if (msg.type === 'load') {
    load(msg.model, msg.threads, msg.cache, msg.relaxed).catch((err) => post({ type: 'load-error', message: message(err) }));
    return;
  }
  const { id, audio, options, segments } = msg;
  queue = queue.then(async () => {
    if (!engine) return post({ type: 'error', id, message: 'not loaded' });
    try {
      const onSegment = segments ? (segment: Segment) => post({ type: 'segment', id, segment }) : undefined;
      post({ type: 'result', id, ...(await engine.transcribe(audio, { ...options, onSegment })) });
    } catch (err) {
      post({ type: 'error', id, message: message(err) });
    }
  });
};
