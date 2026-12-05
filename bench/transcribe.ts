// Transcription bench (transcribe.html): FLEURS's Vietnamese recordings, transcribed end to
// end (log-mel, encoder, greedy decoding), for each pairing of encoder and decoder weights
// and backends. It says how good the transcripts are (CER, WER) and how fast each part is.
//
//   ?plan=computer|phone   queue a plan and run it      ?clear   forget the results first
//   ?run=phowhisper-small/int8/wasm/int8/wasm/2/10   queue one run: model/encoder weights/
//        backend/decoder weights/backend/threads/clips[/lean] (repeat ?run= for more).
//        The decoder's backend can be "kernels": our own (wasm-decoder.ts), int8 only.
//
// Timings: "encoder" and "prompt" (the decoder's first step, which computes the
// cross-attention cache) are medians over the clips; ms/token is the median of the later
// steps; RTF (time / audio duration) leaves out the first clip, which compiles WebGPU's
// shaders.

import { greedy } from '../src/greedy';
import { asFloat32 } from '../src/half';
import { WINDOW_FRAMES, logMel } from '../src/mel';
import { Decoder, Encoder, type Backend } from '../src/ort';
import { WasmDecoder } from '../src/wasm-decoder';
import { errors, sum, type Errors } from '../src/score';
import { Tokenizer } from '../src/tokenizer';
import { $, Bench, hubBytes, hubCached, hubJson, loadOrt, readWav, secs, type Failed } from './common';
import { MODELS, TOKENIZER, type Dtype } from './models';

/** Where the decoder runs: ONNX Runtime's backends, or our own kernels (int8 weights only). */
type DecoderBackend = Backend | 'kernels';

interface Config {
  model: string;
  enc: Dtype;
  encEp: Backend;
  dec: Dtype;
  decEp: DecoderBackend;
  threads: number;
  clips: number;
  /** Lean sessions (src/ort.ts): less memory, for phones. */
  lean?: boolean;
}

interface Result extends Config {
  loadMs?: number;
  audioS?: number;
  firstEncMs?: number;
  encMs?: number;
  promptMs?: number;
  tokenMs?: number;
  tokens?: number;
  rtf?: number;
  cer?: number;
  wer?: number;
  hyps?: string[];
}

interface Clip {
  file: string;
  text: string;
}

const median = (x: number[]) => {
  const s = [...x].sort((a, b) => a - b);
  return s.length ? s[s.length >> 1] : NaN;
};

// ── Plans ─────────────────────────────────────────────────────────────────────────────

const cfg = (model: string, enc: Dtype, encEp: Backend, dec: Dtype, decEp: DecoderBackend, threads: number, clips: number): Config => ({ model, enc, encEp, dec, decEp, threads, clips });
const PW = 'phowhisper-small';
const WS = 'whisper-small';
const PLANS: Record<string, () => Config[]> = {
  computer: () => {
    const t = Math.min(4, navigator.hardwareConcurrency || 4);
    const n = 20;
    return [
      // PhoWhisper: what int8 costs in accuracy, on each side
      cfg(PW, 'fp32', 'wasm', 'fp32', 'wasm', t, n),
      cfg(PW, 'fp32', 'wasm', 'int8', 'wasm', t, n),
      cfg(PW, 'int8', 'wasm', 'fp32', 'wasm', t, n),
      cfg(PW, 'int8', 'wasm', 'int8', 'wasm', t, n),
      cfg(PW, 'fp32', 'webgpu', 'int8', 'wasm', t, n),
      cfg(PW, 'fp32', 'webgpu', 'fp32', 'webgpu', t, n),
      // our own decoder kernels
      cfg(PW, 'fp32', 'webgpu', 'int8', 'kernels', t, n),
      cfg(PW, 'int8', 'wasm', 'int8', 'kernels', t, n),
      // whisper-small (OpenAI): fp16 on WebGPU, and its decoders there
      cfg(WS, 'fp32', 'wasm', 'fp32', 'wasm', t, n),
      cfg(WS, 'fp16', 'webgpu', 'fp32', 'wasm', t, n),
      cfg(WS, 'fp16', 'webgpu', 'int8', 'wasm', t, n),
      cfg(WS, 'fp16', 'webgpu', 'fp16', 'webgpu', t, n),
      cfg(WS, 'fp16', 'webgpu', 'q4', 'webgpu', t, n),
    ];
  },
  // WebAssembly only (Safari keeps WebGPU memory across reloads): WebGPU runs go in a new
  // tab each, with ?run=.
  phone: () => [cfg(PW, 'int8', 'wasm', 'int8', 'wasm', 2, 10), cfg(PW, 'int8', 'wasm', 'int8', 'kernels', 2, 10)],
};

// ── One run ───────────────────────────────────────────────────────────────────────────

async function runOne(c: Config, gpu: unknown): Promise<Result> {
  const r: Result = { ...c };
  const m = MODELS[c.model];
  const encFile = m?.encoder[c.enc];
  const decFile = m?.decoder[c.dec];
  if (!m || !encFile || !decFile) throw new Error('no such model file');
  const webgpu = c.encEp === 'webgpu' || c.decEp === 'webgpu';
  if (c.decEp === 'kernels' && c.dec !== 'int8') throw new Error('our kernels take int8 decoders only');
  if (webgpu && !gpu) throw new Error('no WebGPU');

  const list = await fetch('./eval/eval.json');
  if (!list.ok || !(list.headers.get('content-type') ?? '').includes('json')) throw new Error('no recordings: npm run eval-data');
  const clips = ((await list.json()) as Clip[]).slice(0, c.clips);
  const ort = await loadOrt(webgpu ? 'webgpu' : 'wasm', c.threads);
  const [vocab, added, gen] = await Promise.all([
    hubJson<Record<string, number>>(m, TOKENIZER.vocab),
    hubJson<Record<string, number>>(m, TOKENIZER.added),
    hubJson<{ suppress_tokens?: number[]; begin_suppress_tokens?: number[] }>(m, m.generationConfig),
  ]);
  const tok = new Tokenizer(vocab, added);

  const t0 = performance.now();
  const mem = { lean: c.lean };
  const encoder = await Encoder.create(ort, (await hubBytes(m, encFile, bench.log)).bytes, c.encEp, m.mels, WINDOW_FRAMES, mem);
  bench.log(`  encoder ready, ${Math.round(performance.now() - t0)} ms`);
  const decBytes = (await hubBytes(m, decFile, bench.log)).bytes;
  const decoder = c.decEp === 'kernels' ? new WasmDecoder(decBytes) : await Decoder.create(ort, decBytes, c.decEp, { layers: m.layers, heads: m.heads, headDim: m.headDim }, mem);
  r.loadMs = Math.round(performance.now() - t0);
  bench.log(`  decoder ready, ${r.loadMs} ms${decoder instanceof WasmDecoder ? `, ${Math.round(decoder.bytes / 1e6)} MB` : ''}`);

  const prompt = ['<|startoftranscript|>', '<|vi|>', '<|transcribe|>', '<|notimestamps|>'].map((t) => tok.id(t));
  const eot = tok.id('<|endoftext|>');
  const enc: number[] = [];
  const promptMs: number[] = [];
  const tokenMs: number[] = [];
  const errs: Errors[] = [];
  const hyps: string[] = [];
  let audioMs = 0;
  let warmMs = 0;
  let warmAudioMs = 0;
  try {
    for (const [i, clip] of clips.entries()) {
      const samples = readWav(await (await fetch(clip.file)).arrayBuffer());
      const clipAudioMs = (samples.length / 16000) * 1000;
      const ts = performance.now();
      const mel = logMel(samples, m.mels);
      const te = performance.now();
      if (i === 0) bench.log('  first clip: encoder…');
      const states = await encoder.run(mel);
      const encMs = performance.now() - te;
      if (i === 0) bench.log(`  first clip: encoder done, ${Math.round(encMs)} ms; decoder…`);
      if (i === 0) r.firstEncMs = Math.round(encMs);
      enc.push(encMs);
      const tokens = await greedy(
        async (ids, first) => {
          const t = performance.now();
          const logits =
            decoder instanceof WasmDecoder
              ? first
                ? decoder.start(asFloat32(states.type, states.data), ids)
                : decoder.next(ids[0])
              : first
                ? await decoder.start(states, ids)
                : await decoder.next(ids[0]);
          (first ? promptMs : tokenMs).push(performance.now() - t);
          return logits;
        },
        { prompt, eot, vocab: tok.size, maxTokens: 220, suppress: gen.suppress_tokens, beginSuppress: gen.begin_suppress_tokens, firstSpecial: tok.firstSpecial },
      );
      states.dispose();
      const text = tok.decode(tokens).trim();
      const clipMs = performance.now() - ts;
      audioMs += clipAudioMs;
      if (i > 0 || clips.length === 1) {
        warmMs += clipMs;
        warmAudioMs += clipAudioMs;
      }
      const e = errors(clip.text, text);
      errs.push(e);
      hyps.push(text);
      bench.log(`  ${i + 1}. ${(clipMs / 1000).toFixed(2)} s, ${tokens.length} tokens, CER ${((100 * e.charErrors) / e.chars).toFixed(1)}%: ${text}`);
    }
  } finally {
    if (!(decoder instanceof WasmDecoder)) await decoder.release();
    await encoder.release();
  }
  const total = sum(errs);
  return {
    ...r,
    audioS: Math.round(audioMs / 100) / 10,
    encMs: Math.round(median(enc)),
    promptMs: Math.round(median(promptMs)),
    tokenMs: Math.round(median(tokenMs) * 10) / 10,
    tokens: tokenMs.length + promptMs.length,
    rtf: Math.round((warmMs / warmAudioMs) * 1000) / 1000,
    cer: Math.round((1000 * total.charErrors) / total.chars) / 10,
    wer: Math.round((1000 * total.wordErrors) / total.words) / 10,
    hyps,
  };
}

// ── Page ──────────────────────────────────────────────────────────────────────────────

const bench = new Bench<Config, Result>({
  key: 'whisper-web-transcribe',
  plans: PLANS,
  parseRun: (s) => {
    const [model, enc, encEp = 'wasm', dec = enc, decEp = encEp, threads = '2', clips = '10', mem] = s.split('/');
    return { ...cfg(model, enc as Dtype, encEp as Backend, dec as Dtype, decEp as DecoderBackend, Number(threads), Number(clips)), ...(mem === 'lean' ? { lean: true } : {}) };
  },
  run: runOne,
  prepare: async (c) => {
    const m = MODELS[c.model];
    let downloaded = false;
    for (const f of [m?.encoder[c.enc], m?.decoder[c.dec]]) {
      if (!f || (await hubCached(m, f))) continue;
      bench.log(`  downloading ${f.path} first`);
      await hubBytes(m, f, bench.log);
      downloaded = true;
    }
    return downloaded;
  },
  row: (r: Result | Failed<Config>) => {
    const ok = r as Result;
    return [
      r.model,
      `${r.enc} ${r.encEp}`,
      `${r.dec} ${r.decEp}`,
      r.lean ? `${r.threads} lean` : r.threads,
      secs(ok.loadMs),
      secs(ok.encMs),
      ok.promptMs ?? '–',
      ok.tokenMs ?? '–',
      ok.rtf ?? '–',
      ok.cer ?? '–',
      ok.wer ?? '–',
      'error' in r ? r.error : `${r.clips} clips, ${ok.audioS} s`,
    ];
  },
});

const select = (id: string) => $<HTMLSelectElement>(id);
for (const name of Object.keys(MODELS)) select('model').add(new Option(name, name));
select('model').value = PW;
const fill = () => {
  const m = MODELS[select('model').value];
  select('enc').replaceChildren(...Object.keys(m.encoder).map((d) => new Option(d, d)));
  select('dec').replaceChildren(...Object.keys(m.decoder).map((d) => new Option(d, d)));
  select('enc').value = 'int8';
  select('dec').value = 'int8';
};
select('model').onchange = fill;
fill();

$<HTMLButtonElement>('one').onclick = () =>
  bench.start([
    cfg(select('model').value, select('enc').value as Dtype, select('encEp').value as Backend, select('dec').value as Dtype, select('decEp').value as DecoderBackend, Number(select('threads').value), Number($<HTMLInputElement>('clips').value) || 10),
  ]);
$<HTMLButtonElement>('desktop').onclick = () => bench.start(PLANS.computer());
$<HTMLButtonElement>('phone').onclick = () => bench.start(PLANS.phone());
$<HTMLButtonElement>('stop').onclick = () => bench.stop();
$<HTMLButtonElement>('copy').onclick = () => void bench.copy();
$<HTMLButtonElement>('clear').onclick = () => bench.clear();

bench.main().catch((err) => bench.log(`error: ${err instanceof Error ? err.stack : err}`));
