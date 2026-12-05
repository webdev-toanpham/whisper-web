// Encoder bench (index.html): how long Whisper's encoder takes on this device for one
// 30-second window, on ONNX Runtime Web: WebAssembly (1–6 threads), or WebGPU (ORT's
// WebGPU EP, or its older JSEP one), for each kind of weights. The encoder is most of
// Whisper's work, so this says which models and backends a device can afford.
//
//   ?plan=computer|phone   queue a plan and run it      ?clear   forget the results first
//   ?run=whisper-small/fp16/webgpu/2/3   queue one run: model/weights/backend/threads/runs
//                                        (repeat ?run= for more)
//
// SNR: the encoder's output against the fp32 weights' on WebAssembly (run first, in the
// plans), on the same input: bench/public/sample.wav if present (`npm run sample`), else a
// synthetic signal.

import { asFloat32, toHalf } from '../src/half';
import { SAMPLE_RATE, WINDOW_FRAMES, logMel } from '../src/mel';
import { $, Bench, hubBytes, loadOrt, readWav, secs, type Failed } from './common';
import { MODELS, type Dtype } from './models';

type Ep = 'wasm' | 'webgpu' | 'jsep';

interface Config {
  model: string;
  dtype: Dtype;
  ep: Ep;
  threads: number;
  runs: number;
}

interface Result extends Config {
  input?: string;
  downloadMB?: number;
  loadMs?: number;
  melMs?: number;
  firstMs?: number;
  runMs?: number;
  minMs?: number;
  snrDb?: number;
}

// ── Plans ─────────────────────────────────────────────────────────────────────────────

const cfg = (model: string, dtype: Dtype, ep: Ep, threads: number, runs = 3): Config => ({ model, dtype, ep, threads, runs });
const PLANS: Record<string, () => Config[]> = {
  computer: () => {
    const t = Math.min(4, navigator.hardwareConcurrency || 4);
    const plan: Config[] = [];
    for (const m of ['whisper-base', 'whisper-small']) {
      plan.push(cfg(m, 'fp32', 'wasm', t)); // the reference
      for (const th of [1, 2, 4].filter((n) => n <= t)) plan.push(cfg(m, 'int8', 'wasm', th));
      plan.push(cfg(m, 'q4', 'wasm', t), cfg(m, 'fp16', 'wasm', t));
      for (const d of ['fp32', 'fp16', 'int8', 'q4'] as Dtype[]) plan.push(cfg(m, d, 'webgpu', t));
      plan.push(cfg(m, 'fp16', 'jsep', t), cfg(m, 'q4', 'jsep', t));
    }
    plan.push(cfg('phowhisper-small', 'fp32', 'wasm', t), cfg('phowhisper-small', 'int8', 'wasm', t), cfg('phowhisper-small', 'fp32', 'webgpu', t));
    return plan;
  },
  // WebAssembly only: Safari keeps WebGPU memory across reloads, so after a few WebGPU
  // sessions in one tab the next crashes. Run each WebGPU configuration in a new tab
  // instead, with ?run=whisper-small/fp16/webgpu. No fp32 whisper-small: 350 MB, and the
  // computer's SNR says the same.
  phone: () => [
    cfg('whisper-base', 'fp32', 'wasm', 2),
    cfg('whisper-base', 'int8', 'wasm', 1),
    cfg('whisper-base', 'int8', 'wasm', 2),
    cfg('whisper-base', 'int8', 'wasm', 4),
    cfg('whisper-small', 'int8', 'wasm', 2),
    cfg('whisper-small', 'int8', 'wasm', 4),
  ],
};

// ── Input ─────────────────────────────────────────────────────────────────────────────

/** Something like speech when there is no recording: voiced syllables with pauses. */
function synthetic(): Float32Array {
  const a = new Float32Array(SAMPLE_RATE * 25);
  let phase = 0;
  for (let i = 0; i < a.length; i++) {
    const t = i / SAMPLE_RATE;
    const syllable = t % 0.25 < 0.18 && t % 4 < 3.4;
    const f0 = 140 + 40 * Math.sin(2 * Math.PI * 0.7 * t);
    phase += (2 * Math.PI * f0) / SAMPLE_RATE;
    let s = 0;
    for (let h = 1; h <= 20; h++) s += (Math.sin(h * phase) * Math.exp(-((h * f0 - 700 - 300 * Math.sin(t * 3)) ** 2) / 2e5)) / h;
    a[i] = syllable ? 0.3 * s + 0.01 * (Math.random() - 0.5) : 0.002 * (Math.random() - 0.5);
  }
  return a;
}

async function audio(): Promise<{ samples: Float32Array; input: string }> {
  try {
    const res = await fetch('./sample.wav');
    if (res.ok && (res.headers.get('content-type') ?? '').includes('wav')) return { samples: readWav(await res.arrayBuffer()), input: 'sample' };
  } catch {
    // no recording
  }
  return { samples: synthetic(), input: 'synthetic' };
}

// ── Reference outputs ─────────────────────────────────────────────────────────────────

const STRIDE = 97;
const sample = (x: Float32Array) => Float32Array.from({ length: Math.ceil(x.length / STRIDE) }, (_, i) => x[i * STRIDE]);
function toB64(x: Float32Array): string {
  const b = new Uint8Array(x.buffer, x.byteOffset, x.byteLength);
  let s = '';
  for (let i = 0; i < b.length; i += 8192) s += String.fromCharCode(...b.subarray(i, i + 8192));
  return btoa(s);
}
const fromB64 = (s: string) => new Float32Array(Uint8Array.from(atob(s), (c) => c.charCodeAt(0)).buffer);
function snr(ref: Float32Array, x: Float32Array): number {
  let p = 0;
  let n = 0;
  for (let i = 0; i < ref.length; i++) {
    p += ref[i] * ref[i];
    n += (ref[i] - x[i]) ** 2;
  }
  return 10 * Math.log10(p / Math.max(n, 1e-30));
}

// ── One run ───────────────────────────────────────────────────────────────────────────

async function runOne(c: Config, gpu: unknown): Promise<Result> {
  const r: Result = { ...c };
  const m = MODELS[c.model];
  const f = m?.encoder[c.dtype];
  if (!m || !f) throw new Error('no such model file');
  if (c.ep !== 'wasm' && !gpu) throw new Error('no WebGPU');

  const ort = await loadOrt(c.ep, c.threads);
  const t0 = performance.now();
  const { bytes, downloaded } = await hubBytes(m, f, bench.log);
  if (downloaded) r.downloadMB = Math.round(f.size / 1e6);
  const t1 = performance.now();
  const session = await ort.InferenceSession.create(bytes, {
    executionProviders: [c.ep === 'wasm' ? 'wasm' : 'webgpu'],
    graphOptimizationLevel: 'all',
    freeDimensionOverrides: { batch_size: 1, feature_size: m.mels, encoder_sequence_length: WINDOW_FRAMES },
  });
  r.loadMs = Math.round(performance.now() - t1 + (downloaded ? 0 : t1 - t0));
  try {
    const { samples, input } = await audio();
    r.input = input;
    const tm = performance.now();
    const mel = logMel(samples, m.mels);
    r.melMs = Math.round(performance.now() - tm);

    const inName = session.inputNames[0];
    const meta = (session as unknown as { inputMetadata?: { name: string; type?: string }[] }).inputMetadata?.find((x) => x.name === inName);
    const dims = [1, m.mels, WINDOW_FRAMES];
    const feeds = { [inName]: meta?.type === 'float16' ? new ort.Tensor('float16', toHalf(mel), dims) : new ort.Tensor('float32', mel, dims) };

    const times: number[] = [];
    let output: Float32Array | null = null;
    for (let i = 0; i <= c.runs; i++) {
      const ts = performance.now();
      const res = await session.run(feeds);
      const ms = performance.now() - ts;
      if (i === 0) r.firstMs = Math.round(ms);
      else times.push(ms);
      const t = res[session.outputNames[0]];
      if (i === c.runs) output = asFloat32(t.type, t.data).slice();
      for (const v of Object.values(res)) v.dispose();
    }
    times.sort((a, b) => a - b);
    r.runMs = Math.round(times[times.length >> 1]);
    r.minMs = Math.round(times[0]);

    if (output) {
      const refs = (bench.saved.extra.refs ??= {}) as Record<string, string>;
      const key = `${c.model}|${input}`;
      const got = sample(output);
      if (c.dtype === 'fp32' && c.ep === 'wasm') refs[key] = toB64(got);
      if (refs[key]) r.snrDb = Math.round(snr(fromB64(refs[key]), got) * 10) / 10;
    }
  } finally {
    await session.release();
  }
  return r;
}

// ── Page ──────────────────────────────────────────────────────────────────────────────

const bench = new Bench<Config, Result>({
  key: 'whisper-web-bench',
  plans: PLANS,
  parseRun: (s) => {
    const [model, dtype, ep = 'webgpu', threads = '2', n = '3'] = s.split('/');
    return cfg(model, dtype as Dtype, ep as Ep, Number(threads), Number(n));
  },
  run: runOne,
  row: (r: Result | Failed<Config>) => {
    const ok = r as Result;
    return [
      r.model,
      r.dtype,
      r.ep,
      r.ep === 'wasm' ? r.threads : `(${r.threads})`,
      secs(ok.loadMs),
      secs(ok.firstMs),
      secs(ok.runMs),
      ok.snrDb === undefined ? '–' : ok.snrDb.toFixed(1),
      'error' in r ? r.error : ok.input === 'synthetic' ? 'synthetic input' : '',
    ];
  },
});

const modelSelect = $<HTMLSelectElement>('model');
const dtypeSelect = $<HTMLSelectElement>('dtype');
for (const name of Object.keys(MODELS)) modelSelect.add(new Option(name, name));
modelSelect.value = 'whisper-small';
const fillDtypes = () => {
  dtypeSelect.replaceChildren(...Object.keys(MODELS[modelSelect.value].encoder).map((d) => new Option(d, d)));
  dtypeSelect.value = 'int8';
};
modelSelect.onchange = fillDtypes;
fillDtypes();

$<HTMLButtonElement>('one').onclick = () =>
  bench.start([cfg(modelSelect.value, dtypeSelect.value as Dtype, $<HTMLSelectElement>('ep').value as Ep, Number($<HTMLSelectElement>('threads').value), Number($<HTMLInputElement>('runs').value) || 3)]);
$<HTMLButtonElement>('desktop').onclick = () => bench.start(PLANS.computer());
$<HTMLButtonElement>('phone').onclick = () => bench.start(PLANS.phone());
$<HTMLButtonElement>('stop').onclick = () => bench.stop();
$<HTMLButtonElement>('copy').onclick = () => void bench.copy();
$<HTMLButtonElement>('clear').onclick = () => bench.clear();

bench.main().catch((err) => bench.log(`error: ${err instanceof Error ? err.stack : err}`));
