// Encoder bench (index.html): how long Whisper's encoder takes on this device for one
// 30-second window, on ONNX Runtime Web: WebAssembly (1–6 threads), or WebGPU (ORT's
// WebGPU EP, or its older JSEP one), for each kind of weights. The encoder is most of
// Whisper's work, so this says which models and backends a device can afford.
//
// Each configuration runs in a freshly loaded page, so no earlier session is still in
// memory, and results are kept in localStorage: when a phone kills the page (out of
// memory), the run shows as crashed rather than taking the earlier results with it.
//   ?plan=computer|phone   queue a plan and run it      ?clear   forget the results first
//   ?run=whisper-small/fp16/webgpu/2/3   queue one run: model/weights/backend/threads/runs
//                                        (repeat ?run= for more)
//
// SNR: the encoder's output against the fp32 weights' on WebAssembly (run first, in the
// plans), on the same input: bench/public/sample.wav if present (`npm run sample`), else a
// synthetic signal.

import wasmMjs from 'onnxruntime-web/ort-wasm-simd-threaded.mjs?url';
import wasmWasm from 'onnxruntime-web/ort-wasm-simd-threaded.wasm?url';
import asyncifyMjs from 'onnxruntime-web/ort-wasm-simd-threaded.asyncify.mjs?url';
import asyncifyWasm from 'onnxruntime-web/ort-wasm-simd-threaded.asyncify.wasm?url';
import jsepMjs from 'onnxruntime-web/ort-wasm-simd-threaded.jsep.mjs?url';
import jsepWasm from 'onnxruntime-web/ort-wasm-simd-threaded.jsep.wasm?url';
import { SAMPLE_RATE, WINDOW_FRAMES, logMel } from '../src/mel';
import { MODELS, fileUrl, type Dtype, type EncoderFile, type EncoderModel } from './models';

type Ort = typeof import('onnxruntime-web');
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
  error?: string;
}

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
const out = $<HTMLPreElement>('out');
const rows = $<HTMLTableSectionElement>('rows');

// ── Kept across page loads ────────────────────────────────────────────────────────────

const KEY = 'whisper-web-bench';
interface Saved {
  results: Result[];
  queue: Config[];
  /** The run in progress: still here on load means the page died during it. */
  running?: Config;
  /** Reference outputs (fp32 on wasm), sampled, by model and input. */
  refs: Record<string, string>;
  log: string[];
}
function load(): Saved {
  try {
    return { results: [], queue: [], refs: {}, log: [], ...JSON.parse(localStorage.getItem(KEY) ?? '{}') } as Saved;
  } catch {
    return { results: [], queue: [], refs: {}, log: [] };
  }
}
function save(): void {
  try {
    localStorage.setItem(KEY, JSON.stringify(saved));
  } catch {
    // private mode: results last as long as the page
  }
}
const params = new URLSearchParams(location.search);
if (params.has('clear')) localStorage.removeItem(KEY);
const saved = load();

const log = (s: string) => {
  out.textContent += s + '\n';
  saved.log = [...saved.log, s].slice(-300);
  save();
};

const secs = (ms?: number) => (ms === undefined ? '–' : (ms / 1000).toFixed(ms < 10000 ? 2 : 1));
function addRow(r: Result) {
  const cells = [
    r.model,
    r.dtype,
    r.ep,
    r.ep === 'wasm' ? r.threads : `(${r.threads})`,
    secs(r.loadMs),
    secs(r.firstMs),
    secs(r.runMs),
    r.snrDb === undefined ? '–' : r.snrDb.toFixed(1),
    r.error ?? (r.input === 'synthetic' ? 'synthetic input' : ''),
  ];
  const tr = rows.insertRow();
  for (const c of cells) tr.insertCell().textContent = String(c);
}

// ── Device ────────────────────────────────────────────────────────────────────────────

interface GpuInfo {
  vendor?: string;
  architecture?: string;
  description?: string;
  f16?: boolean;
}
async function gpuInfo(): Promise<GpuInfo | null> {
  const gpu = (navigator as { gpu?: { requestAdapter(): Promise<{ info?: GpuInfo; features: Set<string> } | null> } }).gpu;
  if (!gpu) return null;
  try {
    const a = await gpu.requestAdapter();
    if (!a) return null;
    return { vendor: a.info?.vendor, architecture: a.info?.architecture, description: a.info?.description, f16: a.features.has('shader-f16') };
  } catch {
    return null;
  }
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

/** 16 kHz mono samples of a WAV file (PCM 16-bit or float 32-bit), resampled linearly if needed. */
function readWav(buf: ArrayBuffer): Float32Array {
  const v = new DataView(buf);
  if (v.getUint32(0) !== 0x52494646 || v.getUint32(8) !== 0x57415645) throw new Error('not a WAV file');
  let format = 0;
  let channels = 1;
  let rate = SAMPLE_RATE;
  let bits = 16;
  let off = 12;
  while (off + 8 <= buf.byteLength) {
    const id = v.getUint32(off);
    const size = v.getUint32(off + 4, true);
    const body = off + 8;
    if (id === 0x666d7420) {
      format = v.getUint16(body, true);
      channels = v.getUint16(body + 2, true);
      rate = v.getUint32(body + 4, true);
      bits = v.getUint16(body + 14, true);
    } else if (id === 0x64617461) {
      const frames = Math.floor(size / (channels * (bits / 8)));
      const mono = new Float32Array(frames);
      for (let i = 0; i < frames; i++) {
        let s = 0;
        for (let c = 0; c < channels; c++) {
          const p = body + (i * channels + c) * (bits / 8);
          s += format === 3 && bits === 32 ? v.getFloat32(p, true) : bits === 16 ? v.getInt16(p, true) / 32768 : NaN;
        }
        mono[i] = s / channels;
      }
      if (mono.some(Number.isNaN)) throw new Error(`WAV format ${format}/${bits} bits not read`);
      if (rate === SAMPLE_RATE) return mono;
      const n = Math.floor((frames * SAMPLE_RATE) / rate);
      return Float32Array.from({ length: n }, (_, i) => {
        const x = (i * rate) / SAMPLE_RATE;
        const j = Math.floor(x);
        return mono[j] + (mono[Math.min(j + 1, frames - 1)] - mono[j]) * (x - j);
      });
    }
    off = body + size + (size & 1);
  }
  throw new Error('WAV without data');
}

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
    for (let h = 1; h <= 20; h++) s += Math.sin(h * phase) * Math.exp(-((h * f0 - 700 - 300 * Math.sin(t * 3)) ** 2) / 2e5) / h;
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

// ── Models ────────────────────────────────────────────────────────────────────────────

const hex = (b: ArrayBuffer) => Array.from(new Uint8Array(b), (x) => x.toString(16).padStart(2, '0')).join('');

/** The file's bytes: from the Cache API if there, else downloaded, checked and cached. */
async function modelBytes(m: EncoderModel, f: EncoderFile, progress: (s: string) => void): Promise<{ bytes: Uint8Array; downloaded: boolean }> {
  const url = fileUrl(m, f);
  let cache: Cache | null = null;
  try {
    cache = await caches.open('whisper-web-bench');
    const hit = await cache.match(url);
    if (hit) {
      const bytes = new Uint8Array(await hit.arrayBuffer());
      if (bytes.length === f.size) return { bytes, downloaded: false };
    }
  } catch {
    cache = null;
  }
  const res = await fetch(url);
  if (!res.ok || !res.body) throw new Error(`${url}: HTTP ${res.status}`);
  const bytes = new Uint8Array(f.size);
  const reader = res.body.getReader();
  let got = 0;
  let shown = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    if (got + value.length > f.size) throw new Error(`${f.path}: larger than expected`);
    bytes.set(value, got);
    got += value.length;
    if (got - shown > 16e6) {
      progress(`  ${(got / 1e6).toFixed(0)} / ${(f.size / 1e6).toFixed(0)} MB`);
      shown = got;
    }
  }
  if (got !== f.size) throw new Error(`${f.path}: ${got} bytes, expected ${f.size}`);
  if (hex(await crypto.subtle.digest('SHA-256', bytes)) !== f.sha256) throw new Error(`${f.path}: SHA-256 mismatch`);
  try {
    await cache?.put(url, new Response(bytes));
  } catch (err) {
    progress(`  not cached: ${err instanceof Error ? err.message : err}`);
  }
  return { bytes, downloaded: true };
}

// ── float16 ───────────────────────────────────────────────────────────────────────────

const f32 = new Float32Array(1);
const u32 = new Uint32Array(f32.buffer);
function toHalf(x: Float32Array): Uint16Array {
  const h = new Uint16Array(x.length);
  for (let i = 0; i < x.length; i++) {
    f32[0] = x[i];
    const b = u32[0];
    const sign = (b >>> 16) & 0x8000;
    const e = ((b >>> 23) & 0xff) - 127 + 15;
    const m = b & 0x7fffff;
    if (e >= 31) h[i] = sign | 0x7c00;
    else if (e <= 0) h[i] = e < -10 ? sign : sign | ((((m | 0x800000) >> (1 - e)) + 0x1000) >> 13);
    else h[i] = sign | ((e << 10) + ((m + 0x1000) >> 13));
  }
  return h;
}
function fromHalf(h: Uint16Array): Float32Array {
  const x = new Float32Array(h.length);
  for (let i = 0; i < h.length; i++) {
    const s = h[i] & 0x8000 ? -1 : 1;
    const e = (h[i] >> 10) & 0x1f;
    const m = h[i] & 0x3ff;
    x[i] = e === 0 ? s * m * 2 ** -24 : e === 31 ? (m ? NaN : s * Infinity) : s * (1 + m / 1024) * 2 ** (e - 15);
  }
  return x;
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
function fromB64(s: string): Float32Array {
  const b = atob(s);
  return new Float32Array(Uint8Array.from(b, (c) => c.charCodeAt(0)).buffer);
}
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

async function loadOrt(ep: Ep): Promise<Ort> {
  const [ort, mjs, wasm] =
    ep === 'wasm'
      ? [await import('onnxruntime-web/wasm'), wasmMjs, wasmWasm]
      : ep === 'webgpu'
        ? [await import('onnxruntime-web/webgpu'), asyncifyMjs, asyncifyWasm]
        : [await import('onnxruntime-web'), jsepMjs, jsepWasm];
  ort.env.wasm.wasmPaths = { mjs, wasm };
  return ort as Ort;
}

async function runOne(c: Config, gpu: GpuInfo | null): Promise<Result> {
  const r: Result = { ...c };
  const m = MODELS[c.model];
  const f = m?.files[c.dtype];
  if (!m || !f) return { ...r, error: 'no such model file' };
  if (c.ep !== 'wasm' && !gpu) return { ...r, error: 'no WebGPU' };

  const ort = await loadOrt(c.ep);
  ort.env.wasm.numThreads = crossOriginIsolated ? c.threads : 1;
  ort.env.logLevel = 'error';

  const t0 = performance.now();
  const { bytes, downloaded } = await modelBytes(m, f, log);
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
    const half = meta?.type === 'float16';
    const feeds = { [inName]: half ? new ort.Tensor('float16', toHalf(mel), [1, m.mels, WINDOW_FRAMES]) : new ort.Tensor('float32', mel, [1, m.mels, WINDOW_FRAMES]) };

    const times: number[] = [];
    let output: Float32Array | null = null;
    for (let i = 0; i <= c.runs; i++) {
      const ts = performance.now();
      const res = await session.run(feeds);
      const ms = performance.now() - ts;
      if (i === 0) r.firstMs = Math.round(ms);
      else times.push(ms);
      const t = res[session.outputNames[0]];
      if (i === c.runs) output = t.type === 'float16' ? (t.data instanceof Uint16Array ? fromHalf(t.data) : Float32Array.from(t.data as ArrayLike<number>)) : (t.data as Float32Array);
      for (const v of Object.values(res)) v.dispose();
    }
    times.sort((a, b) => a - b);
    r.runMs = Math.round(times[times.length >> 1]);
    r.minMs = Math.round(times[0]);

    if (output) {
      const key = `${c.model}|${input}`;
      const got = sample(output);
      if (c.dtype === 'fp32' && c.ep === 'wasm') saved.refs[key] = toB64(got);
      const ref = saved.refs[key];
      if (ref) r.snrDb = Math.round(snr(fromB64(ref), got) * 10) / 10;
    }
  } finally {
    await session.release();
  }
  return r;
}

// ── Page ──────────────────────────────────────────────────────────────────────────────

const modelSelect = $<HTMLSelectElement>('model');
const dtypeSelect = $<HTMLSelectElement>('dtype');
for (const name of Object.keys(MODELS)) modelSelect.add(new Option(name, name));
modelSelect.value = 'whisper-small';
const fillDtypes = () => {
  dtypeSelect.replaceChildren(...Object.keys(MODELS[modelSelect.value].files).map((d) => new Option(d, d)));
  dtypeSelect.value = 'int8';
};
modelSelect.onchange = fillDtypes;
fillDtypes();

function start(plan: Config[]) {
  saved.queue = plan;
  save();
  location.replace(location.pathname);
}

$<HTMLButtonElement>('one').onclick = () =>
  start([cfg(modelSelect.value, dtypeSelect.value as Dtype, $<HTMLSelectElement>('ep').value as Ep, Number($<HTMLSelectElement>('threads').value), Number($<HTMLInputElement>('runs').value) || 3)]);
$<HTMLButtonElement>('desktop').onclick = () => start(PLANS.computer());
$<HTMLButtonElement>('phone').onclick = () => start(PLANS.phone());
$<HTMLButtonElement>('stop').onclick = () => {
  saved.queue = [];
  save();
  log('stopped');
};
$<HTMLButtonElement>('clear').onclick = () => {
  localStorage.removeItem(KEY);
  location.replace(location.pathname);
};
$<HTMLButtonElement>('copy').onclick = async () => {
  const text = JSON.stringify({ device: saved.log.find((l) => l.startsWith('device ')), results: saved.results }, null, 1);
  try {
    await navigator.clipboard.writeText(text);
    log('copied');
  } catch {
    out.textContent = text;
  }
};

async function main() {
  const gpu = await gpuInfo();
  const device = `device ${navigator.userAgent} · ${navigator.hardwareConcurrency} cores · isolated ${crossOriginIsolated} · gpu ${gpu ? `${gpu.vendor ?? '?'} ${gpu.architecture ?? ''} f16 ${gpu.f16}` : 'none'}`;
  $<HTMLParagraphElement>('device').textContent = device.slice('device '.length);

  out.textContent = saved.log.join('\n') + (saved.log.length ? '\n' : '');
  if (saved.running) {
    saved.results.push({ ...saved.running, error: 'crashed: the page reloaded mid-run (out of memory?)' });
    log(`crashed: ${JSON.stringify(saved.running)}`);
    saved.running = undefined;
    save();
  }
  const plan = params.get('plan');
  if (plan && PLANS[plan]) return start(PLANS[plan]());
  const runs = params.getAll('run').map((s) => {
    const [model, dtype, ep = 'webgpu', threads = '2', n = '3'] = s.split('/');
    return cfg(model, dtype as Dtype, ep as Ep, Number(threads), Number(n));
  });
  if (runs.length) return start(runs);
  for (const r of saved.results) addRow(r);

  const next = saved.queue.shift();
  if (!next) return;
  if (!saved.log.some((l) => l === device)) log(device);
  saved.running = next;
  save();
  log(`run ${JSON.stringify(next)}`);
  let r: Result;
  try {
    r = await runOne(next, gpu);
  } catch (err) {
    r = { ...next, error: err instanceof Error ? err.message : String(err) };
  }
  saved.running = undefined;
  saved.results.push(r);
  log(`  → ${JSON.stringify(r)}`);
  addRow(r);
  if (saved.queue.length) location.reload();
  else log('DONE');
}

main().catch((err) => log(`error: ${err instanceof Error ? err.stack : err}`));
