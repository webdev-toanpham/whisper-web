// What the bench pages share: ONNX Runtime's builds, model files from Hugging Face (checked
// and cached), WAV files, and a queue of runs that survives page loads.
//
// Each run happens in a freshly loaded page, so no earlier session is still in memory, and
// results are kept in localStorage: when a phone kills the page (out of memory), the run
// shows as crashed rather than taking the earlier results with it.

import wasmMjs from 'onnxruntime-web/ort-wasm-simd-threaded.mjs?url';
import wasmWasm from 'onnxruntime-web/ort-wasm-simd-threaded.wasm?url';
import asyncifyMjs from 'onnxruntime-web/ort-wasm-simd-threaded.asyncify.mjs?url';
import asyncifyWasm from 'onnxruntime-web/ort-wasm-simd-threaded.asyncify.wasm?url';
import jsepMjs from 'onnxruntime-web/ort-wasm-simd-threaded.jsep.mjs?url';
import jsepWasm from 'onnxruntime-web/ort-wasm-simd-threaded.jsep.wasm?url';
import { SAMPLE_RATE } from '../src/mel';
import type { Ort } from '../src/ort';
import { fileUrl, type HubFile } from './models';

export const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
export const message = (err: unknown) => (err instanceof Error ? err.message : String(err));

// ── ONNX Runtime ──────────────────────────────────────────────────────────────────────

/**
 * ONNX Runtime's build: 'wasm' (WebAssembly only), 'webgpu' (its WebGPU EP, and WebAssembly),
 * or 'jsep' (its older WebGPU EP).
 */
export async function loadOrt(build: 'wasm' | 'webgpu' | 'jsep', threads: number): Promise<Ort> {
  const [ort, mjs, wasm] =
    build === 'wasm'
      ? [await import('onnxruntime-web/wasm'), wasmMjs, wasmWasm]
      : build === 'webgpu'
        ? [await import('onnxruntime-web/webgpu'), asyncifyMjs, asyncifyWasm]
        : [await import('onnxruntime-web'), jsepMjs, jsepWasm];
  ort.env.wasm.wasmPaths = { mjs, wasm };
  ort.env.wasm.numThreads = crossOriginIsolated ? threads : 1;
  ort.env.logLevel = 'error';
  return ort as Ort;
}

// ── Files from Hugging Face ───────────────────────────────────────────────────────────

const hex = (b: ArrayBuffer) => Array.from(new Uint8Array(b), (x) => x.toString(16).padStart(2, '0')).join('');

async function check(f: HubFile, bytes: Uint8Array): Promise<void> {
  if (f.sha256) {
    if (hex(await crypto.subtle.digest('SHA-256', bytes as Uint8Array<ArrayBuffer>)) !== f.sha256) throw new Error(`${f.path}: SHA-256 mismatch`);
  } else if (f.gitSha1) {
    const head = new TextEncoder().encode(`blob ${bytes.length}\0`);
    const all = new Uint8Array(head.length + bytes.length);
    all.set(head);
    all.set(bytes, head.length);
    if (hex(await crypto.subtle.digest('SHA-1', all)) !== f.gitSha1) throw new Error(`${f.path}: git hash mismatch`);
  }
}

/** A file's bytes: from the Cache API if there, else downloaded, checked and cached. */
export async function hubBytes(repo: { repo: string; revision: string }, f: HubFile, progress: (s: string) => void = () => {}): Promise<{ bytes: Uint8Array; downloaded: boolean }> {
  const url = fileUrl(repo, f);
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
    if (got - shown > 32e6) {
      progress(`  ${f.path}: ${(got / 1e6).toFixed(0)} / ${(f.size / 1e6).toFixed(0)} MB`);
      shown = got;
    }
  }
  if (got !== f.size) throw new Error(`${f.path}: ${got} bytes, expected ${f.size}`);
  await check(f, bytes);
  try {
    await cache?.put(url, new Response(bytes as Uint8Array<ArrayBuffer>));
  } catch (err) {
    progress(`  not cached: ${message(err)}`);
  }
  return { bytes, downloaded: true };
}

/** Whether a file is in the Cache API already. */
export async function hubCached(repo: { repo: string; revision: string }, f: HubFile): Promise<boolean> {
  try {
    const hit = await (await caches.open('whisper-web-bench')).match(fileUrl(repo, f));
    return Number(hit?.headers.get('content-length') ?? f.size) === f.size && !!hit;
  } catch {
    return false;
  }
}

export async function hubJson<T>(repo: { repo: string; revision: string }, f: HubFile): Promise<T> {
  return JSON.parse(new TextDecoder().decode((await hubBytes(repo, f)).bytes)) as T;
}

// ── Device ────────────────────────────────────────────────────────────────────────────

export interface GpuInfo {
  vendor?: string;
  architecture?: string;
  f16?: boolean;
}

export async function gpuInfo(): Promise<GpuInfo | null> {
  const gpu = (navigator as { gpu?: { requestAdapter(): Promise<{ info?: GpuInfo; features: Set<string> } | null> } }).gpu;
  if (!gpu) return null;
  try {
    const a = await gpu.requestAdapter();
    return a ? { vendor: a.info?.vendor, architecture: a.info?.architecture, f16: a.features.has('shader-f16') } : null;
  } catch {
    return null;
  }
}

export const deviceLine = (gpu: GpuInfo | null) =>
  `${navigator.userAgent} · ${navigator.hardwareConcurrency} cores · isolated ${crossOriginIsolated} · gpu ${gpu ? `${gpu.vendor ?? '?'} ${gpu.architecture ?? ''} f16 ${gpu.f16}` : 'none'}`;

// ── WAV ───────────────────────────────────────────────────────────────────────────────

/** 16 kHz mono samples of a WAV file (PCM 16-bit or float 32-bit), resampled linearly if needed. */
export function readWav(buf: ArrayBuffer): Float32Array {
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
      if (!((format === 1 || format === 0xfffe) && bits === 16) && !(format === 3 && bits === 32)) throw new Error(`WAV format ${format}/${bits} bits not read`);
      const step = bits / 8;
      const frames = Math.floor(Math.min(size, buf.byteLength - body) / (channels * step));
      const mono = new Float32Array(frames);
      for (let i = 0; i < frames; i++) {
        let s = 0;
        for (let c = 0; c < channels; c++) {
          const p = body + (i * channels + c) * step;
          s += bits === 32 ? v.getFloat32(p, true) : v.getInt16(p, true) / 32768;
        }
        mono[i] = s / channels;
      }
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

// ── The queue of runs ─────────────────────────────────────────────────────────────────

export type Failed<C> = C & { error: string };

interface Saved<C, R> {
  results: (R | Failed<C>)[];
  queue: C[];
  /** The run in progress: still here on load means the page died during it. */
  running?: C;
  log: string[];
  /** Whatever else a bench keeps. */
  extra: Record<string, unknown>;
}

export interface BenchPage<C, R> {
  /** localStorage key. */
  key: string;
  plans: Record<string, () => C[]>;
  /** One run from ?run=… */
  parseRun: (s: string) => C;
  run: (c: C, gpu: GpuInfo | null) => Promise<R>;
  /**
   * Before a run: downloads what it needs, if not cached yet. True if it did, and the run
   * should go on in a fresh page: on a phone, the download's copies and the sessions do not
   * fit in memory together.
   */
  prepare?: (c: C) => Promise<boolean>;
  /** A row of the results table. */
  row: (r: R | Failed<C>) => (string | number)[];
}

export class Bench<C extends object, R extends object> {
  readonly saved: Saved<C, R>;
  private readonly out = $<HTMLPreElement>('out');
  private readonly rows = $<HTMLTableSectionElement>('rows');

  constructor(private readonly page: BenchPage<C, R>) {
    const params = new URLSearchParams(location.search);
    if (params.has('clear')) localStorage.removeItem(page.key);
    const empty: Saved<C, R> = { results: [], queue: [], log: [], extra: {} };
    try {
      this.saved = { ...empty, ...JSON.parse(localStorage.getItem(page.key) ?? '{}') };
    } catch {
      this.saved = empty;
    }
  }

  save(): void {
    try {
      localStorage.setItem(this.page.key, JSON.stringify(this.saved));
    } catch {
      // private mode: results last as long as the page
    }
  }

  log = (s: string): void => {
    this.out.textContent += s + '\n';
    this.saved.log = [...this.saved.log, s].slice(-300);
    this.save();
    // To the bench server too: when a phone's page crashes, its last lines say where.
    fetch('/__results', { method: 'POST', body: JSON.stringify({ page: this.page.key, log: s }), keepalive: true }).catch(() => {});
  };

  /** Sends an event to the bench server (bench/results.jsonl), if it is there. */
  private async report(event: Record<string, unknown>): Promise<void> {
    const post = fetch('/__results', { method: 'POST', body: JSON.stringify({ page: this.page.key, ...event }), keepalive: true }).catch(() => {});
    await Promise.race([post, new Promise((resolve) => setTimeout(resolve, 2000))]);
  }

  private addRow(r: R | Failed<C>): void {
    const tr = this.rows.insertRow();
    for (const c of this.page.row(r)) tr.insertCell().textContent = String(c);
  }

  /** Queues `plan` and starts it in a fresh page. */
  start(plan: C[]): void {
    this.saved.queue = plan;
    this.save();
    location.replace(location.pathname);
  }

  stop(): void {
    this.saved.queue = [];
    this.save();
    this.log('stopped');
  }

  clear(): void {
    localStorage.removeItem(this.page.key);
    location.replace(location.pathname);
  }

  async copy(): Promise<void> {
    const text = JSON.stringify({ device: this.saved.log.find((l) => l.startsWith('device ')), results: this.saved.results }, null, 1);
    try {
      await navigator.clipboard.writeText(text);
      this.log('copied');
    } catch {
      this.out.textContent = text;
    }
  }

  /** On load: notes a crashed run, takes ?plan= or ?run=, or runs the next queued run. */
  async main(): Promise<void> {
    const gpu = await gpuInfo();
    const device = `device ${deviceLine(gpu)}`;
    $<HTMLParagraphElement>('device').textContent = deviceLine(gpu);
    const { saved } = this;

    this.out.textContent = saved.log.join('\n') + (saved.log.length ? '\n' : '');
    if (saved.running) {
      const crashed = { ...saved.running, error: 'crashed: the page reloaded mid-run (out of memory?)' };
      saved.results.push(crashed);
      this.log(`crashed: ${JSON.stringify(saved.running)}`);
      saved.running = undefined;
      this.save();
      await this.report({ device, result: crashed });
    }
    const params = new URLSearchParams(location.search);
    const plan = params.get('plan');
    if (plan && this.page.plans[plan]) return this.start(this.page.plans[plan]());
    const runs = params.getAll('run').map(this.page.parseRun);
    if (runs.length) return this.start(runs);
    for (const r of saved.results) this.addRow(r);

    const next = saved.queue[0];
    if (!next) return;
    if (!saved.log.includes(device)) this.log(device);
    if (this.page.prepare) {
      try {
        if (await this.page.prepare(next)) return location.reload();
      } catch (err) {
        this.log(`  download failed: ${message(err)}`);
      }
    }
    saved.queue.shift();
    saved.running = next;
    this.save();
    this.log(`run ${JSON.stringify(next)}`);
    let r: R | Failed<C>;
    try {
      r = await this.page.run(next, gpu);
    } catch (err) {
      r = { ...next, error: message(err) };
    }
    saved.running = undefined;
    saved.results.push(r);
    this.log(`  → ${JSON.stringify(r)}`);
    this.addRow(r);
    await this.report({ device, result: r, left: saved.queue.length });
    if (saved.queue.length) {
      location.reload();
      // Once, in Chrome, the reload did not happen: load the page again instead.
      setTimeout(() => location.replace(location.pathname), 5000);
    } else this.log('DONE');
  }
}

export const secs = (ms?: number) => (ms === undefined ? '–' : (ms / 1000).toFixed(ms < 10000 ? 2 : 1));
