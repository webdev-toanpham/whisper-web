// Kernels on several threads: helper workers (helper.ts) share the engine's WebAssembly
// memories, and each takes a slice of every heavy step (rows of a matrix product, query rows
// or heads of attention, ranges of the element-wise steps). The thread that asks does a slice
// too. They meet through a SharedArrayBuffer with Atomics.wait/notify, so a step costs a few
// microseconds to hand out: the asking thread must be a worker (Atomics.wait is not allowed
// on a page's main thread).
//
// Exec runs a step either way: on the pool, or here on one thread when there is none (a page
// that is not cross-origin isolated has no SharedArrayBuffer).

import { kernels, type Kernels } from './kernels';

export const OP = { qmmRows: 1, qmmCols: 2, attendRows: 3, attendHeads: 4, gelu: 5, add: 6, quant: 7, minmax: 8, layernorm: 9, qmmRowsR: 10, qmmColsR: 11, quantSplit: 12, rowquant: 13, attendHeads8: 14, stop: 99 } as const;

// Control block (Int32Array): sequence, done count, op, memory, total, align, then the arguments.
const C = { seq: 0, done: 1, op: 2, mem: 3, total: 4, align: 5, args: 6 };
const ARGS = 16;
/** Which arguments are floats, by op. */
const FLOAT_ARGS: Record<number, number[]> = { [OP.qmmRows]: [5], [OP.qmmCols]: [5], [OP.quant]: [2], [OP.layernorm]: [5], [OP.qmmRowsR]: [6], [OP.qmmColsR]: [6], [OP.quantSplit]: [2] };

/** The part [from, to) of [0, total) that thread `i` of `n` takes, cut at multiples of `align`. */
export function slice(total: number, n: number, i: number, align: number): [number, number] {
  const cut = (j: number) => (j >= n ? total : Math.min(total, Math.floor((total * j) / n / align) * align));
  return [cut(i), cut(i + 1)];
}

/** Runs thread `index`'s share of a step: `a` holds its arguments. */
export function runSlice(k: Kernels, op: number, a: ArrayLike<number>, from: number, to: number, index: number): void {
  if (from >= to) return;
  switch (op) {
    case OP.qmmRows: {
      // x, m, w, n, k, scale, bias, dst, dstRow, dstHead, wzp — rows [from, to)
      k.qmm(a[0] + from * a[4] * 2, to - from, a[2], a[3], a[4], a[5], a[6], a[7] + from * a[8], a[8], a[9], a[10]);
      return;
    }
    case OP.qmmCols: {
      // the same arguments — output columns [from, to): multiples of 64 when stored head by head
      const dst = a[9] ? a[7] + (from >> 6) * a[9] + (from & 63) * 4 : a[7] + from * 4;
      k.qmm(a[0], a[1], a[2] + from * a[4], to - from, a[4], a[5], a[6] ? a[6] + from * 4 : 0, dst, a[8], a[9], a[10]);
      return;
    }
    case OP.attendRows: {
      // q, keys, values, t, heads, headStride, out, sc, rowBytes, scBytes — query rows [from, to)
      const sc = a[7] + index * a[9];
      for (let r = from; r < to; r++) k.attend(a[0] + r * a[8], a[1], a[2], a[3], a[4], a[5], a[6] + r * a[8], sc);
      return;
    }
    case OP.attendHeads: {
      // q, keys, values, t, heads, headStride, out, sc, scBytes — heads [from, to)
      k.attend(a[0] + from * 256, a[1] + from * a[5], a[2] + from * a[5], a[3], to - from, a[5], a[6] + from * 256, a[7] + index * a[8]);
      return;
    }
    case OP.gelu:
      k.gelu(a[0] + from * 4, to - from);
      return;
    case OP.add:
      k.add(a[0] + from * 4, a[1] + from * 4, to - from);
      return;
    case OP.quant:
      // x, n, scale, zp, out
      k.quant(a[0] + from * 4, to - from, a[2], a[3], a[4] + from * 2);
      return;
    case OP.minmax:
      // x, n, out (8 bytes per thread)
      k.minmax(a[0] + from * 4, to - from, a[2] + index * 8);
      return;
    case OP.layernorm:
      // x, rows, d, gamma, beta, eps, out — rows [from, to)
      k.layernorm(a[0] + from * a[2] * 4, to - from, a[2], a[3], a[4], a[5], a[6] + from * a[2] * 4);
      return;
    case OP.qmmRowsR: {
      // xhi, xlo, m, w, n, k, scale, bias, dst, dstRow, dstHead, wzp, zx, wsum, shift — rows [from, to)
      k.qmmr!(a[0] + from * a[5], a[1] + from * a[5], to - from, a[3], a[4], a[5], a[6], a[7], a[8] + from * a[9], a[9], a[10], a[11], a[12], a[13], a[14]);
      return;
    }
    case OP.qmmColsR: {
      // the same arguments — output columns [from, to)
      const dst = a[10] ? a[8] + (from >> 6) * a[10] + (from & 63) * 4 : a[8] + from * 4;
      k.qmmr!(a[0], a[1], a[2], a[3] + from * a[5], to - from, a[5], a[6], a[7] ? a[7] + from * 4 : 0, dst, a[9], a[10], a[11], a[12], a[13] + from * 4, a[14]);
      return;
    }
    case OP.quantSplit:
      // x, n, scale, zp, hi, lo
      k.quantsplit!(a[0] + from * 4, to - from, a[2], a[3], a[4] + from, a[5] + from);
      return;
    case OP.rowquant:
      // src, rows, dst, scales — rows [from, to)
      k.rowquant(a[0] + from * 256, to - from, a[2] + from * 64, a[3] + from * 4);
      return;
    case OP.attendHeads8:
      // q, keys, kscales, values, vscales, t, heads, stride, sstride, out, sc, scBytes — heads [from, to)
      k.attend8(a[0] + from * 256, a[1] + from * a[7], a[2] + from * a[8], a[3] + from * a[7], a[4] + from * a[8], a[5], to - from, a[7], a[8], a[9] + from * 256, a[10] + index * a[11]);
      return;
  }
}

/** What a helper worker gets first. */
export interface HelperInit {
  control: SharedArrayBuffer;
  memories: WebAssembly.Memory[];
  index: number;
  threads: number;
}

/** What runs a step on several threads: a Pool, or SerialPool (tests). */
export interface Runner {
  readonly threads: number;
  run(mem: number, op: number, total: number, align: number, args: number[]): void;
}

/** Each thread's slice of every step, one after another on this thread: for tests of the slicing. */
export class SerialPool implements Runner {
  readonly threads: number;
  private readonly ks: Kernels[];

  constructor(threads: number, memories: WebAssembly.Memory[]) {
    this.threads = threads;
    this.ks = memories.map((m) => kernels(m));
  }

  run(mem: number, op: number, total: number, align: number, args: number[]): void {
    for (let i = this.threads - 1; i >= 0; i--) {
      const [from, to] = slice(total, this.threads, i, align);
      runSlice(this.ks[mem], op, args, from, to, i);
    }
  }
}

export class Pool implements Runner {
  readonly threads: number;
  private readonly control: Int32Array;
  private readonly floats: Float32Array;
  private readonly workers: Worker[];
  private readonly ks: Kernels[];
  private seq = 0;

  private constructor(threads: number, control: SharedArrayBuffer, workers: Worker[], ks: Kernels[]) {
    this.threads = threads;
    this.control = new Int32Array(control);
    this.floats = new Float32Array(control);
    this.workers = workers;
    this.ks = ks;
  }

  /**
   * `threads` threads in all (this one and threads − 1 helpers, made by `spawn`), for steps on
   * `memories` (shared). Resolves when every helper is ready.
   */
  static async create(threads: number, memories: WebAssembly.Memory[], spawn: () => Worker): Promise<Pool> {
    const control = new SharedArrayBuffer((C.args + ARGS) * 4);
    const workers = Array.from({ length: threads - 1 }, spawn);
    await Promise.all(
      workers.map(
        (w, i) =>
          new Promise<void>((resolve, reject) => {
            w.onmessage = () => resolve();
            w.onerror = (e) => reject(new Error(e.message || 'helper worker failed'));
            const init: HelperInit = { control, memories, index: i + 1, threads };
            w.postMessage(init);
          }),
      ),
    );
    return new Pool(threads, control, workers, memories.map((m) => kernels(m)));
  }

  /** Runs a step on every thread, this one included, and returns when all are done. */
  run(mem: number, op: number, total: number, align: number, args: number[]): void {
    const c = this.control;
    const floats = FLOAT_ARGS[op] ?? [];
    for (let i = 0; i < args.length; i++) {
      if (floats.includes(i)) this.floats[C.args + i] = args[i];
      else c[C.args + i] = args[i];
    }
    c[C.op] = op;
    c[C.mem] = mem;
    c[C.total] = total;
    c[C.align] = align;
    Atomics.store(c, C.done, 0);
    Atomics.store(c, C.seq, ++this.seq);
    Atomics.notify(c, C.seq);
    const [from, to] = slice(total, this.threads, 0, align);
    runSlice(this.ks[mem], op, args, from, to, 0);
    const helpers = this.threads - 1;
    for (let done = Atomics.load(c, C.done); done < helpers; done = Atomics.load(c, C.done)) Atomics.wait(c, C.done, done);
  }

  dispose(): void {
    Atomics.store(this.control, C.op, OP.stop);
    Atomics.store(this.control, C.seq, ++this.seq);
    Atomics.notify(this.control, C.seq);
    for (const w of this.workers) w.terminate();
  }
}

/** A helper worker's loop (helper.ts): waits for steps and runs its slice of each. */
export function helperLoop(init: HelperInit): void {
  const c = new Int32Array(init.control);
  const f = new Float32Array(init.control);
  const ks = init.memories.map((m) => kernels(m));
  const args = new Array<number>(ARGS);
  let seen = 0;
  for (;;) {
    // Only a new sequence number is a new step (a wait can also return without one)
    while (Atomics.load(c, C.seq) === seen) Atomics.wait(c, C.seq, seen);
    seen = Atomics.load(c, C.seq);
    const op = c[C.op];
    if (op === OP.stop) return;
    const floats = FLOAT_ARGS[op] ?? [];
    for (let i = 0; i < ARGS; i++) args[i] = floats.includes(i) ? f[C.args + i] : c[C.args + i];
    const [from, to] = slice(c[C.total], init.threads, init.index, c[C.align]);
    runSlice(ks[c[C.mem]], op, args, from, to, init.index);
    Atomics.add(c, C.done, 1);
    Atomics.notify(c, C.done);
  }
}

/**
 * The heavy steps, on a pool if there is one, else here. One per memory (encoder, decoder):
 * `scratch` is room for each thread's attention scores and min/max (Exec.scratchBytes).
 */
export class Exec {
  readonly threads: number;
  /** Whether qmmr and quantSplit are there (relaxed SIMD). */
  readonly relaxed: boolean;
  private readonly k: Kernels;
  private readonly pool: Runner | null;
  private readonly mem: number;
  private readonly memory: WebAssembly.Memory;
  private readonly scratch: number;
  private readonly scBytes: number;

  constructor(memory: WebAssembly.Memory, scratch: number, scBytes: number, pool: Runner | null = null, mem = 0) {
    this.memory = memory;
    this.k = kernels(memory);
    this.pool = pool;
    this.mem = mem;
    this.threads = pool?.threads ?? 1;
    this.relaxed = !!this.k.qmmr;
    this.scratch = scratch;
    this.scBytes = scBytes;
  }

  /** Scratch bytes an Exec needs, for `threads` threads and attention over `positions`. */
  static scratchBytes(threads: number, positions: number): { bytes: number; scBytes: number } {
    const scBytes = Math.ceil(((positions + 4) * 4) / 16) * 16;
    return { bytes: threads * (scBytes + 16), scBytes };
  }

  private run(op: number, total: number, align: number, args: number[]): void {
    if (this.pool) this.pool.run(this.mem, op, total, align, args);
    else runSlice(this.k, op, args, 0, total, 0);
  }

  /** qmm over many rows (split by rows). */
  qmmRows(x: number, m: number, w: number, n: number, k: number, scale: number, bias: number, dst: number, dstRow: number, dstHead: number, wzp: number): void {
    this.run(OP.qmmRows, m, 1, [x, m, w, n, k, scale, bias, dst, dstRow, dstHead, wzp]);
  }

  /** qmm over few rows (split by output columns). */
  qmmCols(x: number, m: number, w: number, n: number, k: number, scale: number, bias: number, dst: number, dstRow: number, dstHead: number, wzp: number): void {
    this.run(OP.qmmCols, n, dstHead ? 64 : 4, [x, m, w, n, k, scale, bias, dst, dstRow, dstHead, wzp]);
  }

  /** Attention for many query rows (each of `rowBytes`), split by rows. */
  attendRows(q: number, keys: number, values: number, t: number, heads: number, headStride: number, out: number, rows: number, rowBytes: number): void {
    this.run(OP.attendRows, rows, 1, [q, keys, values, t, heads, headStride, out, this.scratch, rowBytes, this.scBytes]);
  }

  /** Attention for one query, split by heads. */
  attendHeads(q: number, keys: number, values: number, t: number, heads: number, headStride: number, out: number): void {
    this.run(OP.attendHeads, heads, 1, [q, keys, values, t, heads, headStride, out, this.scratch, this.scBytes]);
  }

  gelu(x: number, n: number): void {
    this.run(OP.gelu, n, 4, [x]);
  }

  add(dst: number, src: number, n: number): void {
    this.run(OP.add, n, 4, [dst, src]);
  }

  quant(x: number, n: number, scale: number, zp: number, out: number): void {
    this.run(OP.quant, n, 8, [x, n, scale, zp, out]);
  }

  /** [min(0, x), max(0, x)] over x[0, n). */
  minmax(x: number, n: number): [number, number] {
    const at = this.scratch + this.threads * this.scBytes;
    this.run(OP.minmax, n, 4, [x, n, at]);
    const f = new Float32Array(this.memory.buffer, at, this.threads * 2);
    let lo = 0;
    let hi = 0;
    for (let i = 0; i < this.threads; i++) {
      // threads with no slice left their slots as they were: only count those that ran
      const [from, to] = slice(n, this.threads, i, 4);
      if (from >= to) continue;
      lo = Math.min(lo, f[2 * i]);
      hi = Math.max(hi, f[2 * i + 1]);
    }
    return [lo, hi];
  }

  layernorm(x: number, rows: number, d: number, gamma: number, beta: number, eps: number, out: number): void {
    this.run(OP.layernorm, rows, 1, [x, rows, d, gamma, beta, eps, out]);
  }

  /** qmmr over many rows (relaxed SIMD). */
  qmmRowsR(xhi: number, xlo: number, m: number, w: number, n: number, k: number, scale: number, bias: number, dst: number, dstRow: number, dstHead: number, wzp: number, zx: number, wsum: number, shift: number): void {
    this.run(OP.qmmRowsR, m, 1, [xhi, xlo, m, w, n, k, scale, bias, dst, dstRow, dstHead, wzp, zx, wsum, shift]);
  }

  /** qmmr over few rows, split by output columns (relaxed SIMD). */
  qmmColsR(xhi: number, xlo: number, m: number, w: number, n: number, k: number, scale: number, bias: number, dst: number, dstRow: number, dstHead: number, wzp: number, zx: number, wsum: number, shift: number): void {
    this.run(OP.qmmColsR, n, dstHead ? 64 : 4, [xhi, xlo, m, w, n, k, scale, bias, dst, dstRow, dstHead, wzp, zx, wsum, shift]);
  }

  /** Rows of 64 floats as int8 and a scale each (split by rows). */
  rowquant(src: number, rows: number, dst: number, scales: number): void {
    this.run(OP.rowquant, rows, 1, [src, rows, dst, scales]);
  }

  /** Attention for one query over int8 keys and values (rowquant), split by heads. */
  attendHeads8(q: number, keys: number, kscales: number, values: number, vscales: number, t: number, heads: number, stride: number, sstride: number, out: number): void {
    this.run(OP.attendHeads8, heads, 1, [q, keys, kscales, values, vscales, t, heads, stride, sstride, out, this.scratch, this.scBytes]);
  }

  /** x quantized to uint8, as hi = q >> 7 and lo = q & 127 (relaxed SIMD). */
  quantSplit(x: number, n: number, scale: number, zp: number, hi: number, lo: number): void {
    this.run(OP.quantSplit, n, 16, [x, n, scale, zp, hi, lo]);
  }
}
