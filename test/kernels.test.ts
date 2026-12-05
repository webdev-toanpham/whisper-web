import { describe, expect, it } from 'vitest';
import { kernels } from '../src/kernels';

const memory = new WebAssembly.Memory({ initial: 64 });
const k = kernels(memory);
const heap = () => memory.buffer;
/** A view of the heap, filled in place (map() would make a copy). */
function fill<T extends Int8Array | Int16Array | Float32Array>(a: T, f: () => number): T {
  for (let i = 0; i < a.length; i++) a[i] = f();
  return a;
}

describe('qmm', () => {
  const M = 3;
  const N = 8;
  const K = 48;
  const X = 0;
  const W = 1024;
  const B = 2048;
  const D = 4096;
  const x = fill(new Int16Array(heap(), X, M * K), () => Math.floor(Math.random() * 511) - 255);
  const w = fill(new Int8Array(heap(), W, N * K), () => Math.floor(Math.random() * 255) - 127);
  const bias = fill(new Float32Array(heap(), B, N), () => Math.random() - 0.5);
  const sums = (r: number, j: number) => {
    let s = 0;
    for (let i = 0; i < K; i++) s += x[r * K + i] * w[j * K + i];
    return s;
  };

  it('computes exact int32 sums, scaled, with a bias', () => {
    k.qmm(X, M, W, N, K, 0.01, B, D, N * 4, 0);
    const y = new Float32Array(heap(), D, M * N);
    for (let r = 0; r < M; r++) for (let j = 0; j < N; j++) expect(y[r * N + j]).toBe(Math.fround(Math.fround(Math.fround(sums(r, j)) * Math.fround(0.01)) + bias[j]));
  });

  it('stores head by head', () => {
    // 128 outputs = 2 heads of 64; rows 256 bytes apart in a head, heads 4096 bytes apart
    const N2 = 128;
    const W2 = 8192;
    const D2 = 32768;
    const w2 = fill(new Int8Array(heap(), W2, N2 * K), () => Math.floor(Math.random() * 255) - 127);
    k.qmm(X, M, W2, N2, K, 1, 0, D2, 256, 4096);
    const y = new Float32Array(heap());
    for (let r = 0; r < M; r++)
      for (let j = 0; j < N2; j++) {
        let s = 0;
        for (let i = 0; i < K; i++) s += x[r * K + i] * w2[j * K + i];
        expect(y[(D2 + r * 256 + (j >> 6) * 4096 + (j & 63) * 4) / 4]).toBe(s);
      }
  });
});

describe('attend', () => {
  it('matches softmax attention, head by head', () => {
    const heads = 3;
    const t = 37;
    const Q = 0;
    const KK = 4096;
    const stride = 64 * 64 * 4; // room for 64 positions a head
    const VV = KK + heads * stride;
    const OUT = VV + heads * stride;
    const SC = OUT + 4096;
    const f = new Float32Array(heap());
    const q = new Float32Array(heads * 64).map(() => Math.random() - 0.5);
    f.set(q, Q / 4);
    for (let h = 0; h < heads; h++)
      for (let i = 0; i < t * 64; i++) {
        f[(KK + h * stride) / 4 + i] = 2 * Math.random() - 1;
        f[(VV + h * stride) / 4 + i] = Math.random() - 0.5;
      }
    k.attend(Q, KK, VV, t, heads, stride, OUT, SC);
    for (let h = 0; h < heads; h++) {
      const s = Array.from({ length: t }, (_, i) => {
        let d = 0;
        for (let c = 0; c < 64; c++) d += q[h * 64 + c] * f[(KK + h * stride) / 4 + i * 64 + c];
        return d;
      });
      const max = Math.max(...s);
      const e = s.map((x) => Math.exp(x - max));
      const sum = e.reduce((a, b) => a + b);
      for (let c = 0; c < 64; c++) {
        let o = 0;
        for (let i = 0; i < t; i++) o += (e[i] / sum) * f[(VV + h * stride) / 4 + i * 64 + c];
        expect(f[OUT / 4 + h * 64 + c]).toBeCloseTo(o, 5);
      }
    }
  });
});
