import { describe, expect, it } from 'vitest';
import { RELAXED_SIMD, kernels, quantParams, roundEven } from '../src/kernels';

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
    k.qmm(X, M, W, N, K, 0.01, B, D, N * 4, 0, 0);
    const y = new Float32Array(heap(), D, M * N);
    for (let r = 0; r < M; r++) for (let j = 0; j < N; j++) expect(y[r * N + j]).toBe(Math.fround(Math.fround(Math.fround(sums(r, j)) * Math.fround(0.01)) + bias[j]));
  });

  it("takes the weights' zero point away", () => {
    k.qmm(X, M, W, N, K, 1, 0, D, N * 4, 0, -3);
    const y = new Float32Array(heap(), D, M * N);
    for (let r = 0; r < M; r++)
      for (let j = 0; j < N; j++) {
        let s = 0;
        for (let i = 0; i < K; i++) s += x[r * K + i] * (w[j * K + i] + 3);
        expect(y[r * N + j]).toBe(s);
      }
  });

  it('stores head by head', () => {
    // 128 outputs = 2 heads of 64; rows 256 bytes apart in a head, heads 4096 bytes apart
    const N2 = 128;
    const W2 = 8192;
    const D2 = 32768;
    const w2 = fill(new Int8Array(heap(), W2, N2 * K), () => Math.floor(Math.random() * 255) - 127);
    k.qmm(X, M, W2, N2, K, 1, 0, D2, 256, 4096, 0);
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

describe('minmax, quant', () => {
  it('give DynamicQuantizeLinear\'s range and values', () => {
    const n = 24;
    const f = new Float32Array(heap(), 0, n);
    for (let i = 0; i < n; i++) f[i] = Math.sin(i * 1.7) * 3 + 0.5;
    k.minmax(0, n, 256);
    const [lo, hi] = new Float32Array(heap(), 256, 2);
    expect(lo).toBe(Math.min(0, ...f));
    expect(hi).toBe(Math.max(0, ...f));
    const { scale, zp } = quantParams(lo, hi);
    k.quant(0, n, scale, zp, 512);
    const q = new Int16Array(heap(), 512, n);
    for (let i = 0; i < n; i++) expect(q[i]).toBe(Math.min(255, Math.max(0, roundEven(Math.fround(f[i] / scale)) + zp)) - zp);
  });
});

describe('layernorm, gelu, add', () => {
  it('normalize rows', () => {
    const d = 8;
    const x = new Float32Array(heap(), 0, 2 * d);
    const g = new Float32Array(heap(), 128, d);
    const b = new Float32Array(heap(), 256, d);
    for (let i = 0; i < 2 * d; i++) x[i] = Math.cos(i) * 4;
    for (let i = 0; i < d; i++) (g[i] = 1 + i / 10), (b[i] = i / 5 - 0.3);
    k.layernorm(0, 2, d, 128, 256, 1e-5, 512);
    const y = new Float32Array(heap(), 512, 2 * d);
    for (let r = 0; r < 2; r++) {
      const row = Array.from(x.subarray(r * d, (r + 1) * d));
      const mean = row.reduce((a, c) => a + c) / d;
      const variance = row.reduce((a, c) => a + (c - mean) ** 2, 0) / d;
      for (let i = 0; i < d; i++) expect(y[r * d + i]).toBeCloseTo(((row[i] - mean) / Math.sqrt(variance + 1e-5)) * g[i] + b[i], 5);
    }
  });

  it('apply GELU (erf) in place, and add', () => {
    const n = 16;
    const x = new Float32Array(heap(), 0, n);
    const ref = Array.from({ length: n }, (_, i) => (i - 8) * 0.7);
    x.set(ref);
    k.gelu(0, n);
    // erf by its series, to 1e-12
    const erf = (z: number) => {
      let s = 0;
      let t = z;
      for (let m = 0; m < 60; m++) {
        s += t / (2 * m + 1);
        t *= (-z * z) / (m + 1);
      }
      return (2 / Math.sqrt(Math.PI)) * s;
    };
    for (let i = 0; i < n; i++) expect(x[i]).toBeCloseTo(ref[i] * 0.5 * (1 + erf(ref[i] / Math.SQRT2)), 5);
    const src = new Float32Array(heap(), 256, n);
    src.fill(1.5);
    const before = Array.from(x);
    k.add(0, 256, n);
    for (let i = 0; i < n; i++) expect(x[i]).toBe(Math.fround(before[i] + 1.5));
  });
});

describe.skipIf(!RELAXED_SIMD)('relaxed SIMD', () => {
  it('qmmr gives qmm\'s results exactly, with both zero points', () => {
    const M = 3;
    const N = 8;
    const K = 64;
    const zx = 117;
    const wzp = -5;
    const [XS, XH, XL, W, S, D1, D2] = [0, 1024, 2048, 3072, 4096, 8192, 12288];
    const q = Array.from({ length: M * K }, () => Math.floor(Math.random() * 256));
    const xs = new Int16Array(heap(), XS, M * K);
    const hi = new Uint8Array(heap(), XH, M * K);
    const lo = new Uint8Array(heap(), XL, M * K);
    for (let i = 0; i < M * K; i++) (xs[i] = q[i] - zx), (hi[i] = q[i] >> 7), (lo[i] = q[i] & 127);
    const w = fill(new Int8Array(heap(), W, N * K), () => Math.floor(Math.random() * 255) - 127);
    const wsum = new Int32Array(heap(), S, N);
    for (let j = 0; j < N; j++) wsum[j] = w.subarray(j * K, (j + 1) * K).reduce((a, b) => a + b, 0);
    k.qmm(XS, M, W, N, K, 0.5, 0, D1, N * 4, 0, wzp);
    k.qmmr!(XH, XL, M, W, N, K, 0.5, 0, D2, N * 4, 0, wzp, zx, S, 7);
    expect(Array.from(new Float32Array(heap(), D2, M * N))).toEqual(Array.from(new Float32Array(heap(), D1, M * N)));
  });

  it('quantsplit gives quant\'s values, split in two', () => {
    const n = 32;
    const f = new Float32Array(heap(), 0, n);
    for (let i = 0; i < n; i++) f[i] = Math.sin(i * 0.9) * 2;
    const { scale, zp } = quantParams(-2, 2);
    k.quant(0, n, scale, zp, 512);
    k.quantsplit!(0, n, scale, zp, 1024, 2048);
    const q16 = new Int16Array(heap(), 512, n);
    const hi = new Uint8Array(heap(), 1024, n);
    const lo = new Uint8Array(heap(), 2048, n);
    for (let i = 0; i < n; i++) expect(hi[i] * 128 + lo[i] - zp).toBe(q16[i]);
  });
});

describe('rowquant, attend8', () => {
  it('quantize rows to int8 and attend about as attend does', () => {
    const heads = 3;
    const t = 41;
    const rows = 48; // room per head
    const f = new Float32Array(heap());
    const [Q, KF, VF, K8, V8, KS, VS, OUT, OUT8, SC] = [0, 4096, 4096 + 147456, 300000, 320000, 340000, 341000, 342000, 343000, 344000];
    const q = Array.from({ length: heads * 64 }, () => Math.random() - 0.5);
    f.set(q, Q / 4);
    for (let i = 0; i < heads * rows * 64; i++) {
      f[KF / 4 + i] = 2 * Math.random() - 1;
      f[VF / 4 + i] = Math.random() - 0.5;
    }
    for (let h = 0; h < heads; h++) {
      k.rowquant(KF + h * rows * 256, t, K8 + h * rows * 64, KS + h * rows * 4);
      k.rowquant(VF + h * rows * 256, t, V8 + h * rows * 64, VS + h * rows * 4);
    }
    // a row back from int8: within half a step of the scale
    const k8 = new Int8Array(heap(), K8, 64);
    const ks = new Float32Array(heap(), KS, 1)[0];
    for (let c = 0; c < 64; c++) expect(Math.abs(k8[c] * ks - f[KF / 4 + c])).toBeLessThanOrEqual(ks / 2 + 1e-7);
    k.attend(Q, KF, VF, t, heads, rows * 256, OUT, SC);
    k.attend8(Q, K8, KS, V8, VS, t, heads, rows * 64, rows * 4, OUT8, SC);
    const ref = new Float32Array(heap(), OUT, heads * 64);
    const got = new Float32Array(heap(), OUT8, heads * 64);
    let p = 0;
    let e = 0;
    for (let i = 0; i < heads * 64; i++) {
      p += ref[i] ** 2;
      e += (ref[i] - got[i]) ** 2;
    }
    expect(10 * Math.log10(p / e)).toBeGreaterThan(35);
  });
});
