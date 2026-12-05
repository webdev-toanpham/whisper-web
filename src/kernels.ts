// WebAssembly SIMD kernels for the decoder's steps (decoder.ts), with their data in the
// module's memory, which JavaScript reads too: one copy of everything. The module is a few
// hundred bytes, assembled here rather than shipped as a binary.
//
// - qmm: rows of activations (int16, their quantization's zero point already taken away)
//   times int8 weight rows, int32 sums (i32x4.dot_i16x8_s), then scaled, a bias added, and
//   stored either plainly or head by head (for attention caches).
// - attend: one query per head against cached keys and values: scores, softmax (a SIMD exp),
//   then the values' weighted sum.

// ── Assembling ────────────────────────────────────────────────────────────────────────

const uleb = (n: number): number[] => {
  const out: number[] = [];
  do {
    let b = n & 0x7f;
    n >>>= 7;
    if (n) b |= 0x80;
    out.push(b);
  } while (n);
  return out;
};
const sleb = (n: number): number[] => {
  const out: number[] = [];
  for (;;) {
    const b = n & 0x7f;
    n >>= 7;
    if ((n === 0 && !(b & 0x40)) || (n === -1 && b & 0x40)) return [...out, b];
    out.push(b | 0x80);
  }
};
const vec = (items: number[][]) => [...uleb(items.length), ...items.flat()];
const str = (s: string) => vec([...s].map((c) => [c.charCodeAt(0)]));
const section = (id: number, body: number[]) => [id, ...uleb(body.length), ...body];
const f32bytes = (x: number) => [...new Uint8Array(Float32Array.of(x).buffer)];

const [I32, F32, V128] = [0x7f, 0x7d, 0x7b];
const get = (i: number) => [0x20, ...uleb(i)];
const set = (i: number) => [0x21, ...uleb(i)];
const tee = (i: number) => [0x22, ...uleb(i)];
const i32 = (n: number) => [0x41, ...sleb(n)];
const f32 = (x: number) => [0x43, ...f32bytes(x)];
const op = {
  add: [0x6a], sub: [0x6b], mul: [0x6c], and: [0x71], shl: [0x74], shrU: [0x76],
  ltU: [0x49], geU: [0x4f], eqz: [0x45], ne: [0x47],
  fadd: [0x92], fsub: [0x93], fmul: [0x94], fdiv: [0x95], fmax: [0x97],
  fconvertI32S: [0xb2],
};
const [BLOCK, LOOP, END] = [[0x02, 0x40], [0x03, 0x40], [0x0b]];
const brIf = (d: number) => [0x0d, d];
const br = (d: number) => [0x0c, d];
const f32Load = (offset = 0) => [0x2a, 2, ...uleb(offset)];
const f32Store = (offset = 0) => [0x38, 2, ...uleb(offset)];
const simd = (code: number, ...imm: number[]) => [0xfd, ...uleb(code), ...imm];
const v = {
  load: (offset = 0) => simd(0x00, 4, ...uleb(offset)),
  store: (offset = 0) => simd(0x0b, 4, ...uleb(offset)),
  const: (bytes: number[]) => simd(0x0c, ...bytes),
  zero: () => simd(0x0c, ...new Array(16).fill(0)),
  f32splat: simd(0x13),
  i32lane: (l: number) => simd(0x1b, l),
  f32lane: (l: number) => simd(0x1f, l),
  extLow: simd(0x87), // i16x8.extend_low_i8x16_s
  extHigh: simd(0x88), // i16x8.extend_high_i8x16_s
  dot: simd(0xba), // i32x4.dot_i16x8_s
  i32add: simd(0xae),
  i32shl: simd(0xab),
  fadd: simd(0xe4),
  fsub: simd(0xe5),
  fmul: simd(0xe6),
  fmax: simd(0xe9),
  fnearest: simd(0x6a),
  truncSat: simd(0xf8), // i32x4.trunc_sat_f32x4_s
  convert: simd(0xfa), // f32x4.convert_i32x4_s
};
const fconst4 = (x: number) => v.const([...f32bytes(x), ...f32bytes(x), ...f32bytes(x), ...f32bytes(x)]);
const iconst4 = (x: number) => v.const(new Array(4).fill(0).flatMap(() => [...new Uint8Array(Int32Array.of(x).buffer)]));

/** Locals after the parameters, grouped by type. */
const locals = (groups: [number, number][]) => vec(groups.map(([n, t]) => [...uleb(n), t]));
/** A function's entry in the code section: its size, its locals, its code. */
const body = (decl: number[], code: number[]) => {
  const content = [...decl, ...code, ...END];
  return [...uleb(content.length), ...content];
};

// ── qmm ───────────────────────────────────────────────────────────────────────────────

// qmm(x, m, w, n, k, scale, bias, dst, dstRow, dstHead): for r < m, j < n:
//   y = f32(Σ_k x[r][k]·w[j][k]) · scale (+ bias[j] if bias)
// x: m rows of k int16, w: n rows of k int8; n a multiple of 4, k of 16. y goes to
// dst + r·dstRow + j·4, or, if dstHead, to dst + r·dstRow + (j / 64)·dstHead + (j % 64)·4.
const Q = { x: 0, m: 1, w: 2, n: 3, k: 4, scale: 5, bias: 6, dst: 7, dstRow: 8, dstHead: 9 };
const QL = { r: 10, xr: 11, j: 12, w0: 13, xp: 14, wp: 15, xend: 16, k2: 17, k3: 18, addr: 19, jq: 20 };
const QV = { a: [21, 22, 23, 24], xl: 25, xh: 26, wv: 27 };
const rowDot = (q: number, kOffset: number[]) => [
  ...get(QV.a[q]),
  ...get(QL.wp), ...kOffset, ...v.load(), ...set(QV.wv),
  ...get(QV.wv), ...v.extLow, ...get(QV.xl), ...v.dot, ...v.i32add,
  ...get(QV.wv), ...v.extHigh, ...get(QV.xh), ...v.dot, ...v.i32add,
  ...set(QV.a[q]),
];
const hsum = (a: number) => [...get(a), ...v.i32lane(0), ...get(a), ...v.i32lane(1), ...op.add, ...get(a), ...v.i32lane(2), ...op.add, ...get(a), ...v.i32lane(3), ...op.add];
const qmmStore = (q: number) => [
  // jq = j + q; addr = dst + r·dstRow + (dstHead ? (jq >> 6)·dstHead + (jq & 63)·4 : jq·4)
  ...get(QL.j), ...i32(q), ...op.add, ...set(QL.jq),
  ...get(Q.dst), ...get(QL.r), ...get(Q.dstRow), ...op.mul, ...op.add,
  ...get(Q.dstHead), ...op.eqz,
  0x04, I32, // if (result i32)
  ...get(QL.jq), ...i32(2), ...op.shl,
  0x05, // else
  ...get(QL.jq), ...i32(6), ...op.shrU, ...get(Q.dstHead), ...op.mul, ...get(QL.jq), ...i32(63), ...op.and, ...i32(2), ...op.shl, ...op.add,
  ...END,
  ...op.add, ...set(QL.addr),
  ...get(QL.addr),
  ...hsum(QV.a[q]), ...op.fconvertI32S, ...get(Q.scale), ...op.fmul,
  ...get(Q.bias),
  0x04, F32, // if (result f32)
  ...get(Q.bias), ...get(QL.jq), ...i32(2), ...op.shl, ...op.add, ...f32Load(),
  0x05,
  ...f32(0),
  ...END,
  ...op.fadd,
  ...f32Store(),
];
const qmmCode = body(
  locals([
    [11, I32], // r, xr, j, w0, xp, wp, xend, k2, k3, addr, jq
    [7, V128], // a0..a3, xl, xh, wv
  ]),
  [
    ...get(Q.k), ...i32(1), ...op.shl, ...set(QL.k2),
    ...get(Q.k), ...i32(3), ...op.mul, ...set(QL.k3),
    ...get(Q.x), ...set(QL.xr),
    ...i32(0), ...set(QL.r),
    ...BLOCK, ...LOOP, // rows
    ...get(QL.r), ...get(Q.m), ...op.geU, ...brIf(1),
    ...get(QL.xr), ...get(QL.k2), ...op.add, ...set(QL.xend),
    ...get(Q.w), ...set(QL.w0),
    ...i32(0), ...set(QL.j),
    ...BLOCK, ...LOOP, // groups of 4 weight rows
    ...get(QL.j), ...get(Q.n), ...op.geU, ...brIf(1),
    ...QV.a.flatMap((a) => [...v.zero(), ...set(a)]),
    ...get(QL.xr), ...set(QL.xp),
    ...get(QL.w0), ...set(QL.wp),
    ...LOOP, // 16 of k at a time
    ...get(QL.xp), ...v.load(0), ...set(QV.xl),
    ...get(QL.xp), ...v.load(16), ...set(QV.xh),
    ...rowDot(0, []),
    ...rowDot(1, [...get(Q.k), ...op.add]),
    ...rowDot(2, [...get(QL.k2), ...op.add]),
    ...rowDot(3, [...get(QL.k3), ...op.add]),
    ...get(QL.wp), ...i32(16), ...op.add, ...set(QL.wp),
    ...get(QL.xp), ...i32(32), ...op.add, ...tee(QL.xp),
    ...get(QL.xend), ...op.ltU, ...brIf(0),
    ...END,
    ...qmmStore(0), ...qmmStore(1), ...qmmStore(2), ...qmmStore(3),
    ...get(QL.w0), ...get(Q.k), ...i32(2), ...op.shl, ...op.add, ...set(QL.w0),
    ...get(QL.j), ...i32(4), ...op.add, ...set(QL.j),
    ...br(0), ...END, ...END,
    ...get(QL.xr), ...get(QL.k2), ...op.add, ...set(QL.xr),
    ...get(QL.r), ...i32(1), ...op.add, ...set(QL.r),
    ...br(0), ...END, ...END,
  ],
);

// ── attend ────────────────────────────────────────────────────────────────────────────

// attend(q, keys, values, t, heads, headStride, out, sc): for each head h (64 floats):
//   p = softmax(q_h · keys_h[i], i < t);  out_h = Σ_i p_i · values_h[i]
// keys_h, values_h: t rows of 64 floats at keys + h·headStride (values alike); sc: scratch,
// t rounded up to 4 floats. q is already scaled.
const A = { q: 0, keys: 1, values: 2, t: 3, heads: 4, headStride: 5, out: 6, sc: 7 };
const AL = { h: 8, kp: 9, vp: 10, i: 11, t4: 12, qh: 13 };
const AF = { max: 14, sum: 15 };
const AV = { q: Array.from({ length: 16 }, (_, d) => 16 + d), acc: Array.from({ length: 16 }, (_, d) => 32 + d), s: 48, x: 49, n: 50, p: 51 };

// exp(x) of a f32x4 on the stack, for x ≤ 0 (Cephes' expf): x = n·ln2 + r, e^r by a polynomial, 2^n into the exponent.
const expSimd = [
  ...fconst4(-87.3), ...v.fmax, ...set(AV.x),
  ...get(AV.x), ...fconst4(Math.LOG2E), ...v.fmul, ...v.fnearest, ...set(AV.n),
  ...get(AV.x), ...get(AV.n), ...fconst4(0.693359375), ...v.fmul, ...v.fsub,
  ...get(AV.n), ...fconst4(-2.12194440e-4), ...v.fmul, ...v.fsub, ...set(AV.x), // r
  ...fconst4(1.9875691500e-4),
  ...get(AV.x), ...v.fmul, ...fconst4(1.3981999507e-3), ...v.fadd,
  ...get(AV.x), ...v.fmul, ...fconst4(8.3334519073e-3), ...v.fadd,
  ...get(AV.x), ...v.fmul, ...fconst4(4.1665795894e-2), ...v.fadd,
  ...get(AV.x), ...v.fmul, ...fconst4(1.6666665459e-1), ...v.fadd,
  ...get(AV.x), ...v.fmul, ...fconst4(5.0000001201e-1), ...v.fadd,
  ...get(AV.x), ...v.fmul, ...get(AV.x), ...v.fmul, // · r²
  ...get(AV.x), ...v.fadd, ...fconst4(1), ...v.fadd, // + r + 1
  ...get(AV.n), ...v.truncSat, ...iconst4(127), ...v.i32add, ...i32(23), ...v.i32shl, // 2^n
  ...v.fmul,
];

const attendCode = body(
  locals([
    [6, I32], // h, kp, vp, i, t4, qh
    [2, F32], // max, sum
    [36, V128], // q ×16, acc ×16, s, x, n, p
  ]),
  [
    // t4 = t rounded up to 4; pad sc[t..t4) so that exp gives 0
    ...get(A.t), ...i32(3), ...op.add, ...i32(-4), ...op.and, ...set(AL.t4),
    ...i32(0), ...set(AL.h),
    ...BLOCK, ...LOOP, // heads
    ...get(AL.h), ...get(A.heads), ...op.geU, ...brIf(1),
    ...get(A.q), ...get(AL.h), ...i32(8), ...op.shl, ...op.add, ...set(AL.qh),
    ...AV.q.flatMap((r, d) => [...get(AL.qh), ...v.load(16 * d), ...set(r)]),
    ...get(A.keys), ...get(AL.h), ...get(A.headStride), ...op.mul, ...op.add, ...set(AL.kp),
    // scores
    ...f32(-3.4e38), ...set(AF.max),
    ...i32(0), ...set(AL.i),
    ...BLOCK, ...LOOP,
    ...get(AL.i), ...get(A.t), ...op.geU, ...brIf(1),
    ...get(AV.q[0]), ...get(AL.kp), ...v.load(0), ...v.fmul,
    ...AV.q.slice(1).flatMap((r, d) => [...get(r), ...get(AL.kp), ...v.load(16 * (d + 1)), ...v.fmul, ...v.fadd]),
    ...set(AV.s),
    ...get(A.sc), ...get(AL.i), ...i32(2), ...op.shl, ...op.add,
    ...get(AV.s), ...v.f32lane(0), ...get(AV.s), ...v.f32lane(1), ...op.fadd, ...get(AV.s), ...v.f32lane(2), ...get(AV.s), ...v.f32lane(3), ...op.fadd, ...op.fadd,
    ...tee(AF.sum), ...f32Store(),
    ...get(AF.max), ...get(AF.sum), ...op.fmax, ...set(AF.max),
    ...get(AL.kp), ...i32(256), ...op.add, ...set(AL.kp),
    ...get(AL.i), ...i32(1), ...op.add, ...set(AL.i),
    ...br(0), ...END, ...END,
    // padding
    ...BLOCK, ...LOOP,
    ...get(AL.i), ...get(AL.t4), ...op.geU, ...brIf(1),
    ...get(A.sc), ...get(AL.i), ...i32(2), ...op.shl, ...op.add, ...f32(-3.4e38), ...f32Store(),
    ...get(AL.i), ...i32(1), ...op.add, ...set(AL.i),
    ...br(0), ...END, ...END,
    // exp(s - max), and their sum
    ...v.zero(), ...set(AV.p),
    ...get(AF.max), ...v.f32splat, ...set(AV.n), // reused below; exp overwrites n, so keep max in s
    ...get(AV.n), ...set(AV.s),
    ...i32(0), ...set(AL.i),
    ...BLOCK, ...LOOP,
    ...get(AL.i), ...get(AL.t4), ...op.geU, ...brIf(1),
    ...get(A.sc), ...get(AL.i), ...i32(2), ...op.shl, ...op.add, // address, for the store
    ...get(A.sc), ...get(AL.i), ...i32(2), ...op.shl, ...op.add, ...v.load(), ...get(AV.s), ...v.fsub,
    ...expSimd,
    ...tee(AV.x), ...v.store(),
    ...get(AV.p), ...get(AV.x), ...v.fadd, ...set(AV.p),
    ...get(AL.i), ...i32(4), ...op.add, ...set(AL.i),
    ...br(0), ...END, ...END,
    ...f32(1),
    ...get(AV.p), ...v.f32lane(0), ...get(AV.p), ...v.f32lane(1), ...op.fadd, ...get(AV.p), ...v.f32lane(2), ...get(AV.p), ...v.f32lane(3), ...op.fadd, ...op.fadd,
    ...op.fdiv, ...set(AF.sum), // 1 / Σ
    // weighted sum of the values
    ...AV.acc.flatMap((r) => [...v.zero(), ...set(r)]),
    ...get(A.values), ...get(AL.h), ...get(A.headStride), ...op.mul, ...op.add, ...set(AL.vp),
    ...i32(0), ...set(AL.i),
    ...BLOCK, ...LOOP,
    ...get(AL.i), ...get(A.t), ...op.geU, ...brIf(1),
    ...get(A.sc), ...get(AL.i), ...i32(2), ...op.shl, ...op.add, ...f32Load(), ...v.f32splat, ...set(AV.p),
    ...AV.acc.flatMap((r, d) => [...get(r), ...get(AV.p), ...get(AL.vp), ...v.load(16 * d), ...v.fmul, ...v.fadd, ...set(r)]),
    ...get(AL.vp), ...i32(256), ...op.add, ...set(AL.vp),
    ...get(AL.i), ...i32(1), ...op.add, ...set(AL.i),
    ...br(0), ...END, ...END,
    ...get(AF.sum), ...v.f32splat, ...set(AV.p),
    ...AV.acc.flatMap((r, d) => [...get(A.out), ...get(AL.h), ...i32(8), ...op.shl, ...op.add, ...get(r), ...get(AV.p), ...v.fmul, ...v.store(16 * d)]),
    ...get(AL.h), ...i32(1), ...op.add, ...set(AL.h),
    ...br(0), ...END, ...END,
  ],
);

// ── The module ────────────────────────────────────────────────────────────────────────

function moduleBytes(): Uint8Array {
  const qmmType = [0x60, ...vec([I32, I32, I32, I32, I32, F32, I32, I32, I32, I32].map((t) => [t])), 0];
  const attendType = [0x60, ...vec(new Array(8).fill([I32])), 0];
  return Uint8Array.from([
    0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
    ...section(1, vec([qmmType, attendType])),
    ...section(2, vec([[...str('env'), ...str('memory'), 0x02, 0x00, 0x01]])), // memory import, min 1 page
    ...section(3, vec([[0], [1]])),
    ...section(7, vec([
      [...str('qmm'), 0x00, 0],
      [...str('attend'), 0x00, 1],
    ])),
    ...section(10, vec([qmmCode, attendCode])),
  ]);
}

export interface Kernels {
  qmm(x: number, m: number, w: number, n: number, k: number, scale: number, bias: number, dst: number, dstRow: number, dstHead: number): void;
  attend(q: number, keys: number, values: number, t: number, heads: number, headStride: number, out: number, sc: number): void;
}

let compiled: WebAssembly.Module | null = null;

/** The kernels, working in `memory`. */
export function kernels(memory: WebAssembly.Memory): Kernels {
  compiled ??= new WebAssembly.Module(moduleBytes() as Uint8Array<ArrayBuffer>);
  return new WebAssembly.Instance(compiled, { env: { memory } }).exports as unknown as Kernels;
}
