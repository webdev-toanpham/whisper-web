// WebAssembly SIMD kernels for the encoder and the decoder (wasm-encoder.ts, wasm-decoder.ts),
// with their data in the module's memory, which JavaScript reads too: one copy of everything.
// The module is a few kilobytes, assembled here rather than shipped as a binary.
//
// - qmm: rows of activations (int16, their quantization's zero point already taken away)
//   times int8 weight rows, int32 sums (i32x4.dot_i16x8_s), the weights' zero point taken
//   into account, then scaled, a bias added, and stored plainly or head by head.
// - attend: one query per head against keys and values: scores, softmax (a SIMD exp), then
//   the values' weighted sum.
// - minmax, quant: DynamicQuantizeLinear's two passes (range, then uint8 values), the
//   values written minus their zero point, as int16 for qmm.
// - layernorm, gelu (erf), add: the steps between.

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
  ltU: [0x49], geU: [0x4f], eqz: [0x45],
  fadd: [0x92], fsub: [0x93], fmul: [0x94], fdiv: [0x95], fmin: [0x96], fmax: [0x97], fsqrt: [0x91],
  fconvertI32S: [0xb2],
};
const [BLOCK, LOOP, END] = [[0x02, 0x40], [0x03, 0x40], [0x0b]];
const IF = (type: number) => [0x04, type];
const ELSE = [0x05];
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
  i16splat: simd(0x10),
  i32splat: simd(0x11),
  f32splat: simd(0x13),
  i32lane: (l: number) => simd(0x1b, l),
  f32lane: (l: number) => simd(0x1f, l),
  and: simd(0x4e),
  or: simd(0x50),
  extLow: simd(0x87), // i16x8.extend_low_i8x16_s
  extHigh: simd(0x88), // i16x8.extend_high_i8x16_s
  narrow: simd(0x85), // i16x8.narrow_i32x4_s
  narrowU8: simd(0x66), // i8x16.narrow_i16x8_u
  narrowI8: simd(0x65), // i8x16.narrow_i16x8_s
  ext32Low: simd(0xa7), // i32x4.extend_low_i16x8_s
  ext32High: simd(0xa8), // i32x4.extend_high_i16x8_s
  convert: simd(0xfa), // f32x4.convert_i32x4_s
  i8shrU: simd(0x6d), // i8x16.shr_u
  i8splat: simd(0x0f),
  rdot: simd(0x113), // i32x4.relaxed_dot_i8x16_i7x16_add_s (relaxed SIMD)
  dot: simd(0xba), // i32x4.dot_i16x8_s
  i32add: simd(0xae),
  i32shl: simd(0xab),
  i32min: simd(0xb6),
  i32max: simd(0xb8),
  fabs: simd(0xe0),
  fneg: simd(0xe1),
  fadd: simd(0xe4),
  fsub: simd(0xe5),
  fmul: simd(0xe6),
  fdiv: simd(0xe7),
  fmin: simd(0xe8),
  fmax: simd(0xe9),
  fnearest: simd(0x6a),
  truncSat: simd(0xf8), // i32x4.trunc_sat_f32x4_s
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
/** for (p = from; p < to; p += step) { code } — p, to: locals. */
const loopTo = (p: number, to: number, step: number, code: number[]) => [
  ...BLOCK, ...LOOP,
  ...get(p), ...get(to), ...op.geU, ...brIf(1),
  ...code,
  ...get(p), ...i32(step), ...op.add, ...set(p),
  ...br(0), ...END, ...END,
];
const hsumF = (a: number) => [...get(a), ...v.f32lane(0), ...get(a), ...v.f32lane(1), ...op.fadd, ...get(a), ...v.f32lane(2), ...get(a), ...v.f32lane(3), ...op.fadd, ...op.fadd];
const hsumI = (a: number) => [...get(a), ...v.i32lane(0), ...get(a), ...v.i32lane(1), ...op.add, ...get(a), ...v.i32lane(2), ...op.add, ...get(a), ...v.i32lane(3), ...op.add];

/**
 * exp(x) of the f32x4 on the stack, for x ≤ 0 (Cephes' expf): x = n·ln2 + r, e^r by a
 * polynomial, 2^n put in the exponent. xl, nl: two v128 locals it uses.
 */
const expOf = (xl: number, nl: number) => [
  ...fconst4(-87.3), ...v.fmax, ...set(xl),
  ...get(xl), ...fconst4(Math.LOG2E), ...v.fmul, ...v.fnearest, ...set(nl),
  ...get(xl), ...get(nl), ...fconst4(0.693359375), ...v.fmul, ...v.fsub,
  ...get(nl), ...fconst4(-2.12194440e-4), ...v.fmul, ...v.fsub, ...set(xl), // r
  ...fconst4(1.9875691500e-4),
  ...get(xl), ...v.fmul, ...fconst4(1.3981999507e-3), ...v.fadd,
  ...get(xl), ...v.fmul, ...fconst4(8.3334519073e-3), ...v.fadd,
  ...get(xl), ...v.fmul, ...fconst4(4.1665795894e-2), ...v.fadd,
  ...get(xl), ...v.fmul, ...fconst4(1.6666665459e-1), ...v.fadd,
  ...get(xl), ...v.fmul, ...fconst4(5.0000001201e-1), ...v.fadd,
  ...get(xl), ...v.fmul, ...get(xl), ...v.fmul, // · r²
  ...get(xl), ...v.fadd, ...fconst4(1), ...v.fadd, // + r + 1
  ...get(nl), ...v.truncSat, ...iconst4(127), ...v.i32add, ...i32(23), ...v.i32shl, // 2^n
  ...v.fmul,
];

// ── qmm ───────────────────────────────────────────────────────────────────────────────

// qmm(x, m, w, n, k, scale, bias, dst, dstRow, dstHead, wzp): for r < m, j < n:
//   y = f32(Σ_k x[r][k]·(w[j][k] − wzp)) · scale (+ bias[j] if bias)
// x: m rows of k int16, w: n rows of k int8; n a multiple of 4, k of 16. y goes to
// dst + r·dstRow + j·4, or, if dstHead, to dst + r·dstRow + (j / 64)·dstHead + (j % 64)·4.
const Q = { x: 0, m: 1, w: 2, n: 3, k: 4, scale: 5, bias: 6, dst: 7, dstRow: 8, dstHead: 9, wzp: 10 };
const QL = { r: 11, xr: 12, j: 13, w0: 14, xp: 15, wp: 16, xend: 17, k2: 18, k3: 19, addr: 20, jq: 21, rowsum: 22 };
const QV = { a: [23, 24, 25, 26], xl: 27, xh: 28, wv: 29, ones: 30 };
const rowDot = (q: number, kOffset: number[]) => [
  ...get(QV.a[q]),
  ...get(QL.wp), ...kOffset, ...v.load(), ...set(QV.wv),
  ...get(QV.wv), ...v.extLow, ...get(QV.xl), ...v.dot, ...v.i32add,
  ...get(QV.wv), ...v.extHigh, ...get(QV.xh), ...v.dot, ...v.i32add,
  ...set(QV.a[q]),
];
const qmmStore = (q: number) => [
  // jq = j + q; addr = dst + r·dstRow + (dstHead ? (jq >> 6)·dstHead + (jq & 63)·4 : jq·4)
  ...get(QL.j), ...i32(q), ...op.add, ...set(QL.jq),
  ...get(Q.dst), ...get(QL.r), ...get(Q.dstRow), ...op.mul, ...op.add,
  ...get(Q.dstHead), ...op.eqz,
  ...IF(I32),
  ...get(QL.jq), ...i32(2), ...op.shl,
  ...ELSE,
  ...get(QL.jq), ...i32(6), ...op.shrU, ...get(Q.dstHead), ...op.mul, ...get(QL.jq), ...i32(63), ...op.and, ...i32(2), ...op.shl, ...op.add,
  ...END,
  ...op.add, ...set(QL.addr),
  ...get(QL.addr),
  ...hsumI(QV.a[q]), ...get(Q.wzp), ...get(QL.rowsum), ...op.mul, ...op.sub,
  ...op.fconvertI32S, ...get(Q.scale), ...op.fmul,
  ...get(Q.bias),
  ...IF(F32),
  ...get(Q.bias), ...get(QL.jq), ...i32(2), ...op.shl, ...op.add, ...f32Load(),
  ...ELSE,
  ...f32(0),
  ...END,
  ...op.fadd,
  ...f32Store(),
];
const qmmCode = body(
  locals([
    [12, I32], // r, xr, j, w0, xp, wp, xend, k2, k3, addr, jq, rowsum
    [8, V128], // a0..a3, xl, xh, wv, ones
  ]),
  [
    ...get(Q.k), ...i32(1), ...op.shl, ...set(QL.k2),
    ...get(Q.k), ...i32(3), ...op.mul, ...set(QL.k3),
    ...i32(1), ...v.i16splat, ...set(QV.ones),
    ...get(Q.x), ...set(QL.xr),
    ...i32(0), ...set(QL.r),
    ...BLOCK, ...LOOP, // rows
    ...get(QL.r), ...get(Q.m), ...op.geU, ...brIf(1),
    ...get(QL.xr), ...get(QL.k2), ...op.add, ...set(QL.xend),
    // the row's sum, for the weights' zero point
    ...i32(0), ...set(QL.rowsum),
    ...get(Q.wzp),
    ...IF(0x40),
    ...v.zero(), ...set(QV.a[0]),
    ...get(QL.xr), ...set(QL.xp),
    ...LOOP,
    ...get(QV.a[0]), ...get(QL.xp), ...v.load(), ...get(QV.ones), ...v.dot, ...v.i32add, ...set(QV.a[0]),
    ...get(QL.xp), ...i32(16), ...op.add, ...tee(QL.xp),
    ...get(QL.xend), ...op.ltU, ...brIf(0),
    ...END,
    ...hsumI(QV.a[0]), ...set(QL.rowsum),
    ...END,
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
const attendCode = body(
  locals([
    [6, I32], // h, kp, vp, i, t4, qh
    [2, F32], // max, sum
    [36, V128], // q ×16, acc ×16, s, x, n, p
  ]),
  [
    // t4 = t rounded up to 4; sc[t..t4) padded so that exp gives about 0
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
    ...hsumF(AV.s),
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
    // exp(s − max), and their sum
    ...v.zero(), ...set(AV.p),
    ...get(AF.max), ...v.f32splat, ...set(AV.s),
    ...i32(0), ...set(AL.i),
    ...BLOCK, ...LOOP,
    ...get(AL.i), ...get(AL.t4), ...op.geU, ...brIf(1),
    ...get(A.sc), ...get(AL.i), ...i32(2), ...op.shl, ...op.add, // address, for the store
    ...get(A.sc), ...get(AL.i), ...i32(2), ...op.shl, ...op.add, ...v.load(), ...get(AV.s), ...v.fsub,
    ...expOf(AV.x, AV.n),
    ...tee(AV.x), ...v.store(),
    ...get(AV.p), ...get(AV.x), ...v.fadd, ...set(AV.p),
    ...get(AL.i), ...i32(4), ...op.add, ...set(AL.i),
    ...br(0), ...END, ...END,
    ...f32(1), ...hsumF(AV.p), ...op.fdiv, ...set(AF.sum), // 1 / Σ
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

// ── minmax, quant ─────────────────────────────────────────────────────────────────────

// minmax(x, n, out): out[0] = min(0, x[0, n)), out[1] = max(0, x[0, n)); n a multiple of 4.
const minmaxCode = body(locals([[2, I32], [3, V128]]), [
  // params x 0, n 1, out 2; locals p 3, end 4, lo 5, hi 6, x 7
  ...v.zero(), ...set(5), ...v.zero(), ...set(6),
  ...get(0), ...set(3),
  ...get(0), ...get(1), ...i32(2), ...op.shl, ...op.add, ...set(4),
  ...loopTo(3, 4, 16, [
    ...get(3), ...v.load(), ...set(7),
    ...get(5), ...get(7), ...v.fmin, ...set(5),
    ...get(6), ...get(7), ...v.fmax, ...set(6),
  ]),
  ...get(2),
  ...get(5), ...v.f32lane(0), ...get(5), ...v.f32lane(1), ...op.fmin, ...get(5), ...v.f32lane(2), ...get(5), ...v.f32lane(3), ...op.fmin, ...op.fmin,
  ...f32Store(0),
  ...get(2),
  ...get(6), ...v.f32lane(0), ...get(6), ...v.f32lane(1), ...op.fmax, ...get(6), ...v.f32lane(2), ...get(6), ...v.f32lane(3), ...op.fmax, ...op.fmax,
  ...f32Store(4),
]);

// quant(x, n, scale, zp, out): out[i] = clamp(round(x[i] / scale) + zp, 0, 255) − zp as int16
// (round half to even); n a multiple of 8.
const quantCode = body(locals([[3, I32], [4, V128]]), [
  // params x 0, n 1, scale 2 (f32), zp 3, out 4; locals p 5, end 6, o 7, s 8, lo 9, hi 10, a 11
  ...get(2), ...v.f32splat, ...set(8),
  ...i32(0), ...get(3), ...op.sub, ...v.i32splat, ...set(9),
  ...i32(255), ...get(3), ...op.sub, ...v.i32splat, ...set(10),
  ...get(0), ...set(5), ...get(4), ...set(7),
  ...get(0), ...get(1), ...i32(2), ...op.shl, ...op.add, ...set(6),
  ...loopTo(5, 6, 32, [
    ...get(7),
    ...get(5), ...v.load(0), ...get(8), ...v.fdiv, ...v.fnearest, ...v.truncSat, ...get(9), ...v.i32max, ...get(10), ...v.i32min,
    ...get(5), ...v.load(16), ...get(8), ...v.fdiv, ...v.fnearest, ...v.truncSat, ...get(9), ...v.i32max, ...get(10), ...v.i32min,
    ...v.narrow, ...v.store(),
    ...get(7), ...i32(16), ...op.add, ...set(7),
  ]),
]);

// ── layernorm, gelu, add ──────────────────────────────────────────────────────────────

// layernorm(x, rows, d, gamma, beta, eps, out): each row of d floats normalized as the
// graphs compute it (mean, then the mean of squared differences); d a multiple of 4.
const layernormCode = body(locals([[6, I32], [2, F32], [4, V128]]), [
  // params x 0, rows 1, d 2, gamma 3, beta 4, eps 5 (f32), out 6
  // locals r 7, p 8, end 9, g 10, b 11, o 12, mean 13, inv 14, acc 15, t 16, mv 17, iv 18
  ...i32(0), ...set(7),
  ...BLOCK, ...LOOP,
  ...get(7), ...get(1), ...op.geU, ...brIf(1),
  // mean
  ...v.zero(), ...set(15),
  ...get(0), ...get(7), ...get(2), ...op.mul, ...i32(2), ...op.shl, ...op.add, ...set(8),
  ...get(8), ...get(2), ...i32(2), ...op.shl, ...op.add, ...set(9),
  ...loopTo(8, 9, 16, [...get(15), ...get(8), ...v.load(), ...v.fadd, ...set(15)]),
  ...hsumF(15), ...get(2), ...op.fconvertI32S, ...op.fdiv, ...tee(13), ...v.f32splat, ...set(17),
  // variance
  ...v.zero(), ...set(15),
  ...get(0), ...get(7), ...get(2), ...op.mul, ...i32(2), ...op.shl, ...op.add, ...set(8),
  ...loopTo(8, 9, 16, [...get(8), ...v.load(), ...get(17), ...v.fsub, ...tee(16), ...get(16), ...v.fmul, ...get(15), ...v.fadd, ...set(15)]),
  ...f32(1), ...hsumF(15), ...get(2), ...op.fconvertI32S, ...op.fdiv, ...get(5), ...op.fadd, ...op.fsqrt, ...op.fdiv, ...v.f32splat, ...set(18),
  // (x − mean) · inv · gamma + beta
  ...get(0), ...get(7), ...get(2), ...op.mul, ...i32(2), ...op.shl, ...op.add, ...set(8),
  ...get(6), ...get(7), ...get(2), ...op.mul, ...i32(2), ...op.shl, ...op.add, ...set(12),
  ...get(3), ...set(10), ...get(4), ...set(11),
  ...loopTo(8, 9, 16, [
    ...get(12),
    ...get(8), ...v.load(), ...get(17), ...v.fsub, ...get(18), ...v.fmul, ...get(10), ...v.load(), ...v.fmul, ...get(11), ...v.load(), ...v.fadd,
    ...v.store(),
    ...get(10), ...i32(16), ...op.add, ...set(10),
    ...get(11), ...i32(16), ...op.add, ...set(11),
    ...get(12), ...i32(16), ...op.add, ...set(12),
  ]),
  ...get(7), ...i32(1), ...op.add, ...set(7),
  ...br(0), ...END, ...END,
]);

// gelu(x, n): x · (1 + erf(x / √2)) / 2 in place, erf by Abramowitz and Stegun 7.1.26
// (error under 1.5e-7); n a multiple of 4.
const geluCode = body(locals([[2, I32], [7, V128]]), [
  // params x 0, n 1; locals p 2, end 3, x 4, z 5, a 6, t 7, ex 8, en 9, y 10
  ...get(0), ...set(2),
  ...get(0), ...get(1), ...i32(2), ...op.shl, ...op.add, ...set(3),
  ...loopTo(2, 3, 16, [
    ...get(2), ...v.load(), ...tee(4), ...fconst4(1.4142135381698608), ...v.fdiv, ...tee(5), ...v.fabs, ...set(6),
    ...fconst4(1), ...fconst4(1), ...get(6), ...fconst4(0.3275911), ...v.fmul, ...v.fadd, ...v.fdiv, ...set(7), // t
    ...fconst4(1.061405429), ...get(7), ...v.fmul, ...fconst4(-1.453152027), ...v.fadd,
    ...get(7), ...v.fmul, ...fconst4(1.421413741), ...v.fadd,
    ...get(7), ...v.fmul, ...fconst4(-0.284496736), ...v.fadd,
    ...get(7), ...v.fmul, ...fconst4(0.254829592), ...v.fadd,
    ...get(7), ...v.fmul, ...set(10), // the polynomial
    ...get(6), ...get(6), ...v.fmul, ...v.fneg, ...expOf(8, 9), // e^(−a²)
    ...get(10), ...v.fmul, ...set(10),
    ...fconst4(1), ...get(10), ...v.fsub, // erf(|z|)
    ...get(5), ...iconst4(-0x80000000), ...v.and, ...v.or, // with z's sign
    ...fconst4(1), ...v.fadd, ...get(4), ...v.fmul, ...fconst4(0.5), ...v.fmul, ...set(10),
    ...get(2), ...get(10), ...v.store(),
  ]),
]);

// add(dst, src, n): dst[i] += src[i]; n a multiple of 4.
const addCode = body(locals([[3, I32]]), [
  // params dst 0, src 1, n 2; locals p 3, q 4, end 5
  ...get(0), ...set(3), ...get(1), ...set(4),
  ...get(0), ...get(2), ...i32(2), ...op.shl, ...op.add, ...set(5),
  ...loopTo(3, 5, 16, [
    ...get(3), ...get(3), ...v.load(), ...get(4), ...v.load(), ...v.fadd, ...v.store(),
    ...get(4), ...i32(16), ...op.add, ...set(4),
  ]),
]);

// ── Relaxed SIMD: qmmr, quantsplit ────────────────────────────────────────────────────

// Where relaxed SIMD is (Chrome, Edge, Firefox; not Safari), i32x4.relaxed_dot_i8x16_i7x16_add_s
// sums 16 int8 products in one instruction, but its second operand must be 7-bit (0–127) for
// the same result everywhere. So activations (uint8, or 12 bits for the logits) are split in
// two: q = hi · 128 + lo, both 0–127, and summed by two such instructions: the same int32 sums
// as qmm, in fewer instructions.

// qmmr(xhi, xlo, m, w, n, k, scale, bias, dst, dstRow, dstHead, wzp, zx, wsum, shift): as qmm,
// with x as two byte rows (hi, lo: q = hi << shift + lo, q's zero point zx) and wsum[j] = Σ_k w[j][k]:
//   Σ (w − wzp)(q − zx) = Σ w·q − zx·wsum[j] − wzp·Σ q + k·wzp·zx
const R = { xhi: 0, xlo: 1, m: 2, w: 3, n: 4, k: 5, scale: 6, bias: 7, dst: 8, dstRow: 9, dstHead: 10, wzp: 11, zx: 12, wsum: 13, shift: 14 };
const RL = { r: 15, xh: 16, xl: 17, j: 18, w0: 19, ph: 20, pl: 21, wp: 22, end: 23, k2: 24, k3: 25, addr: 26, jq: 27, qsum: 28, cst: 29 };
const RV = { hi: [30, 31, 32, 33], lo: [34, 35, 36, 37], vh: 38, vl: 39, wv: 40, ones: 41 };
const rRowDot = (q: number, kOffset: number[]) => [
  ...get(RL.wp), ...kOffset, ...v.load(), ...set(RV.wv),
  ...get(RV.wv), ...get(RV.vh), ...get(RV.hi[q]), ...v.rdot, ...set(RV.hi[q]),
  ...get(RV.wv), ...get(RV.vl), ...get(RV.lo[q]), ...v.rdot, ...set(RV.lo[q]),
];
const qmmrStore = (q: number) => [
  ...get(RL.j), ...i32(q), ...op.add, ...set(RL.jq),
  ...get(R.dst), ...get(RL.r), ...get(R.dstRow), ...op.mul, ...op.add,
  ...get(R.dstHead), ...op.eqz,
  ...IF(I32),
  ...get(RL.jq), ...i32(2), ...op.shl,
  ...ELSE,
  ...get(RL.jq), ...i32(6), ...op.shrU, ...get(R.dstHead), ...op.mul, ...get(RL.jq), ...i32(63), ...op.and, ...i32(2), ...op.shl, ...op.add,
  ...END,
  ...op.add, ...set(RL.addr),
  ...get(RL.addr),
  ...hsumI(RV.hi[q]), ...get(R.shift), ...op.shl, ...hsumI(RV.lo[q]), ...op.add,
  ...get(R.zx), ...get(R.wsum), ...get(RL.jq), ...i32(2), ...op.shl, ...op.add, ...[0x28, 2, 0], ...op.mul, ...op.sub, // − zx·wsum[jq]
  ...get(R.wzp), ...get(RL.qsum), ...op.mul, ...op.sub,
  ...get(RL.cst), ...op.add,
  ...op.fconvertI32S, ...get(R.scale), ...op.fmul,
  ...get(R.bias),
  ...IF(F32),
  ...get(R.bias), ...get(RL.jq), ...i32(2), ...op.shl, ...op.add, ...f32Load(),
  ...ELSE,
  ...f32(0),
  ...END,
  ...op.fadd,
  ...f32Store(),
];
const qmmrCode = body(
  locals([
    [15, I32], // r, xh, xl, j, w0, ph, pl, wp, end, k2, k3, addr, jq, qsum, cst
    [12, V128], // hi ×4, lo ×4, vh, vl, wv, ones
  ]),
  [
    ...get(R.k), ...i32(1), ...op.shl, ...set(RL.k2),
    ...get(R.k), ...i32(3), ...op.mul, ...set(RL.k3),
    ...get(R.k), ...get(R.wzp), ...op.mul, ...get(R.zx), ...op.mul, ...set(RL.cst),
    ...i32(1), ...v.i8splat, ...set(RV.ones),
    ...get(R.xhi), ...set(RL.xh), ...get(R.xlo), ...set(RL.xl),
    ...i32(0), ...set(RL.r),
    ...BLOCK, ...LOOP, // rows
    ...get(RL.r), ...get(R.m), ...op.geU, ...brIf(1),
    ...get(RL.xh), ...get(R.k), ...op.add, ...set(RL.end),
    // Σ q = (Σ hi << shift) + Σ lo
    ...v.zero(), ...set(RV.hi[0]), ...v.zero(), ...set(RV.lo[0]),
    ...get(RL.xh), ...set(RL.ph), ...get(RL.xl), ...set(RL.pl),
    ...LOOP,
    ...get(RV.ones), ...get(RL.ph), ...v.load(), ...get(RV.hi[0]), ...v.rdot, ...set(RV.hi[0]),
    ...get(RV.ones), ...get(RL.pl), ...v.load(), ...get(RV.lo[0]), ...v.rdot, ...set(RV.lo[0]),
    ...get(RL.pl), ...i32(16), ...op.add, ...set(RL.pl),
    ...get(RL.ph), ...i32(16), ...op.add, ...tee(RL.ph),
    ...get(RL.end), ...op.ltU, ...brIf(0),
    ...END,
    ...hsumI(RV.hi[0]), ...get(R.shift), ...op.shl, ...hsumI(RV.lo[0]), ...op.add, ...set(RL.qsum),
    ...get(R.w), ...set(RL.w0),
    ...i32(0), ...set(RL.j),
    ...BLOCK, ...LOOP, // groups of 4 weight rows
    ...get(RL.j), ...get(R.n), ...op.geU, ...brIf(1),
    ...[...RV.hi, ...RV.lo].flatMap((a) => [...v.zero(), ...set(a)]),
    ...get(RL.xh), ...set(RL.ph), ...get(RL.xl), ...set(RL.pl),
    ...get(RL.w0), ...set(RL.wp),
    ...LOOP, // 16 of k at a time
    ...get(RL.ph), ...v.load(), ...set(RV.vh),
    ...get(RL.pl), ...v.load(), ...set(RV.vl),
    ...rRowDot(0, []),
    ...rRowDot(1, [...get(R.k), ...op.add]),
    ...rRowDot(2, [...get(RL.k2), ...op.add]),
    ...rRowDot(3, [...get(RL.k3), ...op.add]),
    ...get(RL.wp), ...i32(16), ...op.add, ...set(RL.wp),
    ...get(RL.pl), ...i32(16), ...op.add, ...set(RL.pl),
    ...get(RL.ph), ...i32(16), ...op.add, ...tee(RL.ph),
    ...get(RL.end), ...op.ltU, ...brIf(0),
    ...END,
    ...qmmrStore(0), ...qmmrStore(1), ...qmmrStore(2), ...qmmrStore(3),
    ...get(RL.w0), ...get(R.k), ...i32(2), ...op.shl, ...op.add, ...set(RL.w0),
    ...get(RL.j), ...i32(4), ...op.add, ...set(RL.j),
    ...br(0), ...END, ...END,
    ...get(RL.xh), ...get(R.k), ...op.add, ...set(RL.xh),
    ...get(RL.xl), ...get(R.k), ...op.add, ...set(RL.xl),
    ...get(RL.r), ...i32(1), ...op.add, ...set(RL.r),
    ...br(0), ...END, ...END,
  ],
);

// quantsplit(x, n, scale, zp, hi, lo): q = clamp(round(x[i] / scale) + zp, 0, 255) as two byte
// arrays, hi = q >> 7 and lo = q & 127; n a multiple of 16.
const quantsplitCode = body(locals([[4, I32], [8, V128]]), [
  // params x 0, n 1, scale 2 (f32), zp 3, hi 4, lo 5; locals p 6, end 7, h 8, l 9; s 10, z 11, zero 12, max 13, a 14, b 15, q 16, mask 17
  ...get(2), ...v.f32splat, ...set(10),
  ...get(3), ...v.i32splat, ...set(11),
  ...v.zero(), ...set(12),
  ...i32(255), ...v.i32splat, ...set(13),
  ...i32(127), ...v.i8splat, ...set(17),
  ...get(0), ...set(6), ...get(4), ...set(8), ...get(5), ...set(9),
  ...get(0), ...get(1), ...i32(2), ...op.shl, ...op.add, ...set(7),
  ...loopTo(6, 7, 64, [
    ...[0, 16].flatMap((o) => [...get(6), ...v.load(o), ...get(10), ...v.fdiv, ...v.fnearest, ...v.truncSat, ...get(11), ...v.i32add, ...get(12), ...v.i32max, ...get(13), ...v.i32min]),
    ...v.narrow, ...set(14),
    ...[32, 48].flatMap((o) => [...get(6), ...v.load(o), ...get(10), ...v.fdiv, ...v.fnearest, ...v.truncSat, ...get(11), ...v.i32add, ...get(12), ...v.i32max, ...get(13), ...v.i32min]),
    ...v.narrow, ...set(15),
    ...get(14), ...get(15), ...v.narrowU8, ...set(16),
    ...get(8), ...get(16), ...i32(7), ...v.i8shrU, ...v.store(),
    ...get(9), ...get(16), ...get(17), ...v.and, ...v.store(),
    ...get(8), ...i32(16), ...op.add, ...set(8),
    ...get(9), ...i32(16), ...op.add, ...set(9),
  ]),
]);

/** Whether this engine has relaxed SIMD (its relaxed int8 dot product). */
export const RELAXED_SIMD: boolean = (() => {
  try {
    const code = body(locals([]), [...v.zero(), ...v.zero(), ...v.zero(), ...v.rdot, 0x1a]); // drop
    return WebAssembly.validate(
      Uint8Array.from([0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, ...section(1, vec([[0x60, 0, 0]])), ...section(3, vec([[0]])), ...section(10, vec([code]))]),
    );
  } catch {
    return false;
  }
})();

// ── int8 attention caches: rowquant, attend8 ──────────────────────────────────────────

// rowquant(src, rows, dst, scales): each row of 64 floats as 64 int8 and a scale (absmax / 127).
const rowquantCode = body(locals([[4, I32], [2, F32], [4, V128]]), [
  // params src 0, rows 1, dst 2, scales 3; locals r 4, p 5, d 6, s 7; absmax 8, inv 9; m 10, a 11, b 12, vi 13
  ...get(0), ...set(5), ...get(2), ...set(6), ...get(3), ...set(7),
  ...i32(0), ...set(4),
  ...BLOCK, ...LOOP,
  ...get(4), ...get(1), ...op.geU, ...brIf(1),
  ...v.zero(), ...set(10),
  ...Array.from({ length: 16 }, (_, d) => [...get(10), ...get(5), ...v.load(16 * d), ...v.fabs, ...v.fmax, ...set(10)]).flat(),
  ...get(10), ...v.f32lane(0), ...get(10), ...v.f32lane(1), ...op.fmax, ...get(10), ...v.f32lane(2), ...get(10), ...v.f32lane(3), ...op.fmax, ...op.fmax, ...set(8),
  ...get(7), ...get(8), ...f32(1 / 127), ...op.fmul, ...f32Store(),
  ...get(8), ...f32(0), ...[0x5e], // f32.gt
  ...IF(F32), ...f32(127), ...get(8), ...op.fdiv, ...ELSE, ...f32(0), ...END,
  ...v.f32splat, ...set(13),
  ...Array.from({ length: 4 }, (_, c) => [
    ...get(6),
    ...get(5), ...v.load(64 * c), ...get(13), ...v.fmul, ...v.fnearest, ...v.truncSat,
    ...get(5), ...v.load(64 * c + 16), ...get(13), ...v.fmul, ...v.fnearest, ...v.truncSat, ...v.narrow,
    ...get(5), ...v.load(64 * c + 32), ...get(13), ...v.fmul, ...v.fnearest, ...v.truncSat,
    ...get(5), ...v.load(64 * c + 48), ...get(13), ...v.fmul, ...v.fnearest, ...v.truncSat, ...v.narrow,
    ...v.narrowI8, ...v.store(16 * c),
  ]).flat(),
  ...get(5), ...i32(256), ...op.add, ...set(5),
  ...get(6), ...i32(64), ...op.add, ...set(6),
  ...get(7), ...i32(4), ...op.add, ...set(7),
  ...get(4), ...i32(1), ...op.add, ...set(4),
  ...br(0), ...END, ...END,
]);

// attend8(q, keys, kscales, values, vscales, t, heads, stride, sstride, out, sc): attend, with
// keys and values as int8 rows (rowquant) and their scales; each head's rows `stride` bytes
// apart, its scales `sstride`. Scores in int32: q quantized to int16 per head, times the keys.
const B8 = { q: 0, k: 1, ks: 2, v: 3, vs: 4, t: 5, heads: 6, stride: 7, sstride: 8, out: 9, sc: 10 };
const B8L = { h: 11, kp: 12, vp: 13, i: 14, t4: 15, qh: 16, ksp: 17, vsp: 18 };
const B8F = { max: 19, sum: 20, sq: 21 };
const B8V = { q16: Array.from({ length: 8 }, (_, c) => 22 + c), acc: Array.from({ length: 16 }, (_, d) => 30 + d), s: 46, x: 47, n: 48, p: 49, m: 50, kv: 51, w: 52 };
const attend8Code = body(
  locals([
    [8, I32], // h, kp, vp, i, t4, qh, ksp, vsp
    [3, F32], // max, sum, sq
    [31, V128], // q16 ×8, acc ×16, s, x, n, p, m, kv, w
  ]),
  [
    ...get(B8.t), ...i32(3), ...op.add, ...i32(-4), ...op.and, ...set(B8L.t4),
    ...i32(0), ...set(B8L.h),
    ...BLOCK, ...LOOP, // heads
    ...get(B8L.h), ...get(B8.heads), ...op.geU, ...brIf(1),
    ...get(B8.q), ...get(B8L.h), ...i32(8), ...op.shl, ...op.add, ...set(B8L.qh),
    // q as int16: sq = absmax / 32767
    ...v.zero(), ...set(B8V.m),
    ...Array.from({ length: 16 }, (_, d) => [...get(B8V.m), ...get(B8L.qh), ...v.load(16 * d), ...v.fabs, ...v.fmax, ...set(B8V.m)]).flat(),
    ...get(B8V.m), ...v.f32lane(0), ...get(B8V.m), ...v.f32lane(1), ...op.fmax, ...get(B8V.m), ...v.f32lane(2), ...get(B8V.m), ...v.f32lane(3), ...op.fmax, ...op.fmax,
    ...tee(B8F.sum), ...f32(1 / 32767), ...op.fmul, ...set(B8F.sq),
    ...get(B8F.sum), ...f32(0), ...[0x5e],
    ...IF(F32), ...f32(32767), ...get(B8F.sum), ...op.fdiv, ...ELSE, ...f32(0), ...END,
    ...v.f32splat, ...set(B8V.w),
    ...B8V.q16.flatMap((r, c) => [
      ...get(B8L.qh), ...v.load(32 * c), ...get(B8V.w), ...v.fmul, ...v.fnearest, ...v.truncSat,
      ...get(B8L.qh), ...v.load(32 * c + 16), ...get(B8V.w), ...v.fmul, ...v.fnearest, ...v.truncSat,
      ...v.narrow, ...set(r),
    ]),
    ...get(B8.k), ...get(B8L.h), ...get(B8.stride), ...op.mul, ...op.add, ...set(B8L.kp),
    ...get(B8.ks), ...get(B8L.h), ...get(B8.sstride), ...op.mul, ...op.add, ...set(B8L.ksp),
    // scores
    ...f32(-3.4e38), ...set(B8F.max),
    ...i32(0), ...set(B8L.i),
    ...BLOCK, ...LOOP,
    ...get(B8L.i), ...get(B8.t), ...op.geU, ...brIf(1),
    ...v.zero(), ...set(B8V.s),
    ...Array.from({ length: 4 }, (_, c) => [
      ...get(B8L.kp), ...v.load(16 * c), ...set(B8V.kv),
      ...get(B8V.s), ...get(B8V.kv), ...v.extLow, ...get(B8V.q16[2 * c]), ...v.dot, ...v.i32add,
      ...get(B8V.kv), ...v.extHigh, ...get(B8V.q16[2 * c + 1]), ...v.dot, ...v.i32add, ...set(B8V.s),
    ]).flat(),
    ...get(B8.sc), ...get(B8L.i), ...i32(2), ...op.shl, ...op.add,
    ...hsumI(B8V.s), ...op.fconvertI32S, ...get(B8F.sq), ...op.fmul, ...get(B8L.ksp), ...f32Load(), ...op.fmul,
    ...tee(B8F.sum), ...f32Store(),
    ...get(B8F.max), ...get(B8F.sum), ...op.fmax, ...set(B8F.max),
    ...get(B8L.kp), ...i32(64), ...op.add, ...set(B8L.kp),
    ...get(B8L.ksp), ...i32(4), ...op.add, ...set(B8L.ksp),
    ...get(B8L.i), ...i32(1), ...op.add, ...set(B8L.i),
    ...br(0), ...END, ...END,
    // padding
    ...BLOCK, ...LOOP,
    ...get(B8L.i), ...get(B8L.t4), ...op.geU, ...brIf(1),
    ...get(B8.sc), ...get(B8L.i), ...i32(2), ...op.shl, ...op.add, ...f32(-3.4e38), ...f32Store(),
    ...get(B8L.i), ...i32(1), ...op.add, ...set(B8L.i),
    ...br(0), ...END, ...END,
    // exp(s − max), and their sum
    ...v.zero(), ...set(B8V.p),
    ...get(B8F.max), ...v.f32splat, ...set(B8V.s),
    ...i32(0), ...set(B8L.i),
    ...BLOCK, ...LOOP,
    ...get(B8L.i), ...get(B8L.t4), ...op.geU, ...brIf(1),
    ...get(B8.sc), ...get(B8L.i), ...i32(2), ...op.shl, ...op.add,
    ...get(B8.sc), ...get(B8L.i), ...i32(2), ...op.shl, ...op.add, ...v.load(), ...get(B8V.s), ...v.fsub,
    ...expOf(B8V.x, B8V.n),
    ...tee(B8V.x), ...v.store(),
    ...get(B8V.p), ...get(B8V.x), ...v.fadd, ...set(B8V.p),
    ...get(B8L.i), ...i32(4), ...op.add, ...set(B8L.i),
    ...br(0), ...END, ...END,
    ...f32(1), ...hsumF(B8V.p), ...op.fdiv, ...set(B8F.sum),
    // weighted sum of the values: p_i · scale_i · row_i
    ...B8V.acc.flatMap((r) => [...v.zero(), ...set(r)]),
    ...get(B8.v), ...get(B8L.h), ...get(B8.stride), ...op.mul, ...op.add, ...set(B8L.vp),
    ...get(B8.vs), ...get(B8L.h), ...get(B8.sstride), ...op.mul, ...op.add, ...set(B8L.vsp),
    ...i32(0), ...set(B8L.i),
    ...BLOCK, ...LOOP,
    ...get(B8L.i), ...get(B8.t), ...op.geU, ...brIf(1),
    ...get(B8.sc), ...get(B8L.i), ...i32(2), ...op.shl, ...op.add, ...f32Load(), ...get(B8L.vsp), ...f32Load(), ...op.fmul, ...v.f32splat, ...set(B8V.p),
    ...Array.from({ length: 4 }, (_, c) => [
      ...get(B8L.vp), ...v.load(16 * c), ...set(B8V.kv),
      ...get(B8V.kv), ...v.extLow, ...set(B8V.m),
      ...get(B8V.acc[4 * c]), ...get(B8V.p), ...get(B8V.m), ...v.ext32Low, ...v.convert, ...v.fmul, ...v.fadd, ...set(B8V.acc[4 * c]),
      ...get(B8V.acc[4 * c + 1]), ...get(B8V.p), ...get(B8V.m), ...v.ext32High, ...v.convert, ...v.fmul, ...v.fadd, ...set(B8V.acc[4 * c + 1]),
      ...get(B8V.kv), ...v.extHigh, ...set(B8V.m),
      ...get(B8V.acc[4 * c + 2]), ...get(B8V.p), ...get(B8V.m), ...v.ext32Low, ...v.convert, ...v.fmul, ...v.fadd, ...set(B8V.acc[4 * c + 2]),
      ...get(B8V.acc[4 * c + 3]), ...get(B8V.p), ...get(B8V.m), ...v.ext32High, ...v.convert, ...v.fmul, ...v.fadd, ...set(B8V.acc[4 * c + 3]),
    ]).flat(),
    ...get(B8L.vp), ...i32(64), ...op.add, ...set(B8L.vp),
    ...get(B8L.vsp), ...i32(4), ...op.add, ...set(B8L.vsp),
    ...get(B8L.i), ...i32(1), ...op.add, ...set(B8L.i),
    ...br(0), ...END, ...END,
    ...get(B8F.sum), ...v.f32splat, ...set(B8V.p),
    ...B8V.acc.flatMap((r, d) => [...get(B8.out), ...get(B8L.h), ...i32(8), ...op.shl, ...op.add, ...get(r), ...get(B8V.p), ...v.fmul, ...v.store(16 * d)]),
    ...get(B8L.h), ...i32(1), ...op.add, ...set(B8L.h),
    ...br(0), ...END, ...END,
  ],
);

// ── The module ────────────────────────────────────────────────────────────────────────

const fn = (params: number[]) => [0x60, ...vec(params.map((t) => [t])), 0];
const FUNCTIONS = [
  { name: 'qmm', type: fn([I32, I32, I32, I32, I32, F32, I32, I32, I32, I32, I32]), code: qmmCode },
  { name: 'attend', type: fn(new Array(8).fill(I32)), code: attendCode },
  { name: 'minmax', type: fn([I32, I32, I32]), code: minmaxCode },
  { name: 'quant', type: fn([I32, I32, F32, I32, I32]), code: quantCode },
  { name: 'layernorm', type: fn([I32, I32, I32, I32, I32, F32, I32]), code: layernormCode },
  { name: 'gelu', type: fn([I32, I32]), code: geluCode },
  { name: 'add', type: fn([I32, I32, I32]), code: addCode },
  { name: 'rowquant', type: fn([I32, I32, I32, I32]), code: rowquantCode },
  { name: 'attend8', type: fn(new Array(11).fill(I32)), code: attend8Code },
];

const RELAXED_FUNCTIONS = [
  { name: 'qmmr', type: fn([I32, I32, I32, I32, I32, I32, F32, I32, I32, I32, I32, I32, I32, I32, I32]), code: qmmrCode },
  { name: 'quantsplit', type: fn([I32, I32, F32, I32, I32, I32]), code: quantsplitCode },
];

function moduleBytes(shared: boolean, relaxed: boolean): Uint8Array {
  const fns = relaxed ? [...FUNCTIONS, ...RELAXED_FUNCTIONS] : FUNCTIONS;
  return Uint8Array.from([
    0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
    ...section(1, vec(fns.map((f) => f.type))),
    // memory import: min 1 page; a shared memory needs a maximum (65536 pages, 4 GB)
    ...section(2, vec([[...str('env'), ...str('memory'), 0x02, ...(shared ? [0x03, 0x01, ...uleb(65536)] : [0x00, 0x01])]])),
    ...section(3, vec(fns.map((_, i) => [i]))),
    ...section(7, vec(fns.map((f, i) => [...str(f.name), 0x00, i]))),
    ...section(10, vec(fns.map((f) => f.code))),
  ]);
}

export interface Kernels {
  qmm(x: number, m: number, w: number, n: number, k: number, scale: number, bias: number, dst: number, dstRow: number, dstHead: number, wzp: number): void;
  attend(q: number, keys: number, values: number, t: number, heads: number, headStride: number, out: number, sc: number): void;
  minmax(x: number, n: number, out: number): void;
  quant(x: number, n: number, scale: number, zp: number, out: number): void;
  layernorm(x: number, rows: number, d: number, gamma: number, beta: number, eps: number, out: number): void;
  gelu(x: number, n: number): void;
  add(dst: number, src: number, n: number): void;
  rowquant(src: number, rows: number, dst: number, scales: number): void;
  attend8(q: number, keys: number, kscales: number, values: number, vscales: number, t: number, heads: number, stride: number, sstride: number, out: number, sc: number): void;
  /** With relaxed SIMD only. */
  qmmr?(xhi: number, xlo: number, m: number, w: number, n: number, k: number, scale: number, bias: number, dst: number, dstRow: number, dstHead: number, wzp: number, zx: number, wsum: number, shift: number): void;
  quantsplit?(x: number, n: number, scale: number, zp: number, hi: number, lo: number): void;
}

const compiled = new Map<string, WebAssembly.Module>();

/** The kernels, working in `memory` (which may be shared, for workers); qmmr and quantsplit where relaxed SIMD is. */
export function kernels(memory: WebAssembly.Memory, relaxed = RELAXED_SIMD): Kernels {
  const shared = typeof SharedArrayBuffer !== 'undefined' && memory.buffer instanceof SharedArrayBuffer;
  const key = `${shared}-${relaxed}`;
  let m = compiled.get(key);
  if (!m) compiled.set(key, (m = new WebAssembly.Module(moduleBytes(shared, relaxed) as Uint8Array<ArrayBuffer>)));
  return new WebAssembly.Instance(m, { env: { memory } }).exports as unknown as Kernels;
}

// ── DynamicQuantizeLinear's scale and zero point ──────────────────────────────────────

const fround = Math.fround;

/** Round half to even (std::nearbyint). */
export function roundEven(x: number): number {
  const f = Math.floor(x);
  const d = x - f;
  return d > 0.5 ? f + 1 : d < 0.5 ? f : f % 2 === 0 ? f : f + 1;
}

/** DynamicQuantizeLinear's uint8 scale and zero point for a range [lo, hi] that holds 0. */
export function quantParams(lo: number, hi: number): { scale: number; zp: number } {
  const scale = fround(fround(hi - lo) / 255);
  if (scale === 0) return { scale: 0, zp: 0 };
  return { scale, zp: Math.min(255, Math.max(0, roundEven(fround(0 - fround(lo / scale))))) };
}
