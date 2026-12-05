// float16 ↔ float32, for models whose inputs or outputs are float16 (ONNX Runtime Web
// takes and gives float16 tensors as Uint16Array bits).

const f32 = new Float32Array(1);
const u32 = new Uint32Array(f32.buffer);

/** float32 → float16 bits, rounded to nearest. */
export function toHalf(x: ArrayLike<number>): Uint16Array {
  const h = new Uint16Array(x.length);
  for (let i = 0; i < x.length; i++) {
    f32[0] = x[i];
    const b = u32[0];
    const sign = (b >>> 16) & 0x8000;
    const exp = (b >>> 23) & 0xff;
    const m = b & 0x7fffff;
    const e = exp - 127 + 15;
    if (exp === 0xff) h[i] = sign | 0x7c00 | (m ? 0x200 : 0);
    else if (e >= 31) h[i] = sign | 0x7c00;
    else if (e <= 0) h[i] = e < -10 ? sign : sign | ((((m | 0x800000) >> (1 - e)) + 0x1000) >> 13);
    else h[i] = sign | ((e << 10) + ((m + 0x1000) >> 13));
  }
  return h;
}

/** float16 bits → float32. */
export function fromHalf(h: ArrayLike<number>): Float32Array {
  const x = new Float32Array(h.length);
  for (let i = 0; i < h.length; i++) {
    const s = h[i] & 0x8000 ? -1 : 1;
    const e = (h[i] >> 10) & 0x1f;
    const m = h[i] & 0x3ff;
    x[i] = e === 0 ? s * m * 2 ** -24 : e === 31 ? (m ? NaN : s * Infinity) : s * (1 + m / 1024) * 2 ** (e - 15);
  }
  return x;
}

/** A tensor's data as float32, whether it is float32 or float16 (bits or Float16Array). */
export function asFloat32(type: string, data: unknown): Float32Array {
  if (type !== 'float16') return data as Float32Array;
  return data instanceof Uint16Array ? fromHalf(data) : Float32Array.from(data as ArrayLike<number>);
}
