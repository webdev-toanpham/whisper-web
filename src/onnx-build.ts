// Writing small ONNX models in memory, and the one this library needs: the decoder's
// cross-attention keys and values, computed from the encoder's output on the GPU (where that
// output already is) rather than on the CPU. Its weights are the int8 decoder's, dequantized.

import { DataType } from './onnx';

// ── Writing protocol buffers ──────────────────────────────────────────────────────────

const varint = (n: number): number[] => {
  const out: number[] = [];
  let v = BigInt.asUintN(64, BigInt(n));
  do {
    let b = Number(v & 0x7fn);
    v >>= 7n;
    if (v) b |= 0x80;
    out.push(b);
  } while (v);
  return out;
};
const utf8 = new TextEncoder();

/** A field's bytes: its key, then the value (varint, or length-delimited). */
function field(no: number, value: number | string | Uint8Array): Uint8Array {
  if (typeof value === 'number') return Uint8Array.from([...varint(no * 8), ...varint(value)]);
  const bytes = typeof value === 'string' ? utf8.encode(value) : value;
  const head = varint(no * 8 + 2).concat(varint(bytes.length));
  const out = new Uint8Array(head.length + bytes.length);
  out.set(head);
  out.set(bytes, head.length);
  return out;
}

function concat(parts: Uint8Array[]): Uint8Array {
  const out = new Uint8Array(parts.reduce((n, p) => n + p.length, 0));
  let at = 0;
  for (const p of parts) {
    out.set(p, at);
    at += p.length;
  }
  return out;
}

// ── ONNX messages ─────────────────────────────────────────────────────────────────────

export interface NewTensor {
  name: string;
  dataType: number;
  dims: number[];
  /** Little-endian bytes. */
  raw: Uint8Array;
}

export interface NewNode {
  opType: string;
  inputs: string[];
  outputs: string[];
  /** Integer and integer-list attributes. */
  attributes?: Record<string, number | number[]>;
}

export interface NewValue {
  name: string;
  dataType: number;
  /** Numbers, or names for free dimensions. */
  dims: (number | string)[];
}

// onnx.proto field numbers: TensorProto, AttributeProto, NodeProto, ValueInfoProto, GraphProto, ModelProto
const tensorBytes = (t: NewTensor) => concat([...t.dims.map((d) => field(1, d)), field(2, t.dataType), field(8, t.name), field(9, t.raw)]);

const attributeBytes = (name: string, value: number | number[]) =>
  typeof value === 'number' ? concat([field(1, name), field(3, value), field(20, 2)]) : concat([field(1, name), ...value.map((v) => field(8, v)), field(20, 7)]);

const nodeBytes = (n: NewNode) =>
  concat([
    ...n.inputs.map((i) => field(1, i)),
    ...n.outputs.map((o) => field(2, o)),
    field(3, n.outputs[0]),
    field(4, n.opType),
    ...Object.entries(n.attributes ?? {}).map(([k, v]) => field(5, attributeBytes(k, v))),
  ]);

function valueBytes(v: NewValue): Uint8Array {
  // ValueInfoProto{name 1, type 2: TypeProto{tensor_type 1: {elem_type 1, shape 2: {dim 1: {dim_value 1 | dim_param 2}}}}}
  const dims = v.dims.map((d) => field(1, typeof d === 'number' ? field(1, d) : field(2, d)));
  return concat([field(1, v.name), field(2, field(1, concat([field(1, v.dataType), field(2, concat(dims))])))]);
}

/** An ONNX model's bytes (IR version 8, opset 17). */
export function buildModel(graph: { name: string; inputs: NewValue[]; outputs: NewValue[]; nodes: NewNode[]; initializers: NewTensor[] }): Uint8Array {
  const g = concat([
    ...graph.nodes.map((n) => field(1, nodeBytes(n))),
    field(2, graph.name),
    ...graph.initializers.map((t) => field(5, tensorBytes(t))),
    ...graph.inputs.map((v) => field(11, valueBytes(v))),
    ...graph.outputs.map((v) => field(12, valueBytes(v))),
  ]);
  return concat([field(1, 8), field(2, 'whisper-web'), field(7, g), field(8, concat([field(1, ''), field(2, 17)]))]);
}

// ── The cross-attention keys and values ───────────────────────────────────────────────

/** One decoder layer's cross-attention projections, float32: input × output weights, and V's bias. */
export interface CrossProjection {
  keys: Float32Array;
  values: Float32Array;
  valueBias: Float32Array;
}

/**
 * A model from the encoder's output (input "states": [1, frames, d], float16 if `half`) to each
 * decoder layer's cross-attention keys and values (outputs cross_k_<l>, cross_v_<l>: float32,
 * [1, heads, frames, 64], the decoder's cache layout).
 */
export function crossModel(layers: CrossProjection[], d: number, half: boolean): Uint8Array {
  const type = half ? DataType.FLOAT16 : DataType.FLOAT;
  const raw = (x: Float32Array) => (half ? new Uint8Array(halfBits(x).buffer) : new Uint8Array(x.slice().buffer));
  const initializers: NewTensor[] = [{ name: 'heads_shape', dataType: DataType.INT64, dims: [4], raw: new Uint8Array(BigInt64Array.of(1n, -1n, BigInt(d / 64), 64n).buffer) }];
  const nodes: NewNode[] = [];
  const outputs: NewValue[] = [];
  layers.forEach((p, l) => {
    initializers.push(
      { name: `wk_${l}`, dataType: type, dims: [d, d], raw: raw(p.keys) },
      { name: `wv_${l}`, dataType: type, dims: [d, d], raw: raw(p.values) },
      { name: `bv_${l}`, dataType: type, dims: [d], raw: raw(p.valueBias) },
    );
    for (const kv of ['k', 'v'] as const) {
      const out = `cross_${kv}_${l}`;
      let x = `${out}_mm`;
      nodes.push({ opType: 'MatMul', inputs: ['states', `w${kv}_${l}`], outputs: [x] });
      if (kv === 'v') {
        nodes.push({ opType: 'Add', inputs: [x, `bv_${l}`], outputs: [`${out}_b`] });
        x = `${out}_b`;
      }
      nodes.push({ opType: 'Reshape', inputs: [x, 'heads_shape'], outputs: [`${out}_r`] });
      nodes.push({ opType: 'Transpose', inputs: [`${out}_r`], outputs: [half ? `${out}_t` : out], attributes: { perm: [0, 2, 1, 3] } });
      if (half) nodes.push({ opType: 'Cast', inputs: [`${out}_t`], outputs: [out], attributes: { to: DataType.FLOAT } });
      outputs.push({ name: out, dataType: DataType.FLOAT, dims: [1, d / 64, 'frames', 64] });
    }
  });
  return buildModel({ name: 'cross_kv', inputs: [{ name: 'states', dataType: type, dims: [1, 'frames', d] }], outputs, nodes, initializers });
}

/** float32 → float16 bits, rounded to nearest. */
function halfBits(x: Float32Array): Uint16Array {
  const f = new Float32Array(1);
  const u = new Uint32Array(f.buffer);
  const h = new Uint16Array(x.length);
  for (let i = 0; i < x.length; i++) {
    f[0] = x[i];
    const b = u[0];
    const sign = (b >>> 16) & 0x8000;
    const e = ((b >>> 23) & 0xff) - 127 + 15;
    const m = b & 0x7fffff;
    if (e >= 31) h[i] = sign | 0x7c00;
    else if (e <= 0) h[i] = e < -10 ? sign : sign | ((((m | 0x800000) >> (1 - e)) + 0x1000) >> 13);
    else h[i] = sign | ((e << 10) + ((m + 0x1000) >> 13));
  }
  return h;
}
