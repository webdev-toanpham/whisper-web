// Reading ONNX models without ONNX Runtime: their tensors (initializers, Constant nodes) and
// nodes, subgraphs included (the merged decoder's If). The decoder that runs on our own
// kernels (decoder.ts) takes its weights from the Hugging Face files this way.
//
// A minimal protocol-buffer reader, for the few fields of onnx.proto it needs. Tensors' data
// are views into the file's bytes, not copies.

// ── Protocol buffers ──────────────────────────────────────────────────────────────────

interface Field {
  no: number;
  wire: number;
  /** Length-delimited fields: the payload. */
  bytes: Uint8Array;
  /** Varint and fixed fields: the value (int64 as a number, negative ones included). */
  value: number;
}

function readVarint(buf: Uint8Array, at: number): [number, number] {
  let value = 0;
  let scale = 1;
  let i = at;
  for (; i < at + 7; i++, scale *= 128) {
    if (i >= buf.length) throw new Error('onnx: truncated varint');
    value += (buf[i] & 0x7f) * scale;
    if (buf[i] < 0x80) return [value, i + 1];
  }
  // Longer: an int64 beyond 2^49, or negative. Exactly, then as a number.
  let big = BigInt(value);
  let shift = 49n;
  for (; ; i++, shift += 7n) {
    if (i >= buf.length) throw new Error('onnx: truncated varint');
    big |= BigInt(buf[i] & 0x7f) << shift;
    if (buf[i] < 0x80) return [Number(BigInt.asIntN(64, big)), i + 1];
  }
}

const view = (b: Uint8Array) => new DataView(b.buffer, b.byteOffset, b.byteLength);

function fields(buf: Uint8Array): Field[] {
  const out: Field[] = [];
  for (let at = 0; at < buf.length; ) {
    const [key, next] = readVarint(buf, at);
    at = next;
    const no = Math.floor(key / 8);
    const wire = key % 8;
    let bytes = buf.subarray(0, 0);
    let value = 0;
    if (wire === 0) [value, at] = readVarint(buf, at);
    else if (wire === 1) {
      value = Number(view(buf).getBigInt64(at, true));
      at += 8;
    } else if (wire === 5) {
      value = view(buf).getFloat32(at, true);
      at += 4;
    } else if (wire === 2) {
      const [len, from] = readVarint(buf, at);
      bytes = buf.subarray(from, from + len);
      at = from + len;
    } else throw new Error(`onnx: unsupported wire type ${wire}`);
    if (at > buf.length) throw new Error('onnx: truncated field');
    out.push({ no, wire, bytes, value });
  }
  return out;
}

/** A repeated varint field's values, packed or not. */
function varints(fs: Field[], no: number): number[] {
  const out: number[] = [];
  for (const f of fs) {
    if (f.no !== no) continue;
    if (f.wire === 0) out.push(f.value);
    else if (f.wire === 2) for (let at = 0; at < f.bytes.length; ) {
      const [v, next] = readVarint(f.bytes, at);
      out.push(v);
      at = next;
    }
  }
  return out;
}

const utf8 = new TextDecoder();
const text = (f: Field | undefined) => (f ? utf8.decode(f.bytes) : '');
const first = (fs: Field[], no: number) => fs.find((f) => f.no === no);
const all = (fs: Field[], no: number) => fs.filter((f) => f.no === no);

// ── ONNX messages (onnx.proto's field numbers) ───────────────────────────────────────

const MODEL = { graph: 7 };
const GRAPH = { node: 1, name: 2, initializer: 5, input: 11, output: 12 };
const NODE = { input: 1, output: 2, name: 3, opType: 4, attribute: 5, domain: 7 };
const ATTR = { name: 1, f: 2, i: 3, s: 4, t: 5, g: 6, floats: 7, ints: 8 };
const TENSOR = { dims: 1, dataType: 2, floatData: 4, int32Data: 5, int64Data: 7, name: 8, rawData: 9, dataLocation: 14 };
const VALUE_INFO = { name: 1 };

/** onnx.proto's TensorProto.DataType values. */
export const DataType = { FLOAT: 1, UINT8: 2, INT8: 3, INT32: 6, INT64: 7, BOOL: 9, FLOAT16: 10 } as const;

export interface OnnxTensor {
  name: string;
  dataType: number;
  dims: number[];
  /** The data's bytes, little-endian (a view into the file). */
  raw: Uint8Array;
}

export interface OnnxNode {
  name: string;
  opType: string;
  domain: string;
  inputs: string[];
  outputs: string[];
  attributes: Record<string, OnnxAttribute>;
}

export type OnnxAttribute = number | number[] | string | OnnxTensor | OnnxGraph;

export interface OnnxGraph {
  name: string;
  nodes: OnnxNode[];
  /** Initializers, by name. */
  initializers: Map<string, OnnxTensor>;
  inputs: string[];
  outputs: string[];
}

function tensor(fs: Field[]): OnnxTensor {
  const dataType = first(fs, TENSOR.dataType)?.value ?? 0;
  const dims = varints(fs, TENSOR.dims);
  if (first(fs, TENSOR.dataLocation)?.value === 1) throw new Error('onnx: external data is not read');
  let raw = first(fs, TENSOR.rawData)?.bytes;
  if (!raw) {
    // Small tensors may be written as typed fields instead of raw bytes.
    if (dataType === DataType.FLOAT) {
      const packed = all(fs, TENSOR.floatData).find((f) => f.wire === 2);
      raw = packed ? packed.bytes : new Uint8Array(Float32Array.from(all(fs, TENSOR.floatData), (x) => x.value).buffer);
    } else if (dataType === DataType.INT64) {
      raw = new Uint8Array(BigInt64Array.from(varints(fs, TENSOR.int64Data), BigInt).buffer);
    } else if (dataType === DataType.INT32) {
      raw = new Uint8Array(Int32Array.from(varints(fs, TENSOR.int32Data)).buffer);
    } else if (dataType === DataType.FLOAT16) {
      raw = new Uint8Array(Uint16Array.from(varints(fs, TENSOR.int32Data)).buffer);
    } else {
      raw = Uint8Array.from(varints(fs, TENSOR.int32Data), (x) => x & 0xff);
    }
  }
  return { name: text(first(fs, TENSOR.name)), dataType, dims, raw };
}

function attribute(fs: Field[]): OnnxAttribute {
  const t = first(fs, ATTR.t);
  if (t) return tensor(fields(t.bytes));
  const g = first(fs, ATTR.g);
  if (g) return graph(fields(g.bytes));
  const s = first(fs, ATTR.s);
  if (s) return text(s);
  const ints = varints(fs, ATTR.ints);
  if (ints.length) return ints;
  const floats = all(fs, ATTR.floats);
  if (floats.length) return floats.flatMap((f) => (f.wire === 2 ? Array.from(new Float32Array(f.bytes.slice().buffer)) : [f.value]));
  return first(fs, ATTR.f)?.value ?? first(fs, ATTR.i)?.value ?? 0;
}

function node(fs: Field[]): OnnxNode {
  const attributes: Record<string, OnnxAttribute> = {};
  for (const a of all(fs, NODE.attribute)) {
    const af = fields(a.bytes);
    attributes[text(first(af, ATTR.name))] = attribute(af);
  }
  return {
    name: text(first(fs, NODE.name)),
    opType: text(first(fs, NODE.opType)),
    domain: text(first(fs, NODE.domain)),
    inputs: all(fs, NODE.input).map(text),
    outputs: all(fs, NODE.output).map(text),
    attributes,
  };
}

function graph(fs: Field[]): OnnxGraph {
  const initializers = new Map<string, OnnxTensor>();
  for (const f of all(fs, GRAPH.initializer)) {
    const t = tensor(fields(f.bytes));
    initializers.set(t.name, t);
  }
  const names = (no: number) => all(fs, no).map((f) => text(first(fields(f.bytes), VALUE_INFO.name)));
  return { name: text(first(fs, GRAPH.name)), nodes: all(fs, GRAPH.node).map((f) => node(fields(f.bytes))), initializers, inputs: names(GRAPH.input), outputs: names(GRAPH.output) };
}

/** The main graph of an ONNX model file. */
export function readModel(bytes: Uint8Array): OnnxGraph {
  const g = first(fields(bytes), MODEL.graph);
  if (!g) throw new Error('onnx: no graph');
  return graph(fields(g.bytes));
}

// ── Tensors' values ───────────────────────────────────────────────────────────────────

const aligned = (raw: Uint8Array, size: number) => (raw.byteOffset % size === 0 ? raw : raw.slice());

export function floats(t: OnnxTensor): Float32Array {
  if (t.dataType !== DataType.FLOAT) throw new Error(`onnx: ${t.name} is not float32 (${t.dataType})`);
  const r = aligned(t.raw, 4);
  return new Float32Array(r.buffer, r.byteOffset, r.byteLength / 4);
}

export function int8s(t: OnnxTensor): Int8Array {
  if (t.dataType !== DataType.INT8) throw new Error(`onnx: ${t.name} is not int8 (${t.dataType})`);
  return new Int8Array(t.raw.buffer, t.raw.byteOffset, t.raw.byteLength);
}

export function uint8s(t: OnnxTensor): Uint8Array {
  if (t.dataType !== DataType.UINT8) throw new Error(`onnx: ${t.name} is not uint8 (${t.dataType})`);
  return t.raw;
}

export function int64s(t: OnnxTensor): number[] {
  const r = aligned(t.raw, 8);
  return Array.from(new BigInt64Array(r.buffer, r.byteOffset, r.byteLength / 8), Number);
}

/** A scalar tensor's value, whatever its type. */
export function scalar(t: OnnxTensor): number {
  switch (t.dataType) {
    case DataType.FLOAT:
      return floats(t)[0];
    case DataType.UINT8:
      return t.raw[0];
    case DataType.INT8:
      return int8s(t)[0];
    case DataType.INT64:
      return int64s(t)[0];
    default:
      throw new Error(`onnx: ${t.name}: no scalar of type ${t.dataType}`);
  }
}
