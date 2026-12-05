// Finding a quantized model's weights in its ONNX graph, and laying them out for the kernels
// (kernels.ts): each linear layer's weights as rows of int8, one row per output.
//
// Optimum's dynamic quantization writes each MatMul as DynamicQuantizeLinear (the input),
// MatMulInteger (its weights an initializer, int8 or uint8, with a zero point), Cast, a Mul
// by the two scales' product (…_quant_scales_mul), then the bias's Add. Convolutions alike,
// with ConvInteger.

import { floats, int8s, scalar, uint8s, DataType, type OnnxGraph, type OnnxNode, type OnnxTensor } from './onnx';

export class GraphWeights {
  readonly graph: OnnxGraph;
  private readonly nodes: OnnxNode[] = [];
  private readonly byOutput = new Map<string, OnnxNode>();

  constructor(graph: OnnxGraph) {
    this.graph = graph;
    const visit = (g: OnnxGraph) => {
      for (const n of g.nodes) {
        this.nodes.push(n);
        for (const o of n.outputs) this.byOutput.set(o, n);
        for (const a of Object.values(n.attributes)) if (a && typeof a === 'object' && 'nodes' in a) visit(a as OnnxGraph);
      }
    };
    visit(graph);
  }

  /** An initializer's possible names: merged models add "_merged_0" (before "_quantized", "_scale"…). */
  private names(name: string): string[] {
    const out = [name, `${name}_merged_0`];
    for (const suffix of ['_quantized', '_scale', '_zero_point'])
      if (name.endsWith(suffix)) out.push(`${name.slice(0, -suffix.length)}_merged_0${suffix}`);
    return out;
  }

  /** An initializer by name. */
  tensor(name: string): OnnxTensor {
    for (const n of this.names(name)) {
      const t = this.graph.initializers.get(n);
      if (t) return t;
    }
    throw new Error(`weights: no initializer ${name}`);
  }

  has(name: string): boolean {
    return this.names(name).some((n) => this.graph.initializers.has(n));
  }

  floats(name: string): Float32Array {
    return floats(this.tensor(name)).slice();
  }

  /** The value of a node's constant input (a Constant node or an initializer), by the node's name. */
  constantInput(nodeName: string): number {
    const n = this.nodes.find((x) => x.name === nodeName);
    if (!n) throw new Error(`weights: no node ${nodeName}`);
    for (const i of n.inputs) {
      const init = this.graph.initializers.get(i);
      if (init && init.raw.length <= 8) return scalar(init);
      const c = this.byOutput.get(i);
      if (c?.opType === 'Constant') return scalar(c.attributes.value as OnnxTensor);
    }
    throw new Error(`weights: ${nodeName} has no constant input`);
  }

  /**
   * The quantized layer whose MatMulInteger (or ConvInteger) node's name starts with `prefix`:
   * its weights, their zero point and scale.
   */
  quantized(prefix: string): { weights: OnnxTensor; zeroPoint: number; scale: number } {
    const node = this.nodes.find((n) => (n.opType === 'MatMulInteger' || n.opType === 'ConvInteger') && (n.name.startsWith(prefix) || n.outputs[0].startsWith(prefix)));
    if (!node) throw new Error(`weights: no MatMulInteger or ConvInteger for ${prefix}`);
    const weights = this.graph.initializers.get(node.inputs[1]);
    if (!weights) throw new Error(`weights: ${prefix}: weights are not an initializer`);
    const zp = this.graph.initializers.get(node.inputs[3]);
    // The scales' product: a Mul with the input's scale and the weights' (an initializer)
    const base = node.outputs[0].replace(/_output_0.*$|_quant.*$/, '');
    const mul = this.nodes.find((n) => n.opType === 'Mul' && n.outputs[0].startsWith(base) && n.outputs[0].includes('quant_scales_mul') && n.inputs.some((i) => this.graph.initializers.has(i)));
    const scaleName = mul?.inputs.find((i) => this.graph.initializers.has(i));
    if (!scaleName) throw new Error(`weights: ${prefix}: no weight scale`);
    return { weights, zeroPoint: zp ? scalar(zp) : 0, scale: scalar(this.graph.initializers.get(scaleName)!) };
  }
}

/** A linear layer laid out in the kernels' memory: n rows of k int8 weights. */
export interface Linear {
  w: number;
  n: number;
  k: number;
  /** The weights' scale. */
  scale: number;
  /** Their zero point, as int8 (qmm's wzp). */
  zeroPoint: number;
  /** The bias's address, or 0. */
  bias: number;
  /** Each row's sum (int32, n of them), for qmmr. */
  wsum: number;
}

/** Writes the sums of n rows of k int8 (at `w`) as int32 at `at`. */
export function writeRowSums(heap: ArrayBuffer, w: number, n: number, k: number, at: number): number {
  const src = new Int8Array(heap, w, n * k);
  const dst = new Int32Array(heap, at, n);
  for (let j = 0; j < n; j++) {
    let s = 0;
    for (let i = j * k, end = i + k; i < end; i++) s += src[i];
    dst[j] = s;
  }
  return at;
}

/**
 * Writes weights into `heap` at `at` as n rows of `kPadded` int8 (rows beyond k zero):
 * `rows(j, i)` gives the source index of output j's input i. uint8 weights become int8 by
 * taking 128 away, and their zero point with them.
 */
export function placeWeights(heap: ArrayBuffer, at: number, t: OnnxTensor, zeroPoint: number, n: number, k: number, kPadded: number, index: (j: number, i: number) => number): { zeroPoint: number } {
  const dst = new Int8Array(heap, at, n * kPadded);
  if (t.dataType === DataType.UINT8) {
    const src = uint8s(t);
    for (let j = 0; j < n; j++) for (let i = 0; i < k; i++) dst[j * kPadded + i] = (src[index(j, i)] - 128) | 0;
    return { zeroPoint: zeroPoint - 128 };
  }
  const src = int8s(t);
  for (let j = 0; j < n; j++) for (let i = 0; i < k; i++) dst[j * kPadded + i] = src[index(j, i)];
  return { zeroPoint };
}
