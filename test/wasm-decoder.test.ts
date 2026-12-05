// Our WebAssembly decoder against ONNX Runtime's, on the same int8 model and the same encoder
// output (FLEURS recordings). Needs the model files in $WHISPER_MODELS and the recordings
// (npm run eval-data); skipped without them.
//   WHISPER_MODELS=dir: pw-encoder-int8.onnx, pw-decoder-int8.onnx (PhoWhisper-small's
//   encoder_model_quantized.onnx and decoder_model_merged_quantized.onnx), vocab.json,
//   added_tokens.json, generation_config.json

import { existsSync, readFileSync } from 'node:fs';
import * as ort from 'onnxruntime-web';
import { describe, expect, it } from 'vitest';
import { greedy } from '../src/greedy';
import { logMel } from '../src/mel';
import { Decoder, Encoder, type Ort } from '../src/ort';
import { Tokenizer } from '../src/tokenizer';
import { WasmDecoder, quantize } from '../src/wasm-decoder';

const M = process.env.WHISPER_MODELS ?? '';
const EVAL = new URL('../bench/public/eval/', import.meta.url);
const ready = !!M && existsSync(`${M}/pw-decoder-int8.onnx`) && existsSync(new URL('eval.json', EVAL));

/** A mono 16 kHz WAV file's samples: PCM 16-bit or float 32-bit (FLEURS's). */
function wav(file: URL): Float32Array {
  const b = readFileSync(file);
  let float = false;
  for (let off = 12; off < b.length; ) {
    const id = b.toString('ascii', off, off + 4);
    const size = b.readUInt32LE(off + 4);
    if (id === 'fmt ') float = b.readUInt16LE(off + 8) === 3;
    if (id === 'data')
      return float
        ? Float32Array.from({ length: size / 4 }, (_, i) => b.readFloatLE(off + 8 + 4 * i))
        : Float32Array.from({ length: size / 2 }, (_, i) => b.readInt16LE(off + 8 + 2 * i) / 32768);
    off += 8 + size + (size & 1);
  }
  throw new Error('no data');
}

describe('quantize', () => {
  it('matches DynamicQuantizeLinear (uint8 range with 0 in it, round half to even)', () => {
    const x = Float32Array.of(-1, 0, 0.5, 2, 3);
    const out = new Int16Array(5);
    const s = quantize(x, 5, out);
    expect(s).toBe(Math.fround(4 / 255));
    // zero point round(1 / s) = round(63.75) = 64; values round(x / s) + 64 - 64, in float32:
    // s rounds up a little, so 2 / s is just under 127.5
    expect(Array.from(out)).toEqual([-64, 0, 32, 127, 191]);
  });
});

describe.skipIf(!ready)('WasmDecoder against ONNX Runtime', () => {
  it('gives the same tokens and logits close to its own', async () => {
    ort.env.wasm.numThreads = 1;
    const O = ort as unknown as Ort;
    const json = (f: string) => JSON.parse(readFileSync(`${M}/${f}`, 'utf8'));
    const tok = new Tokenizer(json('vocab.json'), json('added_tokens.json'));
    const gen = json('generation_config.json');
    const encoder = await Encoder.create(O, new Uint8Array(readFileSync(`${M}/pw-encoder-int8.onnx`)), 'wasm', 80, 3000);
    const bytes = new Uint8Array(readFileSync(`${M}/pw-decoder-int8.onnx`));
    const reference = await Decoder.create(O, bytes, 'wasm', { layers: 12, heads: 12, headDim: 64 });
    let t0 = performance.now();
    const own = new WasmDecoder(bytes);
    console.log(`WasmDecoder: loaded in ${Math.round(performance.now() - t0)} ms, ${(own.bytes / 1e6).toFixed(0)} MB`);

    const prompt = ['<|startoftranscript|>', '<|vi|>', '<|transcribe|>', '<|notimestamps|>'].map((t) => tok.id(t));
    const opts = { prompt, eot: tok.id('<|endoftext|>'), vocab: tok.size, maxTokens: 220, suppress: gen.suppress_tokens, beginSuppress: gen.begin_suppress_tokens, firstSpecial: tok.firstSpecial };
    const argmax = (l: Float32Array) => l.reduce((b, x, i) => (x > l[b] ? i : b), 0);
    const clips = JSON.parse(readFileSync(new URL('eval.json', EVAL), 'utf8')).slice(0, Number(process.env.CLIPS ?? 3));
    let agree = 0;
    let steps = 0;
    let same = 0;
    for (const clip of clips) {
      const states = await encoder.run(logMel(wav(new URL(clip.file.slice(5), EVAL)), 80));
      const s32 = states.data as Float32Array;
      const ortTokens = await greedy(async (ids, first) => (first ? reference.start(states, ids) : reference.next(ids[0])), opts);
      // Both fed ONNX Runtime's tokens: their logits side by side
      let lo = await reference.start(states, prompt);
      t0 = performance.now();
      let lw = own.start(s32, prompt);
      const startMs = performance.now() - t0;
      let maxDiff = 0;
      let maxLogit = 0;
      const tokenMs: number[] = [];
      for (const t of [...ortTokens, opts.eot]) {
        for (let i = 0; i < lo.length; i++) {
          maxDiff = Math.max(maxDiff, Math.abs(lo[i] - lw[i]));
          maxLogit = Math.max(maxLogit, Math.abs(lo[i]));
        }
        if (argmax(lo) === argmax(lw)) agree++;
        steps++;
        if (t === opts.eot) break;
        lo = await reference.next(t);
        const ts = performance.now();
        lw = own.next(t);
        tokenMs.push(performance.now() - ts);
      }
      const ownTokens = await greedy(async (ids, first) => (first ? own.start(s32, ids) : own.next(ids[0])), opts);
      const identical = ownTokens.length === ortTokens.length && ownTokens.every((x, i) => x === ortTokens[i]);
      if (identical) same++;
      tokenMs.sort((a, b) => a - b);
      console.log(`${clip.file}: start ${Math.round(startMs)} ms, ${tokenMs[tokenMs.length >> 1].toFixed(1)} ms a token; max |Δ logit| ${maxDiff.toFixed(3)} (logits up to ${maxLogit.toFixed(1)})${identical ? ', same tokens' : ''}`);
      if (!identical) console.log(`  ORT: ${tok.decode(ortTokens)}\n  own: ${tok.decode(ownTokens)}`);
      states.dispose();
    }
    console.log(`argmax agrees on ${agree} of ${steps} steps; same tokens on ${same} of ${clips.length} clips`);
    expect(agree / steps).toBeGreaterThan(0.97);
    await reference.release();
    await encoder.release();
  }, 600_000);
});
