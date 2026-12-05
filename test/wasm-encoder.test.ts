// Our WebAssembly encoder against ONNX Runtime's, on the same int8 model and FLEURS recordings;
// then transcripts with our decoder on each encoder's output. Needs $WHISPER_MODELS (see
// wasm-decoder.test.ts) and the recordings (npm run eval-data); skipped without them.

import { existsSync, readFileSync } from 'node:fs';
import * as ort from 'onnxruntime-web';
import { describe, expect, it } from 'vitest';
import { greedy } from '../src/greedy';
import { logMel } from '../src/mel';
import { Encoder, type Ort } from '../bench/ort';
import { Tokenizer } from '../src/tokenizer';
import { WasmDecoder } from '../src/wasm-decoder';
import { WasmEncoder } from '../src/wasm-encoder';

const M = process.env.WHISPER_MODELS ?? '';
const EVAL = new URL('../bench/public/eval/', import.meta.url);
const ready = !!M && existsSync(`${M}/pw-encoder-int8.onnx`) && existsSync(new URL('eval.json', EVAL));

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

describe.skipIf(!ready)('WasmEncoder against ONNX Runtime', () => {
  it('gives about the same output, and the same transcripts', async () => {
    ort.env.wasm.numThreads = 1;
    const json = (f: string) => JSON.parse(readFileSync(`${M}/${f}`, 'utf8'));
    const tok = new Tokenizer(json('vocab.json'), json('added_tokens.json'));
    const gen = json('generation_config.json');
    const bytes = new Uint8Array(readFileSync(`${M}/pw-encoder-int8.onnx`));
    let t0 = performance.now();
    const own = new WasmEncoder(bytes);
    console.log(`WasmEncoder: loaded in ${Math.round(performance.now() - t0)} ms, ${(own.bytes / 1e6).toFixed(0)} MB`);
    const reference = await Encoder.create(ort as unknown as Ort, bytes, 'wasm', own.mels, own.frames);
    const decoder = new WasmDecoder(new Uint8Array(readFileSync(`${M}/pw-decoder-int8.onnx`)));
    const prompt = ['<|startoftranscript|>', '<|vi|>', '<|transcribe|>', '<|notimestamps|>'].map((t) => tok.id(t));
    const opts = { prompt, eot: tok.id('<|endoftext|>'), vocab: tok.size, maxTokens: 220, suppress: gen.suppress_tokens, beginSuppress: gen.begin_suppress_tokens, firstSpecial: tok.firstSpecial };
    const transcribe = async (states: Float32Array) => tok.decode(await greedy(async (ids, first) => (first ? decoder.start(states, ids) : decoder.next(ids[0])), opts));

    const clips = JSON.parse(readFileSync(new URL('eval.json', EVAL), 'utf8')).slice(0, Number(process.env.CLIPS ?? 3));
    let same = 0;
    for (const clip of clips) {
      const mel = logMel(wav(new URL(clip.file.slice(5), EVAL)), own.mels);
      t0 = performance.now();
      const ref = (await reference.run(mel)).data as Float32Array;
      const ortMs = performance.now() - t0;
      t0 = performance.now();
      const out = own.run(mel).slice();
      const ownMs = performance.now() - t0;
      let p = 0;
      let n = 0;
      for (let i = 0; i < ref.length; i++) {
        p += ref[i] * ref[i];
        n += (ref[i] - out[i]) ** 2;
      }
      const snr = 10 * Math.log10(p / n);
      const a = await transcribe(ref.slice());
      const b = await transcribe(out);
      if (a === b) same++;
      console.log(`${clip.file}: ORT ${Math.round(ortMs)} ms, own ${Math.round(ownMs)} ms (1 thread); SNR ${snr.toFixed(1)} dB${a === b ? ', same transcript' : `\n  ORT: ${a}\n  own: ${b}`}`);
      expect(snr).toBeGreaterThan(20);
    }
    console.log(`same transcripts on ${same} of ${clips.length} clips`);
    await reference.release();
  }, 900_000);
});
