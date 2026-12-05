// Transcripts of FLEURS's Vietnamese recordings with our engine (one thread), scored: for
// choices that change the numbers (the cross-attention caches' type). Needs $WHISPER_MODELS
// (see wasm-decoder.test.ts) and the recordings; CLIPS (default 20).

import { existsSync, readFileSync } from 'node:fs';
import { describe, it } from 'vitest';
import { greedy } from '../src/greedy';
import { logMel } from '../src/mel';
import { errors, sum } from '../bench/score';
import { Tokenizer } from '../src/tokenizer';
import { WasmDecoder } from '../src/wasm-decoder';
import { WasmEncoder } from '../src/wasm-encoder';

const M = process.env.WHISPER_MODELS ?? '';
const EVAL = new URL('../bench/public/eval/', import.meta.url);
const ready = !!M && existsSync(`${M}/pw-encoder-int8.onnx`) && existsSync(new URL('eval.json', EVAL));

function wav(file: URL): Float32Array {
  const b = readFileSync(file);
  const off = b.indexOf('data');
  return Float32Array.from({ length: b.readUInt32LE(off + 4) / 4 }, (_, i) => b.readFloatLE(off + 8 + 4 * i));
}

describe.skipIf(!ready)('accuracy', () => {
  it('int8 and float32 cross-attention caches', async () => {
    const json = (f: string) => JSON.parse(readFileSync(`${M}/${f}`, 'utf8'));
    const tok = new Tokenizer(json('vocab.json'), json('added_tokens.json'));
    const gen = json('generation_config.json');
    const encoder = new WasmEncoder(new Uint8Array(readFileSync(`${M}/pw-encoder-int8.onnx`)));
    const decBytes = new Uint8Array(readFileSync(`${M}/pw-decoder-int8.onnx`));
    const clips = JSON.parse(readFileSync(new URL('eval.json', EVAL), 'utf8')).slice(0, Number(process.env.CLIPS ?? 20));
    const states = clips.map((c: { file: string }) => {
      const audio = wav(new URL(c.file.slice(5), EVAL));
      return encoder.run(logMel(audio, encoder.mels, 2 * Math.ceil((audio.length + 16000) / 320))).slice();
    });
    const prompt = ['<|startoftranscript|>', '<|vi|>', '<|transcribe|>', '<|notimestamps|>'].map((t) => tok.id(t));
    const opts = { prompt, eot: tok.id('<|endoftext|>'), vocab: tok.size, maxTokens: 220, suppress: gen.suppress_tokens, beginSuppress: gen.begin_suppress_tokens, firstSpecial: tok.firstSpecial };
    const texts: string[][] = [];
    for (const crossInt8 of [false, true]) {
      const decoder = new WasmDecoder(decBytes, { crossInt8 });
      const out: string[] = [];
      const t0 = performance.now();
      let tokens = 0;
      for (const s of states) {
        const ids = await greedy(async (x, first) => (first ? decoder.start(s, x) : decoder.next(x[0])), opts);
        tokens += ids.length;
        out.push(tok.decode(ids).trim());
      }
      const ms = (performance.now() - t0) / tokens;
      const e = sum(clips.map((c: { text: string }, i: number) => errors(c.text, out[i])));
      console.log(`cross ${crossInt8 ? 'int8' : 'float32'}: ${Math.round(decoder.bytes / 1e6)} MB, ${ms.toFixed(1)} ms a token (start included), CER ${((100 * e.charErrors) / e.chars).toFixed(1)}%, WER ${((100 * e.wordErrors) / e.words).toFixed(1)}%`);
      texts.push(out);
    }
    console.log(`same transcripts on ${texts[0].filter((t, i) => t === texts[1][i]).length} of ${clips.length}`);
  }, 1_800_000);
});
