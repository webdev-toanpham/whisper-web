// Relaxed SIMD's kernels (qmmr, quantsplit) give exactly the same encoder output and logits as
// the plain ones. Needs $WHISPER_MODELS (see wasm-decoder.test.ts) and the recordings.

import { existsSync, readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import { RELAXED_SIMD } from '../src/kernels';
import { logMel } from '../src/mel';
import { WasmDecoder } from '../src/wasm-decoder';
import { WasmEncoder } from '../src/wasm-encoder';
import { SerialPool } from '../src/pool';

const M = process.env.WHISPER_MODELS ?? '';
const EVAL = new URL('../bench/public/eval/', import.meta.url);
const ready = RELAXED_SIMD && !!M && existsSync(`${M}/pw-encoder-int8.onnx`) && existsSync(new URL('eval.json', EVAL));

function wav(file: URL): Float32Array {
  const b = readFileSync(file);
  const off = b.indexOf('data');
  return Float32Array.from({ length: b.readUInt32LE(off + 4) / 4 }, (_, i) => b.readFloatLE(off + 8 + 4 * i));
}

describe.skipIf(!ready)('relaxed SIMD in the engine', () => {
  it('changes nothing in the results', () => {
    const clip = JSON.parse(readFileSync(new URL('eval.json', EVAL), 'utf8'))[0];
    const audio = wav(new URL(clip.file.slice(5), EVAL));
    const encBytes = new Uint8Array(readFileSync(`${M}/pw-encoder-int8.onnx`));
    const decBytes = new Uint8Array(readFileSync(`${M}/pw-decoder-int8.onnx`));
    const outputs = [false, true].map((relaxed) => {
      const encoder = new WasmEncoder(encBytes, { relaxed });
      const decoder = new WasmDecoder(decBytes, { relaxed });
      const frames = 2 * Math.ceil((audio.length + 16000) / 320);
      let t = performance.now();
      const states = encoder.run(logMel(audio, encoder.mels, frames)).slice();
      const encMs = performance.now() - t;
      t = performance.now();
      const logits = [decoder.start(states, [50258, 50278, 50359, 50363])];
      const startMs = performance.now() - t;
      t = performance.now();
      for (const token of [1000, 2000, 3000, 4000, 5000]) logits.push(decoder.next(token));
      const tokenMs = (performance.now() - t) / 5;
      console.log(`relaxed ${relaxed}: encoder ${Math.round(encMs)} ms, decoder start ${Math.round(startMs)} ms, ${tokenMs.toFixed(1)} ms a token (1 thread)`);
      return { states, logits };
    });
    expect(Array.from(outputs[1].states)).toEqual(Array.from(outputs[0].states));
    for (let i = 0; i < outputs[0].logits.length; i++) expect(Array.from(outputs[1].logits[i])).toEqual(Array.from(outputs[0].logits[i]));
  }, 300_000);
});

describe.skipIf(!ready)('steps sliced as on 4 threads', () => {
  it('give the same results as on one', () => {
    const clips = JSON.parse(readFileSync(new URL('eval.json', EVAL), 'utf8'));
    const audio = wav(new URL(clips[33]?.file.slice(5) ?? clips[0].file.slice(5), EVAL));
    const encBytes = new Uint8Array(readFileSync(`${M}/pw-encoder-int8.onnx`));
    const decBytes = new Uint8Array(readFileSync(`${M}/pw-decoder-int8.onnx`));
    const run = (relaxed: boolean, threads: number) => {
      const encoder = new WasmEncoder(encBytes, { relaxed, threads });
      const decoder = new WasmDecoder(decBytes, { relaxed, threads });
      if (threads > 1) {
        const pool = new SerialPool(threads, [encoder.memory, decoder.memory]);
        encoder.attach(pool, 0);
        decoder.attach(pool, 1);
      }
      const frames = 2 * Math.ceil((audio.length + 16000) / 320);
      const states = encoder.run(logMel(audio, encoder.mels, frames)).slice();
      const logits = [decoder.start(states, [50258, 50278, 50359, 50363])];
      for (const token of [1000, 2000, 3000]) logits.push(decoder.next(token));
      return { states, logits };
    };
    const one = run(true, 1);
    for (const [relaxed, threads] of [[true, 4], [false, 4], [false, 1]] as const) {
      const other = run(relaxed, threads);
      let diff = 0;
      for (let i = 0; i < one.states.length; i++) diff = Math.max(diff, Math.abs(one.states[i] - other.states[i]));
      let ldiff = 0;
      for (let s = 0; s < one.logits.length; s++) for (let i = 0; i < one.logits[s].length; i++) ldiff = Math.max(ldiff, Math.abs(one.logits[s][i] - other.logits[s][i]));
      console.log(`relaxed ${relaxed}, ${threads} threads: max |Δ| encoder ${diff}, logits ${ldiff}`);
      expect(diff).toBe(0);
      expect(ldiff).toBe(0);
    }
  }, 300_000);
});
