// Long audio: FLEURS recordings joined (with 0.3 s of silence between them), transcribed in
// windows cut every 30 s or at pauses. Needs $WHISPER_MODELS and the recordings; CLIPS (20).

import { existsSync, readFileSync } from 'node:fs';
import { describe, it } from 'vitest';
import { Engine } from '../src/engine';
import { errors } from '../bench/score';

const M = process.env.WHISPER_MODELS ?? '';
const EVAL = new URL('../bench/public/eval/', import.meta.url);
const ready = !!M && existsSync(`${M}/pw-encoder-int8.onnx`) && existsSync(new URL('eval.json', EVAL));

function wav(file: URL): Float32Array {
  const b = readFileSync(file);
  const off = b.indexOf('data');
  return Float32Array.from({ length: b.readUInt32LE(off + 4) / 4 }, (_, i) => b.readFloatLE(off + 8 + 4 * i));
}

describe.skipIf(!ready)('long audio', () => {
  it('cut at pauses or every 30 s', async () => {
    const json = (f: string) => JSON.parse(readFileSync(`${M}/${f}`, 'utf8'));
    const engine = await Engine.create(
      { encoder: new Uint8Array(readFileSync(`${M}/pw-encoder-int8.onnx`)), decoder: new Uint8Array(readFileSync(`${M}/pw-decoder-int8.onnx`)), vocab: json('vocab.json'), addedTokens: json('added_tokens.json'), generationConfig: json('generation_config.json') },
      1,
    );
    const clips = JSON.parse(readFileSync(new URL('eval.json', EVAL), 'utf8')).slice(0, Number(process.env.CLIPS ?? 20));
    const parts = clips.map((c: { file: string }) => wav(new URL(c.file.slice(5), EVAL)));
    const gap = 4800;
    const audio = new Float32Array(parts.reduce((n: number, p: Float32Array) => n + p.length + gap, 0));
    let at = 0;
    for (const p of parts) {
      audio.set(p, at);
      at += p.length + gap;
    }
    const reference = clips.map((c: { text: string }) => c.text).join(' ');
    // each recording alone, for comparison
    const alone: string[] = [];
    for (const p of parts) alone.push((await engine.transcribe(p)).text);
    const e0 = errors(reference, alone.join(' '));
    console.log(`each alone: CER ${((100 * e0.charErrors) / e0.chars).toFixed(1)}%, WER ${((100 * e0.wordErrors) / e0.words).toFixed(1)}%`);
    for (const split of ['fixed', 'pause'] as const) {
      const t = await engine.transcribe(audio, { split });
      const e = errors(reference, t.text);
      console.log(`${split}: ${(audio.length / 16000).toFixed(0)} s in ${t.segments.length} segments, ${(t.stats.totalMs / 1000).toFixed(1)} s; CER ${((100 * e.charErrors) / e.chars).toFixed(1)}%, WER ${((100 * e.wordErrors) / e.words).toFixed(1)}%`);
      console.log('  cuts at', t.segments.map((s) => s.end.toFixed(1)).join(', '));
    }
  }, 1_800_000);
});
