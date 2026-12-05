// Cutting long audio into windows of at most 30 seconds, where Whisper reads them, at pauses
// rather than every 30 seconds (which cuts words in two), and telling silent stretches apart
// (Whisper tends to make up words on silence). By the audio's energy, every 10 ms.

import { HOP, SAMPLE_RATE } from './mel';

/** A stretch of audio, in samples. */
export interface Span {
  start: number;
  end: number;
}

/** Energy in dB (relative to full scale) of each 10 ms frame. */
export function frameEnergy(audio: Float32Array): Float32Array {
  const n = Math.ceil(audio.length / HOP);
  const db = new Float32Array(n);
  for (let f = 0; f < n; f++) {
    let s = 0;
    const end = Math.min(audio.length, (f + 1) * HOP);
    for (let i = f * HOP; i < end; i++) s += audio[i] * audio[i];
    db[f] = 10 * Math.log10(s / HOP + 1e-10);
  }
  return db;
}

export interface SplitOptions {
  /**
   * 'pause' (default): cut at pauses (300 ms of silence or more) once a window holds 5 s,
   * else at the quietest moment between 20 and 30 s. 'fixed': every 30 s.
   */
  split?: 'pause' | 'fixed';
}

const MAX = 30 * SAMPLE_RATE;
const MIN = 5 * SAMPLE_RATE;
const SEARCH_FROM = 20 * SAMPLE_RATE;
const SMOOTH = 30; // frames (300 ms) averaged when looking for the quietest moment
const PAUSE = 30; // frames (300 ms) of silence that make a pause

/**
 * The level under which a frame is silence: a little above the recording's noise floor (its
 * 10th percentile), and at least 15 dB under its loudest frame. Quiet speakers stay above it.
 */
export function silenceLevel(energy: Float32Array, margin = 8): number {
  if (energy.length === 0) return -Infinity;
  const sorted = Float32Array.from(energy).sort();
  const floor = sorted[Math.floor(sorted.length * 0.1)];
  const loudest = sorted[sorted.length - 1];
  return Math.min(loudest - 15, floor + margin);
}

/** The middle of each pause (frames), in order. */
function pauses(energy: Float32Array, level: number): number[] {
  const out: number[] = [];
  let run = 0;
  for (let f = 0; f <= energy.length; f++) {
    if (f < energy.length && energy[f] < level) run++;
    else {
      if (run >= PAUSE) out.push(f - (run >> 1));
      run = 0;
    }
  }
  return out;
}

/** The middle of the quietest 300 ms in frames [from, to). */
function quietest(energy: Float32Array, from: number, to: number): number {
  let best = from;
  let bestSum = Infinity;
  let sum = 0;
  for (let f = from; f < from + SMOOTH; f++) sum += energy[f];
  for (let f = from; f + SMOOTH <= to; f++) {
    if (sum < bestSum) {
      bestSum = sum;
      best = f;
    }
    sum += energy[f + SMOOTH] - energy[f];
  }
  return best + SMOOTH / 2;
}

/** Windows of at most 30 s covering `audio`, one after another. */
export function splitAudio(audio: Float32Array, options: SplitOptions = {}, energy = frameEnergy(audio)): Span[] {
  const spans: Span[] = [];
  const atPauses = options.split !== 'fixed';
  const cuts = atPauses ? pauses(energy, silenceLevel(energy)).map((f) => f * HOP) : [];
  let next = 0; // the first pause not yet passed
  for (let start = 0; start < audio.length; ) {
    let end = Math.min(audio.length, start + MAX);
    if (atPauses) {
      while (next < cuts.length && cuts[next] < start + MIN) next++;
      if (next < cuts.length && cuts[next] <= start + MAX && cuts[next] < audio.length) end = cuts[next];
      else if (end < audio.length) end = quietest(energy, Math.floor((start + SEARCH_FROM) / HOP), Math.floor((start + MAX) / HOP)) * HOP;
    }
    spans.push({ start, end });
    start = end;
  }
  if (spans.length === 0) spans.push({ start: 0, end: audio.length });
  return spans;
}

/**
 * Whether a span is silence: under 200 ms of frames above `level` (by default 6 dB over the
 * noise floor, and −65 dBFS). Low, as a quiet word dropped is worse than some silence kept.
 */
export function isSilent(energy: Float32Array, span: Span, level = Math.max(silenceLevel(energy, 6), -65)): boolean {
  let loud = 0;
  for (let f = Math.floor(span.start / HOP), end = Math.ceil(span.end / HOP); f < end; f++) if (energy[f] > level) loud++;
  return loud < 20;
}
