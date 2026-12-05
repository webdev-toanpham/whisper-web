import { describe, expect, it } from 'vitest';
import { frameEnergy, isSilent, splitAudio } from '../src/segment';

const tone = (seconds: number, amp = 0.3) => Float32Array.from({ length: seconds * 16000 }, (_, i) => amp * Math.sin(i * 0.1));
const join = (...parts: Float32Array[]) => {
  const out = new Float32Array(parts.reduce((n, p) => n + p.length, 0));
  let at = 0;
  for (const p of parts) out.set(p, (at += p.length) - p.length);
  return out;
};

describe('splitAudio', () => {
  it('keeps audio of 30 s or less whole', () => {
    expect(splitAudio(tone(30))).toEqual([{ start: 0, end: 480000 }]);
  });

  it('cuts at pauses once a window holds 5 s', () => {
    const audio = join(tone(3), new Float32Array(8000), tone(4), new Float32Array(8000), tone(6));
    const spans = splitAudio(audio);
    // the first pause comes before 5 s: kept; the second is cut at
    expect(spans.length).toBe(2);
    expect(spans[0].end / 16000).toBeCloseTo(7.75, 1);
    expect(spans[1]).toEqual({ start: spans[0].end, end: audio.length });
  });

  it('cuts at the quietest moment between 20 and 30 s when there is no pause', () => {
    const quiet = Float32Array.from({ length: 4000 }, (_, i) => 0.05 * Math.sin(i * 0.1));
    const audio = join(tone(24), quiet, tone(20));
    const spans = splitAudio(audio);
    expect(spans.length).toBe(2);
    expect(spans[0].end / 16000).toBeGreaterThan(24);
    expect(spans[0].end / 16000).toBeLessThan(24.25);
  });

  it('cuts every 30 s when told to', () => {
    const spans = splitAudio(tone(70), { split: 'fixed' });
    expect(spans.map((s) => s.end)).toEqual([480000, 960000, 1120000]);
  });
});

describe('isSilent', () => {
  it('tells silence from sound', () => {
    const audio = join(tone(5), new Float32Array(16000 * 5), tone(5));
    const energy = frameEnergy(audio);
    expect(isSilent(energy, { start: 0, end: 80000 })).toBe(false);
    expect(isSilent(energy, { start: 80000, end: 160000 })).toBe(true);
  });
});
