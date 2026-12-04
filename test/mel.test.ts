import { describe, expect, it } from 'vitest';
import { FFT, N_FFT, SAMPLE_RATE, WINDOW_FRAMES, logMel, melFilters } from '../src/mel';

/** The DFT, term by term. */
function dft(re: Float64Array, im: Float64Array) {
  const n = re.length;
  const or = new Float64Array(n);
  const oi = new Float64Array(n);
  for (let k = 0; k < n; k++) {
    for (let j = 0; j < n; j++) {
      const a = (-2 * Math.PI * k * j) / n;
      or[k] += re[j] * Math.cos(a) - im[j] * Math.sin(a);
      oi[k] += re[j] * Math.sin(a) + im[j] * Math.cos(a);
    }
  }
  return [or, oi];
}

describe('FFT', () => {
  for (const n of [1, 2, 8, 12, 30, 49, 400]) {
    it(`matches the DFT, n = ${n}`, () => {
      const re = Float64Array.from({ length: n }, () => Math.random() - 0.5);
      const im = Float64Array.from({ length: n }, () => Math.random() - 0.5);
      const [er, ei] = dft(re, im);
      const or = new Float64Array(n);
      const oi = new Float64Array(n);
      new FFT(n).transform(re, im, or, oi);
      for (let k = 0; k < n; k++) {
        expect(or[k]).toBeCloseTo(er[k], 9);
        expect(oi[k]).toBeCloseTo(ei[k], 9);
      }
    });
  }
});

describe('melFilters', () => {
  it('are triangles in order, each peaking at its centre', () => {
    const filters = melFilters(80);
    expect(filters).toHaveLength(80);
    let lastPeak = -1;
    for (const { first, weights } of filters) {
      if (!weights.length) continue;
      const peak = first + weights.indexOf(Math.max(...weights));
      expect(peak).toBeGreaterThanOrEqual(lastPeak);
      lastPeak = peak;
      for (const w of weights) expect(w).toBeGreaterThan(0);
    }
    // The top filter ends at 8 kHz (bin 200).
    const top = filters[79];
    expect(top.first + top.weights.length).toBeLessThanOrEqual(201);
  });
});

describe('logMel', () => {
  it('is [mels][3000]', () => {
    expect(logMel(new Float32Array(16000)).length).toBe(80 * WINDOW_FRAMES);
    expect(logMel(new Float32Array(16000), 128).length).toBe(128 * WINDOW_FRAMES);
  });

  it('is -1.5 throughout for silence', () => {
    const mel = logMel(new Float32Array(SAMPLE_RATE * 5));
    expect(mel.every((v) => v === -1.5)).toBe(true);
  });

  it('puts a 1 kHz tone in the filter centred nearest 1 kHz', () => {
    const tone = Float32Array.from({ length: SAMPLE_RATE * 2 }, (_, i) => 0.5 * Math.sin((2 * Math.PI * 1000 * i) / SAMPLE_RATE));
    const mel = logMel(tone);
    const t = 100; // a frame in the middle of the tone
    let best = 0;
    for (let m = 1; m < 80; m++) if (mel[m * WINDOW_FRAMES + t] > mel[best * WINDOW_FRAMES + t]) best = m;
    const filters = melFilters(80);
    const centreHz = (m: number) => (filters[m].first + filters[m].weights.indexOf(Math.max(...filters[m].weights))) * (SAMPLE_RATE / N_FFT);
    expect(Math.abs(centreHz(best) - 1000)).toBeLessThanOrEqual(SAMPLE_RATE / N_FFT);
    // After the tone: silence, floored at 8 below the maximum.
    expect(mel[best * WINDOW_FRAMES + 2000]).toBeCloseTo(mel[best * WINDOW_FRAMES + t] - 2, 5);
  });
});
