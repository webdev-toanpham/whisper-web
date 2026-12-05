// Whisper's input: the log-mel spectrogram of 16 kHz audio, as OpenAI's whisper/audio.py and
// Hugging Face's WhisperFeatureExtractor compute it.
//
//   audio, padded with silence (or cut) to 30 s
//   → 25 ms Hann windows every 10 ms, centred (reflect-padded at the ends)
//   → power spectrum (400-point FFT, 201 bins)
//   → Slaney mel filters, 0–8 kHz (librosa.filters.mel)
//   → log10, floored 8 below the maximum, then (x + 4) / 4
//
// The result is [mels][3000] (float32), the encoder's input_features without the batch.

export const SAMPLE_RATE = 16000;
export const N_FFT = 400;
export const HOP = 160;
/** Samples in Whisper's 30-second window. */
export const WINDOW_SAMPLES = 30 * SAMPLE_RATE;
/** Frames in the window: the encoder's input length (its convolutions halve it). */
export const WINDOW_FRAMES = WINDOW_SAMPLES / HOP;

const BINS = N_FFT / 2 + 1;

// ── FFT ───────────────────────────────────────────────────────────────────────────────

/**
 * A complex FFT of any size whose factors are small (400 = 4·4·5·5): Cooley–Tukey,
 * decimation in time, a plain DFT of each factor's size at each level.
 */
export class FFT {
  private readonly factors: number[] = [];
  private readonly cos: Float64Array;
  private readonly sin: Float64Array;
  private readonly tr: Float64Array;
  private readonly ti: Float64Array;
  readonly n: number;

  constructor(n: number) {
    this.n = n;
    let rest = n;
    for (const p of [4, 2, 3, 5]) {
      while (rest % p === 0) {
        this.factors.push(p);
        rest /= p;
      }
    }
    for (let p = 7; rest > 1; p += 2) {
      while (rest % p === 0) {
        this.factors.push(p);
        rest /= p;
      }
    }
    // W^j = exp(-2πi j / n)
    this.cos = new Float64Array(n);
    this.sin = new Float64Array(n);
    for (let j = 0; j < n; j++) {
      this.cos[j] = Math.cos((2 * Math.PI * j) / n);
      this.sin[j] = -Math.sin((2 * Math.PI * j) / n);
    }
    const most = Math.max(1, ...this.factors);
    this.tr = new Float64Array(most);
    this.ti = new Float64Array(most);
  }

  /** out = FFT(in). `inIm` may be null for real input. */
  transform(inRe: Float64Array, inIm: Float64Array | null, outRe: Float64Array, outIm: Float64Array): void {
    this.step(inRe, inIm, 0, 1, outRe, outIm, 0, this.n, 0);
  }

  private step(xr: Float64Array, xi: Float64Array | null, x0: number, stride: number, yr: Float64Array, yi: Float64Array, y0: number, n: number, level: number): void {
    if (n === 1) {
      yr[y0] = xr[x0];
      yi[y0] = xi ? xi[x0] : 0;
      return;
    }
    const p = this.factors[level];
    const m = n / p;
    // The p interleaved sub-sequences' FFTs, one after another in y.
    for (let r = 0; r < p; r++) this.step(xr, xi, x0 + r * stride, stride * p, yr, yi, y0 + r * m, m, level + 1);
    const { cos, sin, tr, ti } = this;
    const tw = this.n / n; // W_n^j = W_N^(j·tw)
    const wp = this.n / p; // W_p^j = W_N^(j·wp)
    for (let k = 0; k < m; k++) {
      // tr/ti[r] = Y_r[k] · W_n^(r·k)
      for (let r = 0; r < p; r++) {
        const a = yr[y0 + r * m + k];
        const b = yi[y0 + r * m + k];
        const j = (r * k * tw) % this.n;
        tr[r] = a * cos[j] - b * sin[j];
        ti[r] = a * sin[j] + b * cos[j];
      }
      // X[k + q·m] = Σ_r tr/ti[r] · W_p^(r·q)
      for (let q = 0; q < p; q++) {
        let sr = 0;
        let si = 0;
        for (let r = 0; r < p; r++) {
          const j = ((r * q) % p) * wp;
          sr += tr[r] * cos[j] - ti[r] * sin[j];
          si += tr[r] * sin[j] + ti[r] * cos[j];
        }
        yr[y0 + q * m + k] = sr;
        yi[y0 + q * m + k] = si;
      }
    }
  }
}

// ── Mel filters ───────────────────────────────────────────────────────────────────────

// Slaney's mel scale: linear below 1 kHz, logarithmic above.
const F_SP = 200 / 3;
const LOG_STEP = Math.log(6.4) / 27;
const hzToMel = (f: number) => (f < 1000 ? f / F_SP : 1000 / F_SP + Math.log(f / 1000) / LOG_STEP);
const melToHz = (m: number) => (m < 1000 / F_SP ? m * F_SP : 1000 * Math.exp((m - 1000 / F_SP) * LOG_STEP));

/** One mel filter: its weights over bins first, first + 1, … */
export interface MelFilter {
  first: number;
  weights: Float64Array;
}

/** `mels` triangular filters over the FFT's bins, 0–8 kHz, Slaney-normalized (librosa.filters.mel). */
export function melFilters(mels: number): MelFilter[] {
  const top = hzToMel(SAMPLE_RATE / 2);
  const hz = Array.from({ length: mels + 2 }, (_, i) => melToHz((top * i) / (mels + 1)));
  const binHz = (b: number) => (b * (SAMPLE_RATE / 2)) / (BINS - 1);
  const filters: MelFilter[] = [];
  for (let i = 0; i < mels; i++) {
    const norm = 2 / (hz[i + 2] - hz[i]);
    const w: number[] = [];
    let first = -1;
    for (let b = 0; b < BINS; b++) {
      const f = binHz(b);
      const v = Math.max(0, Math.min((f - hz[i]) / (hz[i + 1] - hz[i]), (hz[i + 2] - f) / (hz[i + 2] - hz[i + 1])));
      if (v > 0) {
        if (first < 0) first = b;
        w[b - first] = v * norm;
      } else if (first >= 0) break;
    }
    filters.push({ first: Math.max(0, first), weights: Float64Array.from(w, (v) => v ?? 0) });
  }
  return filters;
}

// ── Log-mel ───────────────────────────────────────────────────────────────────────────

const fft = new FFT(N_FFT);
/** Periodic Hann window (torch.hann_window's default). */
const hann = Float64Array.from({ length: N_FFT }, (_, i) => 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / N_FFT));
const filterCache = new Map<number, MelFilter[]>();

/**
 * The log-mel spectrogram of `audio` (16 kHz mono), [mels][frames]: the encoder's
 * input_features. The audio is padded with silence (or cut) to frames · 10 ms: 30 s by default,
 * as Whisper was trained.
 */
export function logMel(audio: Float32Array, mels = 80, frames = WINDOW_FRAMES): Float32Array {
  let filters = filterCache.get(mels);
  if (!filters) filterCache.set(mels, (filters = melFilters(mels)));

  // Padded to 30 s with silence, then reflect-padded by half a window at each end.
  const half = N_FFT / 2;
  const n = frames * HOP;
  const x = new Float64Array(n + N_FFT);
  const used = Math.min(audio.length, n);
  for (let i = 0; i < used; i++) x[half + i] = audio[i];
  for (let i = 1; i <= half; i++) {
    x[half - i] = x[half + i];
    x[half + n - 1 + i] = x[half + n - 1 - i];
  }

  const out = new Float32Array(mels * frames);
  const frame = new Float64Array(N_FFT);
  const re = new Float64Array(N_FFT);
  const im = new Float64Array(N_FFT);
  const power = new Float64Array(BINS);
  let max = -Infinity;
  for (let t = 0; t < frames; t++) {
    const start = t * HOP;
    for (let i = 0; i < N_FFT; i++) frame[i] = x[start + i] * hann[i];
    fft.transform(frame, null, re, im);
    for (let b = 0; b < BINS; b++) power[b] = re[b] * re[b] + im[b] * im[b];
    for (let m = 0; m < mels; m++) {
      const { first, weights } = filters[m];
      let s = 0;
      for (let j = 0; j < weights.length; j++) s += weights[j] * power[first + j];
      const v = Math.log10(Math.max(s, 1e-10));
      out[m * frames + t] = v;
      if (v > max) max = v;
    }
  }
  const floor = max - 8;
  for (let i = 0; i < out.length; i++) out[i] = (Math.max(out[i], floor) + 4) / 4;
  return out;
}
