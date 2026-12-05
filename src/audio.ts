// Audio files and recordings to Whisper's input: 16 kHz mono samples. The browser decodes them
// (WAV, MP3, AAC, Ogg… whatever it can) and resamples them to the context's rate.

const RATE = 16000;

/** 16 kHz mono samples of an audio file or recording. */
export async function decodeAudio(data: ArrayBuffer | Blob): Promise<Float32Array> {
  const bytes = data instanceof Blob ? await data.arrayBuffer() : data.slice(0);
  let ctx: OfflineAudioContext;
  try {
    ctx = new OfflineAudioContext(1, 1, RATE);
  } catch {
    // A browser that will not make a 16 kHz context: decode at 48 kHz, then resample here.
    ctx = new OfflineAudioContext(1, 1, 48000);
  }
  const buffer = await ctx.decodeAudioData(bytes);
  const mono = new Float32Array(buffer.length);
  for (let c = 0; c < buffer.numberOfChannels; c++) {
    const ch = buffer.getChannelData(c);
    for (let i = 0; i < mono.length; i++) mono[i] += ch[i] / buffer.numberOfChannels;
  }
  return buffer.sampleRate === RATE ? mono : resample(mono, buffer.sampleRate);
}

/** Resampled to 16 kHz: each output sample the mean of the input samples it covers (a box filter). */
function resample(x: Float32Array, rate: number): Float32Array {
  const ratio = rate / RATE;
  const out = new Float32Array(Math.floor(x.length / ratio));
  for (let i = 0; i < out.length; i++) {
    const from = Math.floor(i * ratio);
    const to = Math.min(x.length, Math.max(from + 1, Math.floor((i + 1) * ratio)));
    let s = 0;
    for (let j = from; j < to; j++) s += x[j];
    out[i] = s / (to - from);
  }
  return out;
}
