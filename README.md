# whisper-web

Vietnamese speech recognition in the browser, with [PhoWhisper](https://huggingface.co/vinai/PhoWhisper-small) (VinAI's Whisper fine-tuned on 844 hours of Vietnamese).

- **Private.** The audio never leaves the device, and no server is needed.
- **No dependencies.** It runs on WebAssembly SIMD kernels of its own, assembled in TypeScript, without ONNX Runtime. It reads the weights straight from the int8 ONNX files on Hugging Face and holds each weight once.
- **Any modern browser.** WebAssembly SIMD is in Chrome and Edge 91+, Firefox 89+ and Safari 16.4+.
- **Multithreaded where allowed.** It uses several threads when the page is cross-origin isolated, and one otherwise.
- **Faster where relaxed SIMD is there** (Chrome, Edge, Firefox). Its int8 dot product does the same work in fewer instructions, with exactly the same results.

**Status: 0.1.0, early.** The engine works on computers and phones, but the API may still change.

## Install

From GitHub (the `prepare` script builds `dist/`):

```sh
npm install github:webdev-toanpham/whisper-web#v0.1.0
```

## Usage

```ts
import { Whisper, decodeAudio } from 'whisper-web';

const whisper = await Whisper.load({ model: 'phowhisper-base' });
const samples = await decodeAudio(file); // a File, Blob or ArrayBuffer: WAV, MP3, AAC… → 16 kHz mono
const { text, segments } = await whisper.transcribe(samples);
// segments: [{ start: 0, end: 7.8, text: '…' }, …], in seconds
```

`npm run demo` serves a page that transcribes a file or a recording from the microphone (`demo/`). It runs on the built library.

- The engine runs in a worker, so the page stays responsive.
- `Whisper.load()` downloads the model's files once, then reads them from the Cache API.
- **Long audio** is cut into windows at pauses: 300 ms of silence or more, once a window holds 5 s. A window with no pause by 30 s is cut at its quietest moment after 20 s. Silent stretches are skipped, since Whisper tends to make up words on silence.
- Each window comes back as a segment with its start and end. Pass `onSegment` to `transcribe()` to get each segment as soon as it is ready.
- Shorter audio gets a window as long as itself plus 1 s of silence, rather than Whisper's full 30 seconds. On recordings of about 12 seconds that is twice as fast. Pass `{ window: 'full' }` to `transcribe()` for 30-second windows, a little more accurate with `phowhisper-small` (below).

Options:

- `model`: `'phowhisper-base'` (default) or `'phowhisper-small'`.
- `threads`: up to 4 by default, one fewer than the cores.
- `cache`: the Cache API bucket, or `false`.
- `onProgress(loaded, total)`: download progress, in bytes.

**Threads need cross-origin isolation.** Serve the page with these headers:

```
Cross-Origin-Opener-Policy: same-origin
Cross-Origin-Embedder-Policy: require-corp
```

Without them, the engine runs on one thread.

**Bundlers.** `dist/` holds three modules: `index.js` (the page side), `worker.js` (the engine) and `helper.js` (its threads, started by `worker.js`). They start each other with `new Worker(new URL('./worker.js', import.meta.url), { type: 'module' })`, which Vite, webpack 5 and Parcel follow. Without a bundler, serve the three files (and `chunks/`) side by side.

| Model | Download | Memory | WER (FLEURS vi) | Best for |
|---|---|---|---|---|
| `phowhisper-base` | 77 MB | 140 MB | 13% | phones, any device |
| `phowhisper-small` | 250 MB | 360 MB | 8.8% | computers |

## Results

FLEURS's Vietnamese test set (`npm run eval-data`), greedy decoding, the engine bench (`bench/engine.html`). RTF is the time taken divided by the audio's length.

| Device | Model | Threads | Encoder s | ms/token | RTF | CER % | WER % |
|---|---|---|---|---|---|---|---|
| M4 Mac, Chrome | base | 1 | 1.80 | 2.9 | 0.186 | 7.5 | 13.1 |
| | base | 2 | 1.07 | 2.4 | 0.115 | | |
| | base | 4 | 0.58 | 2.4 | **0.071** | | |
| | small | 1 | 7.01 | 8.6 | 0.704 | 5.2 | 8.8 |
| | small | 2 | 4.15 | 6.8 | 0.423 | | |
| | small | 4 | 2.19 | 6.2 | **0.241** | | |
| iPhone 13 Pro Max, Safari | base | 1 | 2.51 | 4.1 | 0.249 | 7.8 | 13.2 |
| | base | 2 | 1.68 | 3.8 | 0.174 | | |
| | base | 3 | 1.52 | 4.4 | **0.165** | | |
| | small | 2 | 8.01 | 12.0 | 0.836 | 5.6 | 8.1 |

- These runs used 30-second windows: 20 recordings (239 s of speech) on the M4, 10 on the iPhone. With windows the length of the audio (the default now), the M4 is about twice as fast (60 recordings, 4 threads):

| Model | Window | Encoder s | RTF | CER % | WER % |
|---|---|---|---|---|---|
| base | 30 s | 0.58 | 0.067 | 10.4 | 17.9 |
| base | audio + 1 s | 0.19 | **0.032** | 10.4 | 17.7 |
| small | 30 s | 2.15 | 0.223 | 8.3 | 13.2 |
| small | audio + 1 s | 0.74 | **0.102** | 8.6 | 13.7 |

  On 20 recordings, padding with 0, 1, 2 and 5 s gave base a WER of 13.7, 12.5, 12.7 and 13.2% (30 s: 13.1%). The 60 recordings are harder than the first 20.
- **Relaxed SIMD.** On the M4 in Chrome (60 recordings, windows of the audio's length), relaxed SIMD makes the encoder 1.5–2.5× faster. Its transcripts are identical to the plain kernels', on every recording. Safari has no relaxed SIMD and runs the plain kernels.

| Model | Kernels | Threads | Encoder s | ms/token | RTF |
|---|---|---|---|---|---|
| base | plain | 4 | 0.19 | 2.2 | 0.032 |
| base | relaxed | 1 | 0.31 | 1.5 | 0.040 |
| base | relaxed | 4 | 0.12 | 1.9 | **0.024** |
| small | plain | 4 | 0.77 | 5.4 | 0.105 |
| small | relaxed | 1 | 1.15 | 4.5 | 0.136 |
| small | relaxed | 4 | 0.46 | 5.0 | **0.073** |
- PhoWhisper writes in lowercase, without punctuation, and spells numbers out. The references use digits, so its scores count every number as errors.

- **The cross-attention cache is int8**, with a scale per row of 64. That is a quarter of the memory, 28 MB instead of 110 for small. Its scores are computed in int32, with the query quantized to 16 bits. On 60 recordings it changed little: base WER 17.7 → 17.8%, small 13.7 → 13.6%. The figures in the table above were measured before this change: 160 and 440 MB, now 140 and 360.

- **Long audio.** We joined 30 FLEURS recordings with 0.3 s of silence between them (393 s), and transcribed them three ways with base:

| Windows | Segments | WER % |
|---|---|---|
| every 30 s | 14 | 49.8 |
| at pauses | 39 | **26.4** |
| each recording alone | 30 | 29.0 |

  Cutting every 30 s cuts words in two. Worse, PhoWhisper often stops after the first sentence of a long window: it was trained on single utterances.

### How it compares with ONNX Runtime Web

On the same int8 files:

- **Accuracy is the same.** The decoder gives the same tokens as ONNX Runtime's (443 of 443 steps for PhoWhisper-small). The encoder's output is within 25–27 dB of ONNX Runtime's; ONNX Runtime's own int8 encoder is within 16 dB of fp32.
- **The decoder is 4–7× faster a token.** M4, PhoWhisper-small: 8.6 ms on one thread, against 37 ms for ONNX Runtime on four (PhoWhisper-base: 2.9 against 17.7). ONNX Runtime copies the decoder's whole cache in and out at every step (110 MB of cross-attention keys and values for small). Here the caches stay where they are written.
- **It fits on phones.** On the iPhone 13 Pro Max, ONNX Runtime crashed the page whenever it held an encoder and a decoder at once, unless both were int8 on the CPU. Its WebGPU encoder crashed the page even next to our decoder with PhoWhisper-base. This engine ran PhoWhisper-small there in 440 MB (360 MB now).

## The benches

```sh
npm install
npm run eval-data   # 20 recordings of FLEURS's Vietnamese test set (bench/public/eval/, not committed)
npm run sample      # macOS: a Vietnamese recording for the encoder bench (bench/public/sample.wav)
npm run bench       # http://localhost:5173/, cross-origin isolated
```

| Page | What it measures |
|---|---|
| `engine.html` | The library itself: each model and number of threads. |
| `transcribe.html` | Each pairing of encoder and decoder: ONNX Runtime on WebAssembly or WebGPU, or our kernels (`kernels`) for the decoder. |
| `index.html` | ONNX Runtime's encoder alone, for each backend and kind of weights. |

How the pages work:

- **Runs.** Each run loads the page afresh. `?plan=computer|phone` queues a plan, and `?run=…` queues one run (see each page's source).
- **Results.** They are kept in localStorage, and sent to the dev server, which appends them to `bench/results.jsonl`.
- **Phones.** To test on a phone, serve the page over HTTPS, which threads need, for example with `cloudflared tunnel --url http://localhost:5173`.

Tests: `npm test`. The engine's tests against ONNX Runtime also need `WHISPER_MODELS`, a folder with the int8 encoder and decoder and the tokenizer's files (see `test/wasm-decoder.test.ts`).

## How it works

- **`src/mel.ts`**: the log-mel spectrogram, as OpenAI and Hugging Face compute it. Its mel filters match OpenAI's to 2e-9.
- **`src/kernels.ts`**: the WebAssembly SIMD module, assembled in TypeScript.
  - Int8 matrix products with exact int32 sums: `i32x4.dot_i16x8_s`, or, where relaxed SIMD is, `i32x4.relaxed_dot_i8x16_i7x16_add_s`. Its second operand must be 7-bit for the same result everywhere, so each uint8 activation is split in two (q = hi·128 + lo).
  - Attention with a SIMD exp.
  - DynamicQuantizeLinear, LayerNorm, GELU (erf).
- **`src/wasm-encoder.ts`, `src/wasm-decoder.ts`**: Whisper's encoder and decoder.
  - Their weights are found in the ONNX graphs by node name (`src/onnx.ts`, `src/weights.ts`).
  - Every layer quantizes its input as the ONNX graph does.
  - The two convolutions are computed as matrix products.
  - The decoder keeps its cross-attention cache as int8 (`rowquant`, `attend8`).
- **`src/pool.ts`**: the threads. Helper workers share the engine's memory and each takes a slice of every step: rows of a matrix product, query rows or heads of attention. They meet through Atomics, so handing out a step costs microseconds.
- **`src/segment.ts`**: long audio cut at pauses, and silent stretches found, by the energy of each 10 ms frame.
- **`src/engine.ts`, `src/worker.ts`, `src/index.ts`**: the engine, its worker, and the API.

### Earlier findings (ONNX Runtime Web)

These led to the engine above.

- **On the M4, WebGPU ran the encoder 25–30× faster than 4 WebAssembly threads.** whisper-small fp16 took 0.17 s for a 30-second window; on the iPhone it took 0.99 s.
- **WebGPU did not fit on the iPhone with a decoder.**
  - Safari keeps WebGPU memory across page reloads.
  - ONNX Runtime's older JSEP backend gave wrong fp16 results.
- **ONNX Runtime's WebAssembly matrix products reach about 12 GMAC/s on one thread in Chrome on the M4.**
- **fp16 and int8 encoders barely change the transcripts**, although their outputs keep only 32 and 16 dB of SNR.

## Next

- **Word timestamps.** Today segments are timed, words are not.
- **The npm package.** Today, install from GitHub.

## Models and data

| | Source | License |
|---|---|---|
| PhoWhisper-base, PhoWhisper-small | [vinai/PhoWhisper-base](https://huggingface.co/vinai/PhoWhisper-base), [-small](https://huggingface.co/vinai/PhoWhisper-small); int8 ONNX by [huuquyet](https://huggingface.co/huuquyet) | BSD-3-Clause |
| whisper-base, whisper-small (benches) | OpenAI's weights, ONNX by [onnx-community](https://huggingface.co/onnx-community) | MIT |
| FLEURS (evaluation) | [google/fleurs](https://huggingface.co/datasets/google/fleurs), Vietnamese test set | CC-BY-4.0 |

## License

Apache-2.0. The models and data have their own licenses (above).
