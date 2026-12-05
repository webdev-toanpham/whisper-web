# whisper-web

Vietnamese speech recognition in the browser, with [PhoWhisper](https://huggingface.co/vinai/PhoWhisper-small) (VinAI's Whisper fine-tuned on 844 hours of Vietnamese).

- **Private.** The audio never leaves the device, and no server is needed.
- **No dependencies.** It runs on WebAssembly SIMD kernels of its own, assembled in TypeScript, without ONNX Runtime. It reads the weights straight from the int8 ONNX files on Hugging Face and holds each weight once.
- **Any modern browser.** WebAssembly SIMD is in Chrome and Edge 91+, Firefox 89+ and Safari 16.4+.
- **Multithreaded where allowed.** It uses several threads when the page is cross-origin isolated, and one otherwise.

**Status: work in progress.** The engine works, but the API may change and there is no npm package yet.

## Usage

```ts
import { Whisper } from 'whisper-web';

const whisper = await Whisper.load({ model: 'phowhisper-base' });
const { text, stats } = await whisper.transcribe(samples); // Float32Array, 16 kHz mono
```

- The engine runs in a worker, so the page stays responsive.
- `Whisper.load()` downloads the model's files once, then reads them from the Cache API.
- Audio longer than 30 seconds is transcribed 30 seconds at a time.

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

| Model | Download | Memory | WER (FLEURS vi) | Best for |
|---|---|---|---|---|
| `phowhisper-base` | 77 MB | 160 MB | 13% | phones, any device |
| `phowhisper-small` | 250 MB | 440 MB | 8.8% | computers |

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

- The M4 runs used 20 recordings (239 s of speech), the iPhone runs 10. The encoder runs once per 30-second window, so recordings of about 12 seconds pay for more audio than they have.
- PhoWhisper writes in lowercase, without punctuation, and spells numbers out. The references use digits, so its scores count every number as errors.

### How it compares with ONNX Runtime Web

On the same int8 files:

- **Accuracy is the same.** The decoder gives the same tokens as ONNX Runtime's (443 of 443 steps for PhoWhisper-small). The encoder's output is within 25–27 dB of ONNX Runtime's; ONNX Runtime's own int8 encoder is within 16 dB of fp32.
- **The decoder is 4–7× faster a token.** M4, PhoWhisper-small: 8.6 ms on one thread, against 37 ms for ONNX Runtime on four (PhoWhisper-base: 2.9 against 17.7). ONNX Runtime copies the decoder's whole cache in and out at every step (110 MB of cross-attention keys and values for small). Here the caches stay where they are written.
- **It fits on phones.** On the iPhone 13 Pro Max, ONNX Runtime crashed the page whenever it held an encoder and a decoder at once, unless both were int8 on the CPU. Its WebGPU encoder crashed the page even next to our decoder with PhoWhisper-base. This engine runs PhoWhisper-small in 440 MB.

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
  - Int8 matrix products with exact int32 sums (`i32x4.dot_i16x8_s`).
  - Attention with a SIMD exp.
  - DynamicQuantizeLinear, LayerNorm, GELU (erf).
- **`src/wasm-encoder.ts`, `src/wasm-decoder.ts`**: Whisper's encoder and decoder. Their weights are found in the ONNX graphs by node name (`src/onnx.ts`, `src/weights.ts`). Every layer quantizes its input as the ONNX graph does. The two convolutions are computed as matrix products.
- **`src/pool.ts`**: the threads. Helper workers share the engine's memory and each takes a slice of every step: rows of a matrix product, query rows or heads of attention. They meet through Atomics, so handing out a step costs microseconds.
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

- **Windows the length of the audio.** Today the encoder always runs on 30 seconds; shorter windows would make short recordings 2–3× faster. Whisper is trained on 30-second windows, so the accuracy has to be checked.
- **Less memory for small.** Its cross-attention cache could be int8 or fp16 (110 MB today).
- **Relaxed SIMD where browsers have it** (Chrome, including on Android): its int8 dot product does 4× the work per instruction. Safari would keep today's kernels.
- **Long audio.** Today windows are cut every 30 seconds; cut them at pauses instead, and add timestamps.
- **A build for bundlers**, and the npm package.

## Models and data

| | Source | License |
|---|---|---|
| PhoWhisper-base, PhoWhisper-small | [vinai/PhoWhisper-base](https://huggingface.co/vinai/PhoWhisper-base), [-small](https://huggingface.co/vinai/PhoWhisper-small); int8 ONNX by [huuquyet](https://huggingface.co/huuquyet) | BSD-3-Clause |
| whisper-base, whisper-small (benches) | OpenAI's weights, ONNX by [onnx-community](https://huggingface.co/onnx-community) | MIT |
| FLEURS (evaluation) | [google/fleurs](https://huggingface.co/datasets/google/fleurs), Vietnamese test set | CC-BY-4.0 |

## License

Apache-2.0. The models and data have their own licenses (above).
