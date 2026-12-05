# whisper-web

Whisper speech recognition in the browser, Vietnamese first ([PhoWhisper](https://huggingface.co/vinai/PhoWhisper-small)): the audio never leaves the device, and no server is needed.

**Status: work in progress.** There is no library API yet. This repository measures what Whisper costs on computers and phones, to pick the models and backends the library will use. So far:

1. **The encoder**, on each backend and kind of weights.
2. **Transcription end to end**: log-mel, encoder, greedy decoding, on real Vietnamese recordings.

## How Whisper spends its time

Whisper reads audio in 30-second windows. For each window:

1. **The encoder** runs once over 1500 positions: large batched matrix products.
2. **The decoder's first step** reads the prompt (`<|startoftranscript|> <|vi|> <|transcribe|> <|notimestamps|>`). It also computes each layer's cross-attention keys and values from the encoder's output, which is batched work too.
3. **Each later step** writes one token, a few per word.

In arithmetic, the encoder is most of a window:

| Model | Encoder, one window | Decoder, ~150 tokens |
|---|---|---|
| base | ~48 GMAC | ~7 GMAC |
| small | ~190 GMAC | ~21 GMAC |
| large-v3-turbo | ~1150 GMAC | ~24 GMAC |

But the decoder's steps are small and many, so their overhead counts as much as their arithmetic (see the results).

## The benches

```sh
npm install
npm run sample      # macOS: a Vietnamese recording for the encoder bench (bench/public/sample.wav)
npm run eval-data   # 20 recordings of FLEURS's Vietnamese test set (bench/public/eval/)
npm run bench       # http://localhost:5173/, cross-origin isolated
```

Neither the recording nor FLEURS's audio is committed.

- **`index.html`: the encoder.** It runs one 30-second window on ONNX Runtime Web with WebAssembly (1–6 threads) or WebGPU, for fp32, fp16, int8 and q4 weights. SNR compares the output with the fp32 weights' on WebAssembly.
- **`transcribe.html`: transcription.** It transcribes the FLEURS recordings with a chosen encoder and decoder, each with its own weights and backend, and scores the text.

Both pages work the same way:

- **Plans.** "Plan: computer" and "Plan: phone" (or `?plan=computer`, `?plan=phone`) queue a set of runs. `?run=` queues one run, and can be repeated:
  - encoder: `?run=whisper-small/fp16/webgpu/2` (model/weights/backend/threads);
  - transcription: `?run=phowhisper-small/fp16/webgpu/int8/wasm/2/10` (model/encoder weights/backend/decoder weights/backend/threads/clips).
- **Fresh page per run.** Each run loads the page afresh, so no earlier session is still in memory.
- **Saved results.** Results are kept in localStorage, so a run that crashes the page (out of memory) shows as crashed.
- **Collected results.** Each result is also sent to the dev server, which appends it to `bench/results.jsonl`, so results from a phone arrive without copying. "Copy JSON" copies them too.
- **Model files.** They come from Hugging Face, pinned to a revision and checked (SHA-256, or git's hash), then kept in the Cache API.

To test on a phone, the page must be served over HTTPS for WebAssembly threads. For example, use a Cloudflare quick tunnel: `cloudflared tunnel --url http://localhost:5173`.

## Encoder results

Seconds for one 30-second window (median of 3 runs, after a first run that compiles WebGPU's shaders). SNR is in dB, against fp32 on WebAssembly. Input: 21 s of Vietnamese speech.

**M4 Mac, Chrome 158** (10 cores, ONNX Runtime Web 1.31.1):

| Encoder | wasm, 1 thread | 2 threads | 4 threads | WebGPU | SNR, wasm / WebGPU |
|---|---|---|---|---|---|
| base fp32 | | | 1.32 | 0.081 | – / 112 |
| base fp16 | | | 1.51 | **0.049** | 63 / 32 |
| base int8 | 4.24 | 2.17 | 1.22 | 0.92 ¹ | 16 / 16 |
| base q4 | | | 1.34 | 0.094 | 15 / 15 |
| small fp32 | | | 5.26 | 0.29 | – / 109 |
| small fp16 | | | 6.03 | **0.17** | 67 / 32 |
| small int8 | 15.9 | 8.11 | 5.04 | 3.89 ¹ | 17 / 17 |
| small q4 | | | 5.52 | 0.31 | 17 / 17 |
| PhoWhisper-small fp32 | | | 5.57 | 0.29 | – / 110 |
| PhoWhisper-small int8 | | | 4.57 | | 18 / – |

¹ Its int8 MatMuls run on the CPU.

**iPhone 13 Pro Max, Safari 26.5** (A15: 2 fast cores and 4 efficient ones):

| Encoder | wasm, 1 thread | 2 threads | 4 threads | WebGPU |
|---|---|---|---|---|
| base fp32 | | 1.66 | | 0.56 |
| base fp16 | | | | **0.29** |
| base int8 | 2.65 | 1.99 | 2.01 | |
| base q4 | | | | 0.60 |
| small fp16 | | | | **0.99** |
| small int8 | | 6.40 | 6.78 | |
| small q4 | | | | 1.88 |

What this says:

- **WebGPU is far faster than WebAssembly**: 25–30× on the M4, more than 6× on the iPhone. whisper-small takes 0.17 s for a 30-second window on the M4 and 0.99 s on the iPhone, with fp16 weights.
- **fp16 is the right choice for WebGPU.** It is twice as fast as fp32. q4 is slower than fp16 on the iPhone, because unpacking the weights costs more than reading them saves.
- **Quantized encoders keep only 15–18 dB of SNR**, but the transcripts barely suffer (below). fp16 keeps 32 dB on WebGPU, which computes in fp16.
- **4 threads are no faster than 2 on the iPhone**: the A15 has two fast cores.
- **ONNX Runtime's WebAssembly reaches about 12 GMAC/s on one thread in Chrome** on the M4 (base fp32: 4.05 s). Safari on the iPhone does better on one thread (base int8: 2.65 s against 4.07 s). In our tests, a hand-written WebAssembly SIMD GEMM reaches about 30 GMAC/s a thread in the same Chrome.
- **ORT's older WebGPU EP (JSEP) gives wrong fp16 results** (SNR 4–12 dB) and is slower. Use `onnxruntime-web/webgpu`.
- **Safari keeps WebGPU memory across page reloads.** In one tab, after a few WebGPU sessions, the next one crashed the page or lost its GPU device. Each of them alone, in a new tab, worked. So a page should create one WebGPU session and keep it. On an iPhone, run WebGPU configurations in a new tab each, with `?run=`.
- **The log-mel takes 75 ms** a window in JavaScript (100 ms on the iPhone).

## Transcription results

20 recordings of FLEURS's Vietnamese test set (239 s of read speech), greedy decoding.

Columns:

- **Encoder** and **prompt**: medians per recording. Prompt is the decoder's first step.
- **ms/token**: the median of the later steps.
- **RTF**: the time taken divided by the audio's length, leaving out the first recording.
- **CER** and **WER**: character and word error rates, after lowercasing, removing punctuation and placing Vietnamese tone marks one way (hóa = hoá).

**M4 Mac, Chrome 158**, 4 threads:

| Model | Encoder | Decoder | Encoder s | Prompt ms | ms/token | RTF | CER % | WER % |
|---|---|---|---|---|---|---|---|---|
| PhoWhisper-small | fp32 wasm | fp32 wasm | 5.21 | 658 | 15.8 | 0.571 | 5.0 | 8.2 |
| PhoWhisper-small | fp32 wasm | int8 wasm | 5.17 | 556 | 36.7 | 0.660 | 5.0 | 8.2 |
| PhoWhisper-small | int8 wasm | fp32 wasm | 4.53 | 661 | 15.9 | 0.518 | 5.7 | 9.8 |
| PhoWhisper-small | int8 wasm | int8 wasm | 4.44 | 559 | 36.6 | 0.599 | 5.3 | 9.3 |
| PhoWhisper-small | fp32 WebGPU | int8 wasm | 0.28 | 560 | 37.0 | 0.254 | 5.0 | 8.2 |
| PhoWhisper-small | fp32 WebGPU | fp32 WebGPU | 0.27 | 59 | 23.5 | **0.148** | 5.0 | 8.2 |
| whisper-small | fp32 wasm | fp32 wasm | 5.21 | 654 | 15.9 | 0.562 | 8.1 | 18.7 |
| whisper-small | fp16 WebGPU | fp32 wasm | 0.17 | 648 | 16.2 | 0.144 | 8.2 | 18.9 |
| whisper-small | fp16 WebGPU | int8 wasm | 0.17 | 560 | 36.8 | 0.227 | 9.2 | 21.6 |
| whisper-small | fp16 WebGPU | fp16 WebGPU | 0.16 | 43 | 21.1 | **0.114** | 8.1 | 18.9 |
| whisper-small | fp16 WebGPU | q4 WebGPU | 0.16 | 60 | 21.5 | 0.117 | 8.6 | 19.6 |

What this says:

- **PhoWhisper-small makes half the word errors of whisper-small** (WER 8.2% against 18.7%) at the same speed. It writes in lowercase, without punctuation, and spells numbers out ("ba mươi sáu" for 36). The references use digits, so its scores count every number as errors.
- **fp16 and int8 encoders barely change the transcripts.** fp16: 18.9% against 18.7%. int8: 9.8% against 8.2%.
- **The int8 decoder is as accurate as fp32 for PhoWhisper, but slower on WebAssembly**: 37 ms a token against 16. Probably ONNX Runtime quantizing each step's activations on the fly costs more, at one token a step, than the smaller weights save.
- **Once the encoder is on WebGPU, the decoder takes most of the time.** On WebAssembly, its prompt step takes about 0.6 s. That step computes the cross-attention keys and values: about 21 GMAC, batched work like the encoder's. Each token then takes 16–37 ms.
- **Decoder steps are overhead-bound on both backends.** A whisper-small step is about 140 M multiply-adds. On WebGPU, q4 is no faster than fp16, at 21 ms a token. With int8 weights, a step reads about 150 MB, about 2 ms of memory bandwidth on the M4. ONNX Runtime takes 16–37 ms on WebAssembly and 21 ms on WebGPU. That leaves room for kernels of our own.

**iPhone 13 Pro Max, Safari 26.5**, 2 threads, 10 recordings:

| Model | Encoder | Decoder | Encoder s | Prompt ms | ms/token | RTF | CER % | WER % |
|---|---|---|---|---|---|---|---|---|
| PhoWhisper-small | int8 wasm | int8 wasm | 5.46 | 692 | 36.2 | 0.666 | 5.8 | 9.5 |

Only that pairing ran. Every pairing with the encoder on WebGPU, or with fp32 weights, crashed the page:

| Encoder | Decoder | Where it crashed |
|---|---|---|
| whisper-small fp16 WebGPU | int8 wasm | in the decoder's first step, after the encoder had run (1.07 s). Lean sessions (below) did not help. |
| whisper-small fp16 WebGPU | fp16 WebGPU | while creating the decoder's session |
| PhoWhisper-small fp32 WebGPU | int8 wasm | not logged |
| PhoWhisper-small int8 wasm | fp32 wasm | not logged |

What this says:

- **On phones, ONNX Runtime Web cannot hold an encoder and a decoder at once, unless both are int8 on the CPU.** While a session loads, its model is in memory several times: the downloaded bytes, the copy in WebAssembly memory, and the GPU's copy.
- **The decoder on WebAssembly copies its cache at every step.** After the prompt step, its cross-attention keys and values (110 MB in fp32 for small) come out into JavaScript, and each later step copies them back in. That costs memory, and probably most of the 16–37 ms a token.
- **What the bench does about memory:**
  - It downloads a run's files in a page load of their own, before the run.
  - `/lean` at the end of a `?run=` makes lean sessions: WebGPU buffers released after each run, no CPU memory arena or patterns, no prepacked weights.
  - Neither was enough here.
- **After a crash, the page's cached files were gone**, and the next run downloaded them again.

## Next

- **Decoder steps on own WebAssembly kernels**, for phones above all:
  - int8 weights held once, about 150 MB for small;
  - the caches kept in place, with nothing copied at each step.

  The arithmetic and memory traffic of a step need about 2–5 ms, against 16–37 ms with ONNX Runtime. Then ONNX Runtime only has to run the encoder, on WebGPU, which fits on the iPhone alone (0.99 s a window).
- **The cross-attention keys and values** (the prompt step's 21 GMAC) computed with the encoder on the GPU, or with own kernels.
- **PhoWhisper-base**, a lighter model for phones, to measure: accuracy against small, and speed.
- **An fp16 PhoWhisper**: only fp32 and int8 ONNX files exist.

## Models and data

| | Source | License |
|---|---|---|
| whisper-base, whisper-small | OpenAI's weights, converted to ONNX by [onnx-community](https://huggingface.co/onnx-community) | MIT (OpenAI Whisper) |
| PhoWhisper-small | [vinai/PhoWhisper-small](https://huggingface.co/vinai/PhoWhisper-small), fine-tuned from whisper-small on 844 hours of Vietnamese; ONNX by [huuquyet](https://huggingface.co/huuquyet/PhoWhisper-small) | BSD-3-Clause |
| FLEURS (evaluation) | [google/fleurs](https://huggingface.co/datasets/google/fleurs), Vietnamese test set | CC-BY-4.0 |

The encoder bench uses OpenAI's checkpoints to time the architectures: the same architecture runs equally fast whatever its weights.

## License

Apache-2.0. The models and data have their own licenses (above).
