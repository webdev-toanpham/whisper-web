# whisper-web

Whisper speech recognition in the browser, Vietnamese first ([PhoWhisper](https://huggingface.co/vinai/PhoWhisper-small)): the audio never leaves the device, and no server is needed.

**Status: work in progress.** There is no library API yet. This repository holds the first step: measuring what Whisper's encoder costs on computers and phones, to pick the models and backends the library will use.

## Why the encoder first

Whisper reads audio in 30-second windows. For each window, the encoder runs once over 1500 positions, which is large batched matrix products. Then the decoder writes the text one token at a time, attending to the encoder's output.

For a full window, the encoder is most of the arithmetic, before even counting the decoder's per-token overhead:

| Model | Encoder, one window | Decoder, ~150 tokens |
|---|---|---|
| base | ~48 GMAC | ~7 GMAC |
| small | ~190 GMAC | ~21 GMAC |
| large-v3-turbo | ~1150 GMAC | ~24 GMAC |

So the encoder decides which models a device can run, and whether WebGPU is worth it.

## The bench

`bench/` is a page that runs one 30-second window through the encoder on ONNX Runtime Web. It tries:

- **WebAssembly** with 1–6 threads;
- **WebGPU**, both ORT's WebGPU EP and its older JSEP one;
- **each kind of weights**: fp32, fp16, int8, q4.

```sh
npm install
npm run sample   # macOS: a Vietnamese recording for input (bench/public/sample.wav, not committed)
npm run bench    # http://localhost:5173/, cross-origin isolated
```

- **Plans.** "Plan: computer" and "Plan: phone" queue a set of runs, as do `?plan=computer` and `?plan=phone`. The phone plan runs WebAssembly only (see the iPhone results for why). `?run=whisper-small/fp16/webgpu/2` queues one run: model, weights, backend, threads. Repeat `?run=` to queue more.
- **Fresh page per run.** Each run loads the page afresh, so no earlier session is still in memory.
- **Saved results.** Results are kept in localStorage, so a run that crashes the page (out of memory) shows as crashed. "Copy JSON" copies them.
- **Model files.** They come from Hugging Face, pinned to a revision and checked against their SHA-256, then kept in the Cache API.

To test on a phone, the page must be served over HTTPS for WebAssembly threads. For example, use a Cloudflare quick tunnel: `cloudflared tunnel --url http://localhost:5173`.

What the columns mean:

- **load**: reading the file from the cache and creating the session, or only creating it, after a download.
- **1st run**: the first window, which includes compiling WebGPU shaders.
- **run**: the median of the next runs.
- **SNR**: the encoder's output compared with the fp32 weights' output on WebAssembly, on the same input.

## Results

Seconds for one 30-second window (median of 3 runs, after a first run). SNR is in dB, against fp32 on WebAssembly. Input: 21 s of Vietnamese speech.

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

What this says:

- **WebGPU is 25–30× faster** than the best on 4 WebAssembly threads. With fp16 weights, whisper-small takes 0.17 s for a 30-second window.
- **Quantized encoders lose a lot.** int8 and q4 keep only 15–18 dB of SNR. fp16 keeps 32 dB on WebGPU, which computes in fp16, and 63–67 dB on WebAssembly, which computes in fp32. Whether 16 dB hurts the transcripts is still to be measured. Until then, the encoder stays fp16 or fp32, and quantization is for the decoder.
- **ONNX Runtime's WebAssembly reaches about 12 GMAC/s on one thread in Chrome** (base fp32: 4.05 s), and 9 a thread with 4. In our tests, a hand-written WebAssembly SIMD GEMM reaches about 30 GMAC/s a thread in the same Chrome. Own kernels could make the CPU path 2–3× faster, for devices without a usable GPU.
- **ORT's older WebGPU EP (JSEP) gives wrong fp16 results** (SNR 4–12 dB) and is slower. Use `onnxruntime-web/webgpu`.
- **The log-mel takes 75 ms** a window in JavaScript.
- **PhoWhisper-small runs as fast as whisper-small**, as it should.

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

- **whisper-small runs on the iPhone's GPU**: 0.99 s for a 30-second window with fp16 weights. On the CPU, the int8 encoder takes 6.4 s on 2 threads, more than 6× as long.
- **fp16 is the right choice for WebGPU.** It is twice as fast as fp32. q4 is slower than fp16, because unpacking the weights costs more than reading them saves, and it loses accuracy.
- **4 threads are no faster than 2**: the A15 has two fast cores.
- **On one thread, Safari runs ONNX Runtime's WebAssembly faster than Chrome on the M4** (base int8: 2.65 s against 4.07 s).
- **Safari keeps WebGPU memory across page reloads.** In one tab, after a few WebGPU sessions, the next one crashed the page or lost its GPU device. Each of them alone, in a new tab, worked. So a page should create one WebGPU session and keep it. On an iPhone, run WebGPU configurations in a new tab each, with `?run=` (below).

## Next

- **Encoder:** fp16 on WebGPU (`onnxruntime-web/webgpu`) where there is a GPU. Otherwise, WebAssembly: base on phones, small on computers. Own kernels could make the WebAssembly path faster.
- **Decoder and end-to-end transcription** with PhoWhisper-small:
  - check whether the fp16 encoder (32 dB) or a quantized one (16 dB) changes the transcripts;
  - measure the decoder's tokens per second on the CPU and on WebGPU.

## Models

| | Source | License |
|---|---|---|
| whisper-base, whisper-small | OpenAI's weights, converted to ONNX by [onnx-community](https://huggingface.co/onnx-community) | MIT (OpenAI Whisper) |
| PhoWhisper-small | [vinai/PhoWhisper-small](https://huggingface.co/vinai/PhoWhisper-small), fine-tuned from whisper-small on 844 hours of Vietnamese; ONNX by [huuquyet](https://huggingface.co/huuquyet/PhoWhisper-small) | BSD-3-Clause |

The bench uses OpenAI's checkpoints to time the architectures: the same architecture runs equally fast whatever its weights.

## License

Apache-2.0. The models have their own licenses (above).
