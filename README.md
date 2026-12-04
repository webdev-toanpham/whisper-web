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

- **Plans.** "Plan: computer" and "Plan: phone" queue a set of runs.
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

_To come._

## Models

| | Source | License |
|---|---|---|
| whisper-base, whisper-small | OpenAI's weights, converted to ONNX by [onnx-community](https://huggingface.co/onnx-community) | MIT (OpenAI Whisper) |
| PhoWhisper-small | [vinai/PhoWhisper-small](https://huggingface.co/vinai/PhoWhisper-small), fine-tuned from whisper-small on 844 hours of Vietnamese; ONNX by [huuquyet](https://huggingface.co/huuquyet/PhoWhisper-small) | BSD-3-Clause |

The bench uses OpenAI's checkpoints to time the architectures: the same architecture runs equally fast whatever its weights.

## License

Apache-2.0. The models have their own licenses (above).
