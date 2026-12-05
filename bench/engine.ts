// Engine bench (engine.html): the library itself (Whisper, on our own kernels) on FLEURS's
// Vietnamese recordings, for each model and number of threads: how fast, how much memory, how
// accurate.
//
//   ?plan=computer|phone   queue a plan and run it      ?clear   forget the results first
//   ?run=phowhisper-base/2/10/1[/plain]   queue one run: model/threads/clips/window[/plain],
//        where window is seconds of silence after the audio (default 1) or "full" (30 s), and
//        "plain" keeps the plain kernels where relaxed SIMD is (repeat ?run= for more)

import { Whisper, type ModelName } from '../src/index';
import { errors, sum, type Errors } from '../src/score';
import { $, Bench, readWav, secs, type Failed } from './common';

interface Config {
  model: ModelName;
  threads: number;
  clips: number;
  /** 'full' (30 s), or the audio's length plus this many seconds. */
  window?: 'full' | number;
  /** false: the plain kernels even where relaxed SIMD is. */
  relaxed?: boolean;
}

interface Result extends Config {
  /** Threads it got (1 if the page is not cross-origin isolated), and whether relaxed SIMD. */
  ran?: number;
  simd?: string;
  mb?: number;
  loadMs?: number;
  encMs?: number;
  promptMs?: number;
  tokenMs?: number;
  rtf?: number;
  cer?: number;
  wer?: number;
  hyps?: string[];
}

const median = (x: number[]) => [...x].sort((a, b) => a - b)[x.length >> 1] ?? NaN;
const cfg = (model: ModelName, threads: number, clips: number, window: 'full' | number = 1): Config => ({ model, threads, clips, window });

const PLANS: Record<string, () => Config[]> = {
  computer: () => [1, 2, 4].flatMap((t) => [cfg('phowhisper-base', t, 20), cfg('phowhisper-small', t, 20)]),
  phone: () => [cfg('phowhisper-base', 1, 10), cfg('phowhisper-base', 2, 10), cfg('phowhisper-base', 3, 10), cfg('phowhisper-small', 2, 10)],
};

async function runOne(c: Config): Promise<Result> {
  const list = await fetch('./eval/eval.json');
  if (!list.ok || !(list.headers.get('content-type') ?? '').includes('json')) throw new Error('no recordings: npm run eval-data');
  const clips = ((await list.json()) as { file: string; text: string }[]).slice(0, c.clips);
  const t0 = performance.now();
  let shown = 0;
  const whisper = await Whisper.load({
    model: c.model,
    threads: c.threads,
    relaxedSimd: c.relaxed,
    onProgress: (loaded, total) => {
      if (loaded - shown > 32e6 || loaded === total) {
        bench.log(`  ${(loaded / 1e6).toFixed(0)} / ${(total / 1e6).toFixed(0)} MB`);
        shown = loaded;
      }
    },
  });
  const loadMs = Math.round(performance.now() - t0);
  bench.log(`  ready: ${whisper.threads} threads, ${whisper.relaxedSimd ? 'relaxed' : 'plain'} SIMD, ${Math.round(whisper.bytes / 1e6)} MB, ${loadMs} ms`);
  const enc: number[] = [];
  const prompt: number[] = [];
  const token: number[] = [];
  const errs: Errors[] = [];
  const hyps: string[] = [];
  let ms = 0;
  let audioMs = 0;
  try {
    for (const [i, clip] of clips.entries()) {
      const audio = readWav(await (await fetch(clip.file)).arrayBuffer());
      const { text, stats } = await whisper.transcribe(audio, { window: c.window });
      enc.push(stats.encoderMs);
      prompt.push(stats.promptMs);
      token.push(stats.tokenMs);
      if (i > 0 || clips.length === 1) {
        ms += stats.totalMs;
        audioMs += stats.audioMs;
      }
      const e = errors(clip.text, text);
      errs.push(e);
      hyps.push(text);
      bench.log(`  ${i + 1}. ${(stats.totalMs / 1000).toFixed(2)} s, ${stats.tokens} tokens, CER ${((100 * e.charErrors) / e.chars).toFixed(1)}%: ${text}`);
    }
  } finally {
    whisper.dispose();
  }
  const total = sum(errs);
  return {
    ...c,
    ran: whisper.threads,
    simd: whisper.relaxedSimd ? 'relaxed' : 'plain',
    mb: Math.round(whisper.bytes / 1e6),
    loadMs,
    encMs: Math.round(median(enc)),
    promptMs: Math.round(median(prompt)),
    tokenMs: Math.round(median(token) * 10) / 10,
    rtf: Math.round((ms / audioMs) * 1000) / 1000,
    cer: Math.round((1000 * total.charErrors) / total.chars) / 10,
    wer: Math.round((1000 * total.wordErrors) / total.words) / 10,
    hyps,
  };
}

const bench = new Bench<Config, Result>({
  key: 'whisper-web-engine',
  plans: PLANS,
  parseRun: (s) => {
    const [model, threads = '2', clips = '10', window = '1', simd = ''] = s.split('/');
    return { ...cfg(model as ModelName, Number(threads), Number(clips), window === 'full' ? 'full' : Number(window)), ...(simd === 'plain' ? { relaxed: false } : {}) };
  },
  run: runOne,
  row: (r: Result | Failed<Config>) => {
    const ok = r as Result;
    return [`${r.model} ${r.window === 'full' ? '30 s' : `+${r.window ?? 1} s`}${ok.simd ? ` ${ok.simd}` : ''}`, ok.ran !== undefined && ok.ran !== r.threads ? `${ok.ran} of ${r.threads}` : r.threads, ok.mb ?? '–', secs(ok.loadMs), secs(ok.encMs), ok.promptMs ?? '–', ok.tokenMs ?? '–', ok.rtf ?? '–', ok.cer ?? '–', ok.wer ?? '–', 'error' in r ? r.error : `${r.clips} clips`];
  },
});

const select = (id: string) => $<HTMLSelectElement>(id);
$<HTMLButtonElement>('one').onclick = () => bench.start([cfg(select('model').value as ModelName, Number(select('threads').value), Number($<HTMLInputElement>('clips').value) || 10)]);
$<HTMLButtonElement>('desktop').onclick = () => bench.start(PLANS.computer());
$<HTMLButtonElement>('phone').onclick = () => bench.start(PLANS.phone());
$<HTMLButtonElement>('stop').onclick = () => bench.stop();
$<HTMLButtonElement>('copy').onclick = () => void bench.copy();
$<HTMLButtonElement>('clear').onclick = () => bench.clear();

bench.main().catch((err) => bench.log(`error: ${err instanceof Error ? err.stack : err}`));
