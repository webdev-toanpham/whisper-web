// `npm run eval-data [n]`: the first n (20) recordings of FLEURS's Vietnamese test set
// (Google, CC-BY-4.0: https://huggingface.co/datasets/google/fleurs), with their
// transcriptions, in bench/public/eval/ for the transcription bench. Not committed.
//
// Only the start of the archive is downloaded: it is read as it streams in, and the
// download stops after n recordings.

import { mkdirSync, writeFileSync } from 'node:fs';
import { createGunzip } from 'node:zlib';

const BASE = 'https://huggingface.co/datasets/google/fleurs/resolve/70bb2e84b976b7e960aa89f1c648e09c59f894dd/data/vi_vn';
const OUT = new URL('../bench/public/eval/', import.meta.url);
const n = Number(process.argv[2] ?? 20);

const tsv = await (await fetch(`${BASE}/test.tsv`)).text();
/** file name → transcription as written */
const texts = new Map(tsv.split('\n').filter(Boolean).map((line) => line.split('\t')).map((c) => [c[1], c[2]]));

mkdirSync(OUT, { recursive: true });
const res = await fetch(`${BASE}/audio/test.tar.gz`);
if (!res.ok) throw new Error(`HTTP ${res.status}`);
const abort = new AbortController();
const gunzip = createGunzip();
const clips = [];

// A tar stream: 512-byte headers, each followed by its file padded to 512 bytes.
let buf = Buffer.alloc(0);
let file = null; // { name, size, padded }
const done = new Promise((resolve, reject) => {
  gunzip.on('data', (chunk) => {
    buf = Buffer.concat([buf, chunk]);
    for (;;) {
      if (!file) {
        if (buf.length < 512) return;
        const header = buf.subarray(0, 512);
        buf = buf.subarray(512);
        if (header.every((b) => b === 0)) continue;
        const name = header.subarray(0, 100).toString().replace(/\0.*$/s, '');
        const size = parseInt(header.subarray(124, 136).toString().replace(/\0.*$/s, '').trim() || '0', 8);
        file = { name, size, padded: Math.ceil(size / 512) * 512 };
      }
      if (buf.length < file.padded) return;
      const body = buf.subarray(0, file.size);
      buf = buf.subarray(file.padded);
      const base = file.name.split('/').pop();
      if (base.endsWith('.wav') && texts.has(base) && clips.length < n) {
        writeFileSync(new URL(base, OUT), body);
        clips.push({ file: `eval/${base}`, text: texts.get(base) });
        process.stdout.write(`\r${clips.length} / ${n}`);
      }
      file = null;
      if (clips.length >= n) {
        abort.abort();
        gunzip.destroy();
        return resolve();
      }
    }
  });
  gunzip.on('error', reject);
  gunzip.on('end', resolve);
});

const reader = res.body.getReader();
abort.signal.addEventListener('abort', () => reader.cancel().catch(() => {}));
(async () => {
  try {
    for (;;) {
      const { done: end, value } = await reader.read();
      if (end || abort.signal.aborted) break;
      gunzip.write(value);
    }
    gunzip.end();
  } catch {
    // cancelled
  }
})();
await done;
writeFileSync(new URL('eval.json', OUT), JSON.stringify(clips, null, 1) + '\n');
console.log(`\n${clips.length} recordings in bench/public/eval/`);
