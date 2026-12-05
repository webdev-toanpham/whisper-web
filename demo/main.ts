// The demo: load a model, then transcribe a file or a recording, segment by segment.
import { Whisper, decodeAudio, type ModelName, type Segment } from '../dist/index.js';

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
const status = $<HTMLDivElement>('status');
const list = $<HTMLOListElement>('segments');
const progress = $<HTMLProgressElement>('progress');
const fileInput = $<HTMLInputElement>('file');
const record = $<HTMLButtonElement>('record');
let whisper: Whisper | null = null;

const time = (s: number) => `${Math.floor(s / 60)}:${(s % 60).toFixed(1).padStart(4, '0')}`;
const enable = (on: boolean) => {
  fileInput.disabled = !on;
  record.disabled = !on;
  fileInput.parentElement!.setAttribute('aria-disabled', String(!on));
};

$<HTMLButtonElement>('load').onclick = async () => {
  const model = $<HTMLSelectElement>('model').value as ModelName;
  enable(false);
  whisper?.dispose();
  progress.hidden = false;
  status.textContent = 'Đang tải model…';
  const t0 = performance.now();
  try {
    whisper = await Whisper.load({
      model,
      onProgress: (loaded, total) => {
        progress.value = loaded / total;
        status.textContent = `Đang tải model: ${(loaded / 1e6).toFixed(0)} / ${(total / 1e6).toFixed(0)} MB`;
      },
    });
    status.textContent = `Sẵn sàng (${((performance.now() - t0) / 1000).toFixed(1)} s): ${whisper.threads} luồng, ${whisper.relaxedSimd ? 'relaxed SIMD' : 'SIMD'}, ${Math.round(whisper.bytes / 1e6)} MB bộ nhớ.`;
    enable(true);
  } catch (err) {
    status.textContent = `Lỗi: ${err instanceof Error ? err.message : err}`;
  } finally {
    progress.hidden = true;
  }
};

async function transcribe(audio: Float32Array) {
  if (!whisper) return;
  enable(false);
  list.replaceChildren();
  status.textContent = `Đang nhận dạng ${time(audio.length / 16000)} âm thanh…`;
  const add = (s: Segment) => {
    const li = document.createElement('li');
    const t = document.createElement('time');
    t.textContent = `${time(s.start)}–${time(s.end)}`;
    const span = document.createElement('span');
    span.textContent = s.text;
    li.append(t, span);
    list.append(li);
  };
  try {
    const { segments, stats } = await whisper.transcribe(audio, { onSegment: add });
    if (!segments.length) status.textContent = 'Không nghe thấy tiếng nói.';
    else status.textContent = `Xong: ${time(stats.audioMs / 1000)} âm thanh trong ${(stats.totalMs / 1000).toFixed(1)} s (nhanh gấp ${(stats.audioMs / stats.totalMs).toFixed(1)} lần thời gian thực).`;
  } catch (err) {
    status.textContent = `Lỗi: ${err instanceof Error ? err.message : err}`;
  } finally {
    enable(true);
  }
}

fileInput.onchange = async () => {
  const file = fileInput.files?.[0];
  fileInput.value = '';
  if (!file) return;
  status.textContent = 'Đang đọc file…';
  try {
    await transcribe(await decodeAudio(file));
  } catch (err) {
    status.textContent = `Không đọc được file: ${err instanceof Error ? err.message : err}`;
  }
};

let recorder: MediaRecorder | null = null;
record.onclick = async () => {
  if (recorder) return recorder.stop();
  try {
    const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    const chunks: Blob[] = [];
    recorder = new MediaRecorder(stream);
    recorder.ondataavailable = (e) => chunks.push(e.data);
    recorder.onstop = async () => {
      stream.getTracks().forEach((t) => t.stop());
      recorder = null;
      record.textContent = 'Ghi âm';
      await transcribe(await decodeAudio(new Blob(chunks, { type: chunks[0]?.type })));
    };
    recorder.start();
    record.textContent = 'Dừng';
    fileInput.disabled = true;
    status.textContent = 'Đang ghi âm… bấm Dừng khi nói xong.';
  } catch (err) {
    status.textContent = `Không ghi âm được: ${err instanceof Error ? err.message : err}`;
  }
};
