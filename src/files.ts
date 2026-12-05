// Model files from Hugging Face, pinned to a revision and checked (SHA-256 for LFS files, git's
// blob hash for the others), kept in the Cache API so that a page downloads them once.

export interface HubFile {
  path: string;
  size: number;
  /** LFS files. */
  sha256?: string;
  /** Other files: git's blob hash (SHA-1 of "blob <size>\0" + the bytes). */
  gitSha1?: string;
}

export interface HubRepo {
  repo: string;
  revision: string;
}

export const fileUrl = (r: HubRepo, f: HubFile) => `https://huggingface.co/${r.repo}/resolve/${r.revision}/${f.path}`;

const hex = (b: ArrayBuffer) => Array.from(new Uint8Array(b), (x) => x.toString(16).padStart(2, '0')).join('');

async function check(f: HubFile, bytes: Uint8Array): Promise<void> {
  if (f.sha256) {
    if (hex(await crypto.subtle.digest('SHA-256', bytes as Uint8Array<ArrayBuffer>)) !== f.sha256) throw new Error(`${f.path}: SHA-256 mismatch`);
  } else if (f.gitSha1) {
    const head = new TextEncoder().encode(`blob ${bytes.length}\0`);
    const all = new Uint8Array(head.length + bytes.length);
    all.set(head);
    all.set(bytes, head.length);
    if (hex(await crypto.subtle.digest('SHA-1', all)) !== f.gitSha1) throw new Error(`${f.path}: git hash mismatch`);
  }
}

export interface FetchOptions {
  /** Cache API bucket, or false for none. */
  cache?: string | false;
  /** Bytes received so far, as they come. */
  progress?: (received: number) => void;
}

/** A file's bytes: from the cache if there, else downloaded, checked and cached. */
export async function fetchFile(repo: HubRepo, f: HubFile, options: FetchOptions = {}): Promise<Uint8Array> {
  const url = fileUrl(repo, f);
  let cache: Cache | null = null;
  if (options.cache !== false && typeof caches !== 'undefined') {
    try {
      cache = await caches.open(options.cache ?? 'whisper-web');
      const hit = await cache.match(url);
      if (hit) {
        const bytes = new Uint8Array(await hit.arrayBuffer());
        if (bytes.length === f.size) {
          options.progress?.(f.size);
          return bytes;
        }
      }
    } catch {
      cache = null;
    }
  }
  const res = await fetch(url);
  if (!res.ok || !res.body) throw new Error(`${url}: HTTP ${res.status}`);
  const bytes = new Uint8Array(f.size);
  const reader = res.body.getReader();
  let got = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    if (got + value.length > f.size) throw new Error(`${f.path}: larger than expected`);
    bytes.set(value, got);
    got += value.length;
    options.progress?.(got);
  }
  if (got !== f.size) throw new Error(`${f.path}: ${got} bytes, expected ${f.size}`);
  await check(f, bytes);
  try {
    await cache?.put(url, new Response(bytes as Uint8Array<ArrayBuffer>));
  } catch {
    // full or unavailable: next time it downloads again
  }
  return bytes;
}
