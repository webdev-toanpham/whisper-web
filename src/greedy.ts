// Greedy decoding: the most likely token at each step, from Whisper's prompt
// (<|startoftranscript|> <|vi|> <|transcribe|> <|notimestamps|>) to <|endoftext|>.
//
// As Hugging Face's generate() does for Whisper: the generation config's suppress_tokens
// never come out, and its begin_suppress_tokens (a space, <|endoftext|>) not first. Other
// special tokens (timestamps, languages, tasks) are not text either, so they are left out
// too. A run of the same few tokens, over and over, ends the text: Whisper can loop.

export interface GreedyOptions {
  /** The decoder's prompt. */
  prompt: number[];
  /** <|endoftext|>. */
  eot: number;
  /** Logits' length. */
  vocab: number;
  /** Tokens written at most, after the prompt. */
  maxTokens: number;
  /** Never written. */
  suppress?: readonly number[];
  /** Not written first. */
  beginSuppress?: readonly number[];
  /** Ids from here on are special (all but `eot` are left out). */
  firstSpecial?: number;
}

/**
 * Runs the decoder: `step(ids, first)` takes the prompt (first) or the last token, and gives
 * the logits of the last position. Returns the tokens written, without the prompt or
 * <|endoftext|>.
 */
export async function greedy(step: (ids: number[], first: boolean) => Promise<Float32Array>, o: GreedyOptions): Promise<number[]> {
  const banned = new Uint8Array(o.vocab);
  for (const t of o.suppress ?? []) if (t < o.vocab) banned[t] = 1;
  if (o.firstSpecial !== undefined) for (let t = o.firstSpecial; t < o.vocab; t++) if (t !== o.eot) banned[t] = 1;
  const bannedFirst = banned.slice();
  for (const t of o.beginSuppress ?? []) if (t < o.vocab) bannedFirst[t] = 1;

  const out: number[] = [];
  let logits = await step(o.prompt, true);
  while (out.length < o.maxTokens) {
    const ban = out.length ? banned : bannedFirst;
    let best = -1;
    let max = -Infinity;
    for (let t = 0; t < o.vocab; t++) {
      if (!ban[t] && logits[t] > max) {
        max = logits[t];
        best = t;
      }
    }
    if (best < 0 || best === o.eot) break;
    out.push(best);
    const loop = looping(out);
    if (loop) {
      out.length -= loop;
      break;
    }
    if (out.length >= o.maxTokens) break;
    logits = await step([best], false);
  }
  return out;
}

/**
 * How many tokens to drop if `t` ends in a loop: the same period of 1–16 tokens four
 * times in a row, over at least 16 tokens (keeping one).
 */
export function looping(t: readonly number[]): number {
  const n = t.length;
  for (let p = 1; p <= 16; p++) {
    const reps = Math.max(4, Math.ceil(16 / p));
    if (n < p * reps) continue;
    let ok = true;
    for (let i = n - p * (reps - 1); i < n && ok; i++) ok = t[i] === t[i - p];
    if (ok) return p * (reps - 1);
  }
  return 0;
}
