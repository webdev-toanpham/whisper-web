// How far a transcript is from the reference: character and word error rates (CER, WER),
// after both are normalized: lowercase, no punctuation, single spaces, and Vietnamese tone
// marks placed one way (hóa, thúy rather than hoá, thuý: both spellings are in use).

const TONE = '[̣̀́̃̉]';
// Syllable-final "oa", "oe", "uy" (not "quy") with the tone on the second vowel: moved to the first.
const NEW_STYLE = new RegExp(`(?<![qQ])([oOuU])([aAeEyY])(${TONE})(?!\\p{L})`, 'gu');

export function normalize(s: string): string {
  return s
    .toLowerCase()
    .normalize('NFD')
    .replace(NEW_STYLE, (m, v1: string, v2: string, tone: string) => (v1.toLowerCase() === 'u' && v2.toLowerCase() !== 'y') || (v1.toLowerCase() === 'o' && v2.toLowerCase() === 'y') ? m : v1 + tone + v2)
    .normalize('NFC')
    .replace(/[\p{P}\p{S}]/gu, ' ')
    .replace(/\s+/g, ' ')
    .trim();
}

/** Levenshtein distance between two sequences. */
export function editDistance<T>(a: readonly T[], b: readonly T[]): number {
  let prev = Array.from({ length: b.length + 1 }, (_, j) => j);
  for (let i = 1; i <= a.length; i++) {
    const cur = [i];
    for (let j = 1; j <= b.length; j++) cur[j] = Math.min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (a[i - 1] === b[j - 1] ? 0 : 1));
    prev = cur;
  }
  return prev[b.length];
}

/** Errors and reference length, in characters and words, to sum over a test set. */
export interface Errors {
  chars: number;
  charErrors: number;
  words: number;
  wordErrors: number;
}

export function errors(reference: string, hypothesis: string): Errors {
  const ref = normalize(reference);
  const hyp = normalize(hypothesis);
  const rw = ref ? ref.split(' ') : [];
  const hw = hyp ? hyp.split(' ') : [];
  return { chars: [...ref].length, charErrors: editDistance([...ref], [...hyp]), words: rw.length, wordErrors: editDistance(rw, hw) };
}

export function sum(all: Errors[]): Errors {
  return all.reduce((s, e) => ({ chars: s.chars + e.chars, charErrors: s.charErrors + e.charErrors, words: s.words + e.words, wordErrors: s.wordErrors + e.wordErrors }), { chars: 0, charErrors: 0, words: 0, wordErrors: 0 });
}
