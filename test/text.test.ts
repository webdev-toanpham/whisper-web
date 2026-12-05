import { describe, expect, it } from 'vitest';
import { greedy, looping } from '../src/greedy';
import { fromHalf, toHalf } from '../src/half';
import { errors, normalize } from '../bench/score';
import { Tokenizer } from '../src/tokenizer';

/** GPT-2's byte → printable character mapping, for building a vocabulary. */
function byteChar(b: number): string {
  const printable = (x: number) => (x >= 0x21 && x <= 0x7e) || (x >= 0xa1 && x <= 0xac) || (x >= 0xae && x <= 0xff);
  if (printable(b)) return String.fromCharCode(b);
  let n = 0;
  for (let x = 0; x < b; x++) if (!printable(x)) n++;
  return String.fromCharCode(256 + n);
}
const bpe = (s: string) => Array.from(new TextEncoder().encode(s), byteChar).join('');

describe('Tokenizer', () => {
  const tokens = [' xin', ' chào', ',', ' Việt', ' Nam', '!'];
  const vocab = Object.fromEntries(tokens.map((t, i) => [bpe(t), i]));
  vocab['<|endoftext|>'] = tokens.length;
  const tok = new Tokenizer(vocab, { '<|startoftranscript|>': tokens.length + 1, '<|vi|>': tokens.length + 2 });

  it('decodes bytes back to UTF-8 text', () => {
    expect(tok.decode([0, 1, 2, 3, 4, 5])).toBe(' xin chào, Việt Nam!');
  });

  it('leaves special tokens out and finds them by name', () => {
    expect(tok.id('<|vi|>')).toBe(tokens.length + 2);
    expect(tok.decode([tok.id('<|startoftranscript|>'), 0, tok.id('<|endoftext|>')])).toBe(' xin');
    expect(() => tok.id('<|nope|>')).toThrow();
  });

  it('decodes a character split across tokens', () => {
    const bytes = Array.from(new TextEncoder().encode('ệ'), byteChar);
    const t = new Tokenizer({ [bytes[0]]: 0, [bytes.slice(1).join('')]: 1, '<|endoftext|>': 2 });
    expect(t.decode([0, 1])).toBe('ệ');
  });
});

describe('greedy', () => {
  const V = 10;
  const EOT = 9;
  /** Logits favouring `order` in turn: one token per step. */
  const scripted = (order: number[][]) => {
    let i = 0;
    return async () => {
      const l = new Float32Array(V);
      (order[Math.min(i++, order.length - 1)] ?? []).forEach((t, rank) => (l[t] = 10 - rank));
      return l;
    };
  };

  it('takes the best token until <|endoftext|>', async () => {
    const out = await greedy(scripted([[3], [4], [EOT]]), { prompt: [7], eot: EOT, vocab: V, maxTokens: 10 });
    expect(out).toEqual([3, 4]);
  });

  it('suppresses tokens, and others only first', async () => {
    const out = await greedy(scripted([[2, 5, 6], [2, 6], [EOT]]), { prompt: [7], eot: EOT, vocab: V, maxTokens: 10, suppress: [5], beginSuppress: [2] });
    expect(out).toEqual([6, 2]);
  });

  it('leaves out special tokens other than <|endoftext|>', async () => {
    const out = await greedy(scripted([[8, 1], [EOT]]), { prompt: [7], eot: EOT, vocab: V, maxTokens: 10, firstSpecial: 8 });
    expect(out).toEqual([1]);
  });

  it('stops at maxTokens', async () => {
    const out = await greedy(scripted([[1], [2], [3], [4]]), { prompt: [7], eot: EOT, vocab: V, maxTokens: 3 });
    expect(out).toEqual([1, 2, 3]);
  });

  it('passes the prompt first, then one token at a time', async () => {
    const calls: [number[], boolean][] = [];
    const step = scripted([[1], [2], [EOT]]);
    await greedy(async (ids, first) => (calls.push([ids, first]), step()), { prompt: [7, 8], eot: EOT, vocab: V, maxTokens: 10 });
    expect(calls).toEqual([[[7, 8], true], [[1], false], [[2], false]]);
  });

  it('ends a loop, keeping one round of it', () => {
    expect(looping([1, 2, 3])).toBe(0);
    expect(looping(Array(16).fill(5))).toBe(15);
    const loop = [9, ...Array(8).fill([1, 2]).flat()];
    expect(looping(loop)).toBe(14);
    expect(looping([1, 2, 1, 2, 1, 2, 1, 2])).toBe(0); // only 8 tokens
  });
});

describe('score', () => {
  it('normalizes case, punctuation, spaces and tone placement', () => {
    expect(normalize('  Văn hoá, sức KHOẺ!  Thuý  ')).toBe('văn hóa sức khỏe thúy');
    expect(normalize('Hoàng quý của')).toBe('hoàng quý của');
  });

  it('counts character and word errors', () => {
    expect(errors('xin chào', 'xin chao')).toEqual({ chars: 8, charErrors: 1, words: 2, wordErrors: 1 });
    expect(errors('Văn hoá.', 'văn hóa')).toEqual({ chars: 7, charErrors: 0, words: 2, wordErrors: 0 });
  });
});

describe('half', () => {
  it('round-trips float16 values and rounds others to nearest', () => {
    const x = Float32Array.of(0, 1, -2, 0.5, 65504, 1 / 3, 6e-8, -0, 1e6);
    const y = fromHalf(toHalf(x));
    expect(Array.from(y.slice(0, 5))).toEqual([0, 1, -2, 0.5, 65504]);
    expect(y[5]).toBeCloseTo(1 / 3, 3);
    expect(y[6]).toBeCloseTo(6e-8, 9);
    expect(y[8]).toBe(Infinity);
  });
});
