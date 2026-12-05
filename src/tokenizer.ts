// Whisper's tokens back to text: byte-level BPE (GPT-2's), so each token stands for some
// bytes of UTF-8, written in vocab.json with one printable character per byte. Only decoding
// is needed: the decoder's prompt is special tokens, looked up by name.

/** GPT-2's bytes_to_unicode, inverted: printable character → byte. */
function byteDecoder(): Map<string, number> {
  const bytes: number[] = [];
  for (let b = 0x21; b <= 0x7e; b++) bytes.push(b);
  for (let b = 0xa1; b <= 0xac; b++) bytes.push(b);
  for (let b = 0xae; b <= 0xff; b++) bytes.push(b);
  const chars = bytes.slice();
  let n = 0;
  for (let b = 0; b < 256; b++) {
    if (!bytes.includes(b)) {
      bytes.push(b);
      chars.push(256 + n++);
    }
  }
  return new Map(bytes.map((b, i) => [String.fromCharCode(chars[i]), b]));
}

export class Tokenizer {
  private readonly tokens: string[] = [];
  private readonly ids = new Map<string, number>();
  private readonly bytes = byteDecoder();
  /** The first special token (<|endoftext|>): ids from here on are not text. */
  readonly firstSpecial: number;

  /** From vocab.json and added_tokens.json (token → id). */
  constructor(vocab: Record<string, number>, added: Record<string, number> = {}) {
    for (const [t, id] of [...Object.entries(vocab), ...Object.entries(added)]) {
      this.tokens[id] = t;
      this.ids.set(t, id);
    }
    this.firstSpecial = this.id('<|endoftext|>');
  }

  /** The id of a token by name, such as '<|vi|>'. */
  id(token: string): number {
    const id = this.ids.get(token);
    if (id === undefined) throw new Error(`tokenizer: no token ${token}`);
    return id;
  }

  get size(): number {
    return this.tokens.length;
  }

  /** The text of `ids`, special tokens left out. */
  decode(ids: readonly number[]): string {
    const out: number[] = [];
    for (const id of ids) {
      if (id >= this.firstSpecial) continue;
      const t = this.tokens[id];
      if (t === undefined) continue;
      for (const c of t) {
        const b = this.bytes.get(c);
        if (b !== undefined) out.push(b);
      }
    }
    return new TextDecoder().decode(new Uint8Array(out));
  }
}
