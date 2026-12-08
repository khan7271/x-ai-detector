// Self-contained BPE tokenizer for the Ettin 68M detector.
// Faithful re-implementation of docs/model/ettin-68m/tokenizer.json:
//   normalizer: NFKC -> strip invisible chars -> collapse whitespace -> trim -> NFC
//   pre-tokenizer: ByteLevel with the GPT-2 regex, add_prefix_space=false
//   model: BPE (vocab + merges from tokenizer.json)
//   post-processor: [CLS] ... [SEP]  (50281 / 50282)
// No external tokenizer library needed - only fetch() for tokenizer.json.

const GPT2_PATTERN = /'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+/gu;
const INVISIBLE = new Set([0x00ad, 0x180e, 0x200b, 0x200c, 0x200d, 0x200e, 0x200f, 0x202a, 0x202b, 0x202c, 0x202d, 0x202e, 0x2060, 0x2061, 0x2062, 0x2063, 0x2064, 0x2066, 0x2067, 0x2068, 0x2069, 0xfeff]);
const WS = new Set([0x09, 0x0a, 0x0b, 0x0c, 0x0d, 0x20, 0x85, 0xa0, 0x1680, 0x2000, 0x2001, 0x2002, 0x2003, 0x2004, 0x2005, 0x2006, 0x2007, 0x2008, 0x2009, 0x200a, 0x2028, 0x2029, 0x202f, 0x205f, 0x3000]);
const CLS_ID = 50281;
const SEP_ID = 50282;

function bytesToUnicode() {
  const bs = [];
  for (let i = 33; i <= 126; i++) bs.push(i);
  for (let i = 161; i <= 172; i++) bs.push(i);
  for (let i = 174; i <= 255; i++) bs.push(i);
  const cs = bs.slice();
  let n = 0;
  for (let b = 0; b < 256; b++) {
    if (!bs.includes(b)) {
      bs.push(b);
      cs.push(256 + n);
      n++;
    }
  }
  const map = new Map();
  bs.forEach((b, i) => map.set(b, String.fromCodePoint(cs[i])));
  return map;
}

function escapeRegExp(s) {
  return s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

function createTokenizer(tokenizerJson) {
  const vocab = new Map(Object.entries(tokenizerJson.model.vocab));
  const merges = new Map();
  tokenizerJson.model.merges.forEach(([a, b], i) => merges.set(a + "\0" + b, i));
  const added = new Map();
  for (const t of tokenizerJson.added_tokens) added.set(t.content, t.id);
  const addedSorted = [...added.keys()].sort((a, b) => b.length - a.length);
  const addedRe = addedSorted.length
    ? new RegExp(addedSorted.map(escapeRegExp).join("|"), "g")
    : null;
  const byteMap = bytesToUnicode();
  const encoder = new TextEncoder();

  function normalize(text) {
    let s = text.normalize("NFKC");
    s = [...s].filter((ch) => !INVISIBLE.has(ch.codePointAt(0))).join("");
    let out = "";
    let inWs = false;
    for (const ch of s) {
      if (WS.has(ch.codePointAt(0))) {
        if (!inWs) { out += " "; inWs = true; }
      } else { out += ch; inWs = false; }
    }
    s = out.trim();
    return s.normalize("NFC");
  }

  function bpe(word) {
    // word: string of byte-level unicode chars
    let symbols = [...word];
    if (symbols.length === 1) return symbols;
    while (true) {
      let bestRank = Infinity;
      let bestIdx = -1;
      for (let i = 0; i < symbols.length - 1; i++) {
        const rank = merges.get(symbols[i] + "\0" + symbols[i + 1]);
        if (rank !== undefined && rank < bestRank) {
          bestRank = rank;
          bestIdx = i;
        }
      }
      if (bestIdx === -1) break;
      const merged = symbols[bestIdx] + symbols[bestIdx + 1];
      symbols.splice(bestIdx, 2, merged);
      if (symbols.length === 1) break;
    }
    return symbols;
  }

  function encodeSegment(segment) {
    const ids = [];
    const normalized = normalize(segment);
    if (!normalized) return ids;
    const words = normalized.match(GPT2_PATTERN) || [];
    for (const word of words) {
      const bytes = encoder.encode(word);
      let chars = "";
      for (const b of bytes) chars += byteMap.get(b);
      for (const sym of bpe(chars)) {
        const id = vocab.get(sym);
        if (id === undefined) throw new Error("Token not in vocab: " + JSON.stringify(sym));
        ids.push(id);
      }
    }
    return ids;
  }

  function encode(text, maxLength = 512) {
    // Split on added tokens first (they are matched literally, longest first).
    let parts = [text];
    if (addedRe) {
      parts = [];
      let last = 0;
      for (const m of text.matchAll(addedRe)) {
        if (m.index > last) parts.push(text.slice(last, m.index));
        parts.push(m[0]);
        last = m.index + m[0].length;
      }
      if (last < text.length) parts.push(text.slice(last));
    }
    let ids = [];
    for (const part of parts) {
      if (added.has(part)) {
        ids.push(added.get(part));
      } else {
        ids.push(...encodeSegment(part));
      }
    }
    // Truncate to fit [CLS] + tokens + [SEP] within maxLength.
    if (ids.length > maxLength - 2) ids = ids.slice(0, maxLength - 2);
    const inputIds = [CLS_ID, ...ids, SEP_ID];
    return {
      input_ids: inputIds,
      attention_mask: new Array(inputIds.length).fill(1),
    };
  }

  return { encode };
}

async function loadEttinTokenizer(url) {
  const res = await fetch(url);
  if (!res.ok) throw new Error("tokenizer.json fetch failed: HTTP " + res.status);
  const json = await res.json();
  return createTokenizer(json);
}
