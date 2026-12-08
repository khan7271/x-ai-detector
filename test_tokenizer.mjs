// Parity test: JS tokenizer vs Python `tokenizers` lib.
// Writes test_cases.json (texts) and js_ids.json (JS token ids).
import fs from "node:fs";

const code = fs.readFileSync("docs/tokenizer.js", "utf8");
const factory = new Function(code + "\nreturn { createTokenizer };");
const { createTokenizer } = factory();
const tokJson = JSON.parse(fs.readFileSync("docs/model/ettin-68m/tokenizer.json", "utf8"));
const tok = createTokenizer(tokJson);

const CASES = [
  "gm everyone. btc holding 97k, alts still sleeping. not selling anything, just farming airdrops and waiting lol",
  "just got rugged again lmao. third time this month. maybe i should actually read the contract before aping",
  "binance agent id hackathon deadline dec 9, still building. no sleep till submission",
  "who else thinks ETH is going to 5k before year end or am i coping",
  "sold my bags too early again. every single time. pain",
  "Bitcoin's recent price action demonstrates remarkable resilience amid macroeconomic uncertainty, with institutional inflows continuing to support the bullish thesis for Q1.",
  "Here are 5 key reasons why Ethereum remains the dominant smart contract platform: 1. Network effects 2. Developer activity 3. Security 4. Liquidity 5. Ecosystem growth.",
  "The intersection of AI and blockchain represents a paradigm shift in how we think about decentralized intelligence and autonomous agents.",
  "In today's rapidly evolving crypto landscape, understanding tokenomics is essential for making informed investment decisions.",
  "Exciting news! Our team is thrilled to announce the launch of our new DeFi protocol, designed to revolutionize yield farming and maximize returns for our community.",
  "Don't miss this! @elonmusk just posted about $BTC 🚀🚀 https://x.com/test/status/123 #Bitcoin #crypto 100% legit!!",
  "আমি আজকে ঢাকায় আছি, বিটকয়েনের দাম দেখে অবাক হলাম।",
  "tabs\tand\nnewlines   plus    many     spaces",
  "“curly quotes” and ‘single’ — em dash… don't can't won't it's",
  "[CLS] literal special tokens [SEP] [MASK] in the text",
  "",
  "   ",
  "a",
  "1234567890 $100 3.14 1,000,000 99% @user #tag",
  "LOOOOOOOOOL 😂😂😂 this is so funnyyyyyy!!!!! ?????",
  ("The quick brown fox jumps over the lazy dog. ".repeat(100)).trim(),
];

const out = CASES.map((text) => ({ text, ids: tok.encode(text).input_ids }));
fs.writeFileSync("js_ids.json", JSON.stringify(out, null, 1));
console.log("wrote js_ids.json with", out.length, "cases");
for (const o of out) console.log(o.ids.length, "tokens |", o.text.slice(0, 60));
