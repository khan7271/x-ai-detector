"""Score X profile posts with the baseline AI detector.

Usage:
  1. Put posts in posts.json: [{"text": "...", "url": "...", "date": "..."}, ...]
     (only profile posts — NO replies/comments)
  2. Run: .venv/bin/python check_profile.py [posts.json]
  3. Output: report printed + saved to report.md

Model: Deckard618/textdet ettin-68m (ONNX). P(AI) >= 0.7 -> AI,
P(AI) <= 0.3 -> HUMAN, in between -> MIX.
Short posts are less reliable — treat MIX as "mixed or unsure".
"""
import json
import sys

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

BASE = "/home/hatch/.cache/huggingface/hub/models--Deckard618--textdet/snapshots/8b677e1bd3bc6421ae710352cda13ca65502147b/ettin-68m"


def load():
    tok = Tokenizer.from_file(f"{BASE}/tokenizer.json")
    tok.enable_padding(length=512)
    sess = ort.InferenceSession(f"{BASE}/model.onnx", providers=["CPUExecutionProvider"])
    return tok, sess


def predict(tok, sess, text):
    enc = tok.encode(text)
    ids = np.array([enc.ids], dtype=np.int64)
    mask = np.array([enc.attention_mask], dtype=np.int64)
    inputs = {}
    for inp in sess.get_inputs():
        if "token_type" in inp.name:
            inputs[inp.name] = np.zeros_like(ids)
        elif "attention" in inp.name or "mask" in inp.name:
            inputs[inp.name] = mask
        else:
            inputs[inp.name] = ids
    logits = sess.run(None, inputs)[0][0]
    e = np.exp(logits - logits.max())
    p = e / e.sum()
    return float(p[1])


def verdict(p_ai):
    if p_ai >= 0.7:
        return "AI"
    if p_ai <= 0.3:
        return "HUMAN"
    return "MIX"


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "posts.json"
    with open(path) as f:
        posts = json.load(f)
    tok, sess = load()
    rows = []
    for i, post in enumerate(posts, 1):
        text = post["text"]
        p_ai = predict(tok, sess, text)
        rows.append({"n": i, "p_ai": p_ai, "verdict": verdict(p_ai),
                     "text": text, "url": post.get("url", ""),
                     "date": post.get("date", "")})
    n = len(rows)
    n_ai = sum(r["verdict"] == "AI" for r in rows)
    n_human = sum(r["verdict"] == "HUMAN" for r in rows)
    n_mix = sum(r["verdict"] == "MIX" for r in rows)
    avg_ai = sum(r["p_ai"] for r in rows) / n
    lines = [f"# X profile check — {n} posts (profile posts only, no replies)",
             "",
             f"AI: {n_ai}/{n} ({n_ai / n:.0%}) | MIX: {n_mix}/{n} ({n_mix / n:.0%}) | HUMAN: {n_human}/{n} ({n_human / n:.0%})",
             f"Overall AI score: {avg_ai:.0%} (average P(AI) across all posts)",
             "",
             "| # | Verdict | P(AI) | Post |",
             "|---|---------|-------|------|"]
    for r in rows:
        short = r["text"].replace("\n", " ")
        if len(short) > 120:
            short = short[:117] + "..."
        lines.append(f"| {r['n']} | {r['verdict']} | {r['p_ai']:.2f} | {short} |")
    lines += ["",
              "Note: baseline model (ettin-68m). P(AI) 0.30-0.70 is MIX — "
              "mixed or uncertain, not a firm call."]
    report = "\n".join(lines)
    print(report)
    with open("report.md", "w") as f:
        f.write(report + "\n")
    print("\nSaved to report.md")


if __name__ == "__main__":
    main()
