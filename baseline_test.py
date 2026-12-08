"""Baseline test: Deckard618/textdet ettin-68m ONNX detector on X-style posts.
Labels: 0 = human, 1 = AI. Output P(AI) after softmax.
"""
import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

BASE = "/home/hatch/.cache/huggingface/hub/models--Deckard618--textdet/snapshots/8b677e1bd3bc6421ae710352cda13ca65502147b/ettin-68m"
tok = Tokenizer.from_file(f"{BASE}/tokenizer.json")
tok.enable_padding(length=512)
sess = ort.InferenceSession(f"{BASE}/model.onnx", providers=["CPUExecutionProvider"])

SAMPLES = [
    # (true label, text) — human-style crypto CT posts
    ("human", "gm everyone. btc holding 97k, alts still sleeping. not selling anything, just farming airdrops and waiting lol"),
    ("human", "just got rugged again lmao. third time this month. maybe i should actually read the contract before aping"),
    ("human", "binance agent id hackathon deadline dec 9, still building. no sleep till submission"),
    ("human", "who else thinks ETH is going to 5k before year end or am i coping"),
    ("human", "sold my bags too early again. every single time. pain"),
    # AI-style polished posts
    ("ai", "Bitcoin's recent price action demonstrates remarkable resilience amid macroeconomic uncertainty, with institutional inflows continuing to support the bullish thesis for Q1."),
    ("ai", "Here are 5 key reasons why Ethereum remains the dominant smart contract platform: 1. Network effects 2. Developer activity 3. Security 4. Liquidity 5. Ecosystem growth."),
    ("ai", "The intersection of AI and blockchain represents a paradigm shift in how we think about decentralized intelligence and autonomous agents."),
    ("ai", "In today's rapidly evolving crypto landscape, understanding tokenomics is essential for making informed investment decisions."),
    ("ai", "Exciting news! Our team is thrilled to announce the launch of our new DeFi protocol, designed to revolutionize yield farming and maximize returns for our community."),
]

def predict(text):
    enc = tok.encode(text)
    ids = np.array([enc.ids], dtype=np.int64)
    mask = np.array([enc.attention_mask], dtype=np.int64)
    # model may expect token_type_ids too; feed what it asks for
    feeds = {i.name: v for i, v in zip(sess.get_inputs(), [ids, mask])}
    # safer: map by input name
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

correct = 0
for label, text in SAMPLES:
    p_ai = predict(text)
    verdict = "AI" if p_ai >= 0.5 else "HUMAN"
    ok = (verdict.lower() == label)
    correct += ok
    print(f"[{'OK ' if ok else 'MISS'}] true={label:5s} P(AI)={p_ai:.3f} -> {verdict} | {text[:80]}")

print(f"\nAccuracy: {correct}/{len(SAMPLES)} = {correct/len(SAMPLES):.0%}")
