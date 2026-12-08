# X AI Detector

**Website: https://khan7271.github.io/x-ai-detector/** — paste one X post, get
AI / MIX / HUMAN with a percentage. Runs 100% in the browser, nothing is uploaded.

Check an X (Twitter) profile's posts and find out how much of the writing is
AI-generated, mixed, or human.

Give it a profile's last 40 posts (profile posts only, no replies) and it
reports, directly at the top:

```
AI: 40% | MIX: 30% | HUMAN: 30%
Overall AI score: 55%
```

Then a per-post table with each post's verdict and P(AI) score.

## How it works

- Baseline model: [Deckard618/textdet](https://huggingface.co/Deckard618/textdet)
  `ettin-68m` — a small ONNX text classifier (68M params), runs on CPU.
  The model file (~77 MB) downloads automatically from Hugging Face on
  first run; it is not stored in this repo.
- Verdicts: P(AI) >= 0.70 -> **AI**, P(AI) <= 0.30 -> **HUMAN**,
  in between -> **MIX** (mixed writing, or the model is unsure).
- Short posts are less reliable — a one-line post carries little signal.

## Usage

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
```

1. Collect the profile's last 40 posts into `posts.json` (profile posts
   only, no replies/comments):

```json
[
  {"text": "gm everyone...", "url": "https://x.com/user/status/123", "date": "2026-12-08"}
]
```

2. Run the check:

```bash
.venv/bin/python check_profile.py posts.json
```

3. Read the report in your terminal, or open `report.md`.

Try it with the included sample first:

```bash
.venv/bin/python check_profile.py sample_posts.json
```

## Files

- `docs/` — the website (GitHub Pages). `index.html` + `app.js` + `style.css`;
  the tokenizer and the model weights (~74 MB) live in
  `docs/model/ettin-68m/`, so the page loads everything same-origin.
  `docs/tokenizer.js` is a self-contained BPE tokenizer (no external
  tokenizer library) — verified to produce byte-identical token ids to the
  Python `tokenizers` library on 21 test cases (see `test_tokenizer.mjs`).
- `check_profile.py` — score posts from `posts.json`, print + save `report.md`
- `baseline_test.py` — quick 10-post baseline test
- `sample_posts.json` — 10 example crypto X posts to try

## Roadmap

- [ ] Fine-tune **BERTweet** on tweet data (TweepFake + fresh AI tweets from
      modern LLMs) for higher accuracy on short X posts
- [ ] Train on Google Colab (free GPU)
- [ ] Optional: fetch the last 40 posts from a profile URL automatically

## Disclaimer

A score is a probability, not proof. Do not use it as the only basis for a
decision about a person. Short, casual, or edited text is the weak spot for
every AI detector, including this one.
