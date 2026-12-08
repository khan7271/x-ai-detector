// X AI Detector — runs the Ettin 68M ONNX detector fully in the browser.
// Tokenizer + model weights are self-hosted in ./model/ettin-68m/ so the
// page never depends on a cross-origin model fetch.
const LOCAL_MODEL_URL = "./model/ettin-68m/model.onnx";
const HF_MODEL_URL = "https://huggingface.co/Deckard618/textdet/resolve/main/ettin-68m/model.onnx";

const statusEl = document.getElementById("status");
const checkBtn = document.getElementById("check");
const postEl = document.getElementById("post");
const resultEl = document.getElementById("result");
const verdictEl = document.getElementById("verdict");
const barfillEl = document.getElementById("barfill");
const aiScoreEl = document.getElementById("ai-score");
const humanScoreEl = document.getElementById("human-score");
const explainEl = document.getElementById("explain");

let tokenizer = null;
let session = null;

function setStatus(text, ready) {
  statusEl.textContent = text;
  statusEl.classList.toggle("ready", !!ready);
}

function fail(step, err) {
  console.error(step, err);
  const detail = err && err.message ? ": " + err.message : "";
  setStatus("Could not load the model (" + step + " failed" + detail + "). Reload the page to try again.");
}

async function loadModel() {
  try {
    if (typeof transformers === "undefined") {
      fail("tokenizer library", new Error("transformers.js did not load"));
      return;
    }
    if (typeof ort === "undefined") {
      fail("onnxruntime", new Error("onnxruntime-web did not load"));
      return;
    }

    setStatus("Loading tokenizer...");
    try {
      const { env, AutoTokenizer } = transformers;
      env.allowLocalModels = true;
      // Absolute path — relative localModelPath is unreliable in some browsers.
      env.localModelPath = new URL("./model/", window.location.href).href;
      tokenizer = await AutoTokenizer.from_pretrained("ettin-68m");
    } catch (err) {
      fail("tokenizer", err);
      return;
    }

    setStatus("Loading model (74 MB, first time only)... be patient, it stays on your device after this.");
    try {
      session = await ort.InferenceSession.create(LOCAL_MODEL_URL, {
        executionProviders: ["wasm"],
      });
    } catch (err) {
      console.warn("Same-origin model load failed, trying Hugging Face...", err);
      setStatus("First model source failed, trying backup source...");
      try {
        session = await ort.InferenceSession.create(HF_MODEL_URL, {
          executionProviders: ["wasm"],
        });
      } catch (err2) {
        fail("model file", err2);
        return;
      }
    }

    setStatus("Model ready. Paste a post and check.", true);
    checkBtn.disabled = false;
  } catch (err) {
    fail("startup", err);
  }
}

function softmax(logits) {
  const max = Math.max(...logits);
  const exps = logits.map((v) => Math.exp(v - max));
  const sum = exps.reduce((a, b) => a + b, 0);
  return exps.map((v) => v / sum);
}

async function checkPost() {
  const text = postEl.value.trim();
  if (!text) {
    setStatus("Paste a post first.");
    return;
  }
  checkBtn.disabled = true;
  setStatus("Checking...");
  try {
    const enc = await tokenizer(text, {
      padding: true,
      truncation: true,
      max_length: 512,
    });
    const ids = BigInt64Array.from(enc.input_ids.map(BigInt));
    const mask = BigInt64Array.from(enc.attention_mask.map(BigInt));
    const feeds = {
      input_ids: new ort.Tensor("int64", ids, [1, ids.length]),
      attention_mask: new ort.Tensor("int64", mask, [1, mask.length]),
    };
    const out = await session.run(feeds);
    const logits = Array.from(out.logits.data);
    const probs = softmax(logits);
    const pAi = probs[1];
    const pctAi = Math.round(pAi * 100);

    let verdict, cls, explain;
    if (pAi >= 0.7) {
      verdict = "AI";
      cls = "ai";
      explain = "This reads like AI-written text.";
    } else if (pAi <= 0.3) {
      verdict = "HUMAN";
      cls = "human";
      explain = "This reads like a human wrote it.";
    } else {
      verdict = "MIX";
      cls = "mix";
      explain = "Mixed or unsure — the model could not call this one firmly.";
    }

    verdictEl.textContent = verdict;
    verdictEl.className = "verdict " + cls;
    barfillEl.style.width = pctAi + "%";
    barfillEl.style.background = cls === "ai" ? "#f4212e" : cls === "human" ? "#00ba7c" : "#f7b731";
    aiScoreEl.textContent = "AI " + pctAi + "%";
    humanScoreEl.textContent = "Human " + (100 - pctAi) + "%";
    explainEl.textContent = explain + " (P(AI) = " + pAi.toFixed(2) + ")";
    resultEl.hidden = false;
    setStatus("Model ready. Paste a post and check.", true);
  } catch (err) {
    console.error(err);
    setStatus("Something went wrong while checking. Try again.");
  }
  checkBtn.disabled = false;
}

document.getElementById("sample-human").addEventListener("click", () => {
  postEl.value = "gm everyone. btc holding 97k, alts still sleeping. not selling anything, just farming airdrops and waiting lol";
});
document.getElementById("sample-ai").addEventListener("click", () => {
  postEl.value = "Bitcoin's recent price action demonstrates remarkable resilience amid macroeconomic uncertainty, with institutional inflows continuing to support the bullish thesis for Q1.";
});
checkBtn.addEventListener("click", checkPost);

loadModel();
