// X AI Detector — runs the Ettin 68M ONNX detector fully in the browser.
// Tokenizer + model weights are self-hosted in ./model/ettin-68m/ so the
// page never depends on a cross-origin model fetch.
const LOCAL_MODEL_URL = "./model/ettin-68m/model.onnx";
const HF_MODEL_URL = "https://huggingface.co/Deckard618/textdet/resolve/main/ettin-68m/model.onnx";

const statusEl = document.getElementById("status");
const checkBtn = document.getElementById("check");
const bulkBtn = document.getElementById("checkBulk");
const postEl = document.getElementById("post");
const bulkEl = document.getElementById("bulkPosts");
const charCountEl = document.getElementById("charCount");
const bulkCountEl = document.getElementById("bulkCount");
const resultEl = document.getElementById("result");
const bulkResultEl = document.getElementById("bulkResult");
const verdictEl = document.getElementById("verdict");
const aiBigEl = document.getElementById("aiBig");
const aiSegEl = document.getElementById("aiSeg");
const humanSegEl = document.getElementById("humanSeg");
const aiScoreEl = document.getElementById("ai-score");
const humanScoreEl = document.getElementById("human-score");
const explainEl = document.getElementById("explain");
const bulkAiEl = document.getElementById("bulkAi");
const bulkMixEl = document.getElementById("bulkMix");
const bulkHumanEl = document.getElementById("bulkHuman");
const bulkSummaryEl = document.getElementById("bulkSummary");
const bulkListEl = document.getElementById("bulkList");

let tokenizer = null;
let session = null;
let lastVerdict = null;

function setStatus(text, ready) {
  statusEl.textContent = text;
  statusEl.classList.toggle("ready", !!ready);
}

function fail(step, err) {
  console.error(step, err);
  const detail = err && err.message ? ": " + err.message : "";
  setStatus("Could not load the model (" + step + " failed" + detail + "). Reload the page to try again.");
}

// Fetch a file showing download progress (so a slow 74 MB model load
// does not look stuck), returning its bytes as an ArrayBuffer.
async function fetchWithProgress(url, onProgress) {
  const res = await fetch(url);
  if (!res.ok) throw new Error("HTTP " + res.status);
  const total = Number(res.headers.get("content-length")) || null;
  if (!res.body || typeof res.body.getReader !== "function") {
    const buf = await res.arrayBuffer();
    onProgress(buf.byteLength, total);
    return buf;
  }
  const reader = res.body.getReader();
  const chunks = [];
  let loaded = 0;
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    loaded += value.length;
    onProgress(loaded, total);
  }
  const out = new Uint8Array(loaded);
  let off = 0;
  for (const c of chunks) { out.set(c, off); off += c.length; }
  return out.buffer;
}

async function loadModel() {
  try {
    if (typeof ort === "undefined") {
      fail("onnxruntime", new Error("onnxruntime-web did not load"));
      return;
    }

    setStatus("Loading tokenizer...");
    try {
      tokenizer = await loadEttinTokenizer("./model/ettin-68m/tokenizer.json");
    } catch (err) {
      fail("tokenizer", err);
      return;
    }

    const showProgress = (loaded, total) => {
      const mb = (loaded / 1048576).toFixed(1);
      setStatus(total
        ? "Downloading model: " + mb + " MB of " + (total / 1048576).toFixed(0) + " MB (" + Math.round(loaded / total * 100) + "%)..."
        : "Downloading model: " + mb + " MB...");
    };

    let modelBytes = null;
    try {
      modelBytes = await fetchWithProgress(LOCAL_MODEL_URL, showProgress);
    } catch (err) {
      console.warn("Same-origin model fetch failed, trying backup...", err);
      setStatus("First model source failed, trying backup source...");
      try {
        modelBytes = await fetchWithProgress(HF_MODEL_URL, showProgress);
      } catch (err2) {
        // Last resort: let onnxruntime fetch the URL itself.
        try {
          session = await ort.InferenceSession.create(LOCAL_MODEL_URL, { executionProviders: ["wasm"] });
        } catch (err3) {
          fail("model file", err2);
          return;
        }
      }
    }

    if (modelBytes) {
      setStatus("Starting model...");
      try {
        session = await ort.InferenceSession.create(modelBytes, { executionProviders: ["wasm"] });
      } catch (err) {
        fail("model file", err);
        return;
      }
    }

    setStatus("Model ready. Paste a post and check.", true);
    checkBtn.disabled = false;
    checkBtn.textContent = "Check post";
    bulkBtn.disabled = false;
    bulkBtn.textContent = "Check all posts";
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

async function scoreText(text) {
  const enc = tokenizer.encode(text);
  const ids = BigInt64Array.from(enc.input_ids.map(BigInt));
  const mask = BigInt64Array.from(enc.attention_mask.map(BigInt));
  const out = await session.run({
    input_ids: new ort.Tensor("int64", ids, [1, ids.length]),
    attention_mask: new ort.Tensor("int64", mask, [1, mask.length]),
  });
  return softmax(Array.from(out.logits.data))[1];
}

function verdictOf(pAi) {
  if (pAi >= 0.7) return { verdict: "AI-written", short: "AI", cls: "ai", explain: "This reads like AI-written text." };
  if (pAi <= 0.3) return { verdict: "Human-written", short: "HUMAN", cls: "human", explain: "This reads like a human wrote it." };
  return { verdict: "Mixed", short: "MIX", cls: "mix", explain: "Mixed or unsure — the model could not call this one firmly." };
}

async function checkPost() {
  const text = postEl.value.trim();
  if (!text) {
    setStatus("Paste a post first.");
    postEl.focus();
    return;
  }
  checkBtn.disabled = true;
  checkBtn.textContent = "Checking...";
  setStatus("Checking...");
  try {
    const pAi = await scoreText(text);
    const pctAi = Math.round(pAi * 100);
    const v = verdictOf(pAi);
    lastVerdict = { verdict: v.verdict, pctAi, pAi: pAi.toFixed(2) };

    verdictEl.textContent = v.verdict;
    verdictEl.className = "verdict " + v.cls;
    aiBigEl.textContent = pctAi + "%";
    aiSegEl.style.width = pctAi + "%";
    humanSegEl.style.width = (100 - pctAi) + "%";
    aiScoreEl.textContent = "AI " + pctAi + "%";
    humanScoreEl.textContent = "Human " + (100 - pctAi) + "%";
    explainEl.textContent = v.explain + " (P(AI) = " + pAi.toFixed(2) + ")";
    resultEl.hidden = false;
    resultEl.scrollIntoView({ behavior: "smooth", block: "nearest" });
    setStatus("Model ready. Paste a post and check.", true);
  } catch (err) {
    console.error(err);
    setStatus("Something went wrong while checking. Try again.");
  }
  checkBtn.disabled = false;
  checkBtn.textContent = "Check post";
}

function escapeHtml(s) {
  return s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
}

function splitPosts(text) {
  return text.split(/\n\s*\n/).map((s) => s.trim()).filter(Boolean).slice(0, 40);
}

async function checkBulk() {
  const posts = splitPosts(bulkEl.value);
  if (!posts.length) {
    setStatus("Paste at least one post — separate posts with a blank line.");
    bulkEl.focus();
    return;
  }
  bulkBtn.disabled = true;
  bulkBtn.textContent = "Checking...";
  let ai = 0, mix = 0, human = 0, sum = 0;
  const rows = [];
  try {
    for (let i = 0; i < posts.length; i++) {
      setStatus("Checking post " + (i + 1) + " of " + posts.length + "...");
      const pAi = await scoreText(posts[i]);
      sum += pAi;
      const v = verdictOf(pAi);
      if (v.short === "AI") ai++;
      else if (v.short === "HUMAN") human++;
      else mix++;
      rows.push({ v: v.short, cls: v.cls, pct: Math.round(pAi * 100), text: posts[i].slice(0, 90) });
    }
    const n = posts.length;
    bulkAiEl.textContent = Math.round(ai / n * 100) + "%";
    bulkMixEl.textContent = Math.round(mix / n * 100) + "%";
    bulkHumanEl.textContent = Math.round(human / n * 100) + "%";
    bulkSummaryEl.textContent = n + " posts checked · " + ai + " AI, " + mix + " mixed, " + human + " human · overall AI score " + (sum / n).toFixed(2);
    bulkListEl.innerHTML = rows.map((r) =>
      '<div class="bulk-row"><span class="chip-v ' + r.cls + '">' + r.v + '</span><span>' + escapeHtml(r.text) + '</span><span class="pct">' + r.pct + '% AI</span></div>'
    ).join("");
    bulkResultEl.hidden = false;
    bulkResultEl.scrollIntoView({ behavior: "smooth", block: "nearest" });
    setStatus("Model ready. Paste a post and check.", true);
  } catch (err) {
    console.error(err);
    setStatus("Something went wrong while checking. Try again.");
  }
  bulkBtn.disabled = false;
  bulkBtn.textContent = "Check all posts";
}

// Tabs
const tabSingle = document.getElementById("tabSingle");
const tabBulk = document.getElementById("tabBulk");
const panelSingle = document.getElementById("panel-single");
const panelBulk = document.getElementById("panel-bulk");
function showTab(bulk) {
  tabSingle.classList.toggle("active", !bulk);
  tabBulk.classList.toggle("active", bulk);
  panelSingle.hidden = bulk;
  panelBulk.hidden = !bulk;
}
tabSingle.addEventListener("click", () => showTab(false));
tabBulk.addEventListener("click", () => showTab(true));

function updateCount() {
  const n = postEl.value.length;
  charCountEl.textContent = n + (n === 1 ? " character" : " characters");
}
function updateBulkCount() {
  const n = splitPosts(bulkEl.value).length;
  bulkCountEl.textContent = n + (n === 1 ? " post" : " posts");
}

document.getElementById("sample-human").addEventListener("click", () => {
  postEl.value = "binance agent id hackathon deadline dec 9, still building. no sleep till submission";
  updateCount();
});
document.getElementById("sample-ai").addEventListener("click", () => {
  postEl.value = "Bitcoin's recent price action demonstrates remarkable resilience amid macroeconomic uncertainty, with institutional inflows continuing to support the bullish thesis for Q1.";
  updateCount();
});
async function pasteInto(el, update) {
  try {
    const text = await navigator.clipboard.readText();
    if (text) {
      el.value = text;
      update();
      el.focus();
    } else {
      setStatus("Clipboard is empty — copy a post first, then paste.");
    }
  } catch (err) {
    el.focus();
    setStatus("Clipboard access blocked — long-press the box and paste instead.");
  }
}
document.getElementById("pasteBtn").addEventListener("click", () => pasteInto(postEl, updateCount));
document.getElementById("pasteBulkBtn").addEventListener("click", () => pasteInto(bulkEl, updateBulkCount));
document.getElementById("copyBtn").addEventListener("click", async () => {
  if (!lastVerdict) return;
  const text = "X AI Detector: " + lastVerdict.verdict + " — AI " + lastVerdict.pctAi +
    "% / Human " + (100 - lastVerdict.pctAi) + "% (P(AI) = " + lastVerdict.pAi + ")";
  try {
    await navigator.clipboard.writeText(text);
    document.getElementById("copyBtn").textContent = "Copied!";
    setTimeout(() => { document.getElementById("copyBtn").textContent = "Copy result"; }, 1500);
  } catch (err) {
    setStatus("Copy blocked by the browser — select the result text manually.");
  }
});
document.getElementById("resetBtn").addEventListener("click", () => {
  postEl.value = "";
  updateCount();
  resultEl.hidden = true;
  lastVerdict = null;
  postEl.focus();
});
postEl.addEventListener("input", updateCount);
bulkEl.addEventListener("input", updateBulkCount);
checkBtn.addEventListener("click", checkPost);
bulkBtn.addEventListener("click", checkBulk);
updateCount();
updateBulkCount();

loadModel();
