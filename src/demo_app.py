"""100% offline interactive Demo application for Emotion Classification (Phase 2).

Satisfies Phase 2 rubric item:
  - Demo application [4 pts]:
      * Insert live custom English text (plus curated social-media examples)
      * Select, search, filter, or randomly load preexisting samples from the
        isolated test dataset (5,000 samples for DATASET_SIZE=50,000)
      * Present predicted emotion, confidence, all 6 class probabilities,
        ground-truth comparison, and token-level inspection back to the user.

Strictly complies with Condition #1:
  - Uses ONLY Python standard library (`http.server`) and pure inline HTML/CSS/JS.
  - Zero CDN links, zero external fonts, zero internet calls!
  - Also supports `--cli` mode for headless terminals / Colab / Kaggle.

Usage:
  python -m src.demo_app --checkpoint checkpoints/best_model.pt
  python -m src.demo_app --checkpoint checkpoints/best_model.pt --cli
"""

from __future__ import annotations

import argparse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import random
import sys
from typing import Any, Optional
from urllib.parse import parse_qs, urlparse
import webbrowser

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import pandas as pd

from src import config
from src.checkpointing import load_checkpoint_for_inference
from src.data import prepare_or_load_splits
from src.metrics import compute_classification_metrics
from src.trainer import predict_text
from src.utils import get_device

LIVE_SOCIAL_MEDIA_PRESETS: list[dict[str, str]] = [
    {
        "title": "Joy (Social Media)",
        "expected": "joy",
        "text": "I finally passed my deep learning exam today and I feel so proud and excited for the weekend!",
    },
    {
        "title": "Sadness (Social Media)",
        "expected": "sadness",
        "text": "I feel so lonely and exhausted lately, nothing seems to brighten my day anymore.",
    },
    {
        "title": "Love (Social Media)",
        "expected": "love",
        "text": "I am so grateful to have such a caring and supportive partner who makes me feel cherished every day.",
    },
    {
        "title": "Anger (Social Media)",
        "expected": "anger",
        "text": "I am furious that my train was cancelled again with zero explanation, this service is infuriating!",
    },
    {
        "title": "Fear (Social Media)",
        "expected": "fear",
        "text": "I feel really anxious and terrified about giving my presentation in front of the whole auditorium tomorrow.",
    },
    {
        "title": "Surprise (Social Media)",
        "expected": "surprise",
        "text": "I was completely stunned and amazed when my friends threw a secret birthday party out of nowhere!",
    },
]


class DemoBackend:
    """In-memory inference & isolated test-set backend shared by Web UI and CLI."""

    def __init__(
        self,
        checkpoint_path: Path | str,
        dataset_size: Optional[int] = config.DATASET_SIZE,
        data_seed: int = config.DATA_SEED,
        prefer_cpu: bool = False,
    ) -> None:
        self.device = get_device(prefer_cpu=prefer_cpu)
        self.model, self.vocab, self.ckpt_info = load_checkpoint_for_inference(
            checkpoint_path, device=self.device
        )
        self.max_seq_len: int = int(self.ckpt_info["max_seq_len"])
        self.label_names: list[str] = list(self.ckpt_info["label_names"])

        # Align dataset size / seed with checkpoint metadata if available
        ckpt_data_meta = self.ckpt_info.get("dataset_metadata", {})
        resolved_size = ckpt_data_meta.get("selected_total_rows", dataset_size)
        resolved_seed = int(ckpt_data_meta.get("data_seed", data_seed))

        splits = prepare_or_load_splits(
            dataset_size=resolved_size,
            data_seed=resolved_seed,
        )
        self.test_df: pd.DataFrame = splits.test.reset_index(drop=True)
        self.dataset_metadata: dict[str, Any] = splits.metadata

    def get_info(self) -> dict[str, Any]:
        return {
            "checkpoint_path": self.ckpt_info["checkpoint_path"],
            "saved_at": self.ckpt_info["saved_at"],
            "epoch": self.ckpt_info["epoch"],
            "device": str(self.device),
            "vocab_size": len(self.vocab),
            "max_seq_len": self.max_seq_len,
            "label_names": self.label_names,
            "model_config": self.ckpt_info["model_config"],
            "metrics": self.ckpt_info.get("metrics", {}),
            "test_set_size": len(self.test_df),
            "dataset_size": self.dataset_metadata.get("selected_total_rows"),
            "data_seed": self.dataset_metadata.get("data_seed"),
            "test_sha256": self.dataset_metadata.get("sha256", {}).get("test", "")[:16],
            "presets": LIVE_SOCIAL_MEDIA_PRESETS,
        }

    def predict(self, text: str) -> dict[str, Any]:
        return predict_text(
            model=self.model,
            vocab=self.vocab,
            text=text,
            device=self.device,
            max_seq_len=self.max_seq_len,
            label_names=self.label_names,
        )

    def list_test_samples(
        self,
        label_filter: str = "all",
        query: str = "",
        offset: int = 0,
        limit: int = 20,
    ) -> dict[str, Any]:
        df = self.test_df
        mask = pd.Series(True, index=df.index)

        if label_filter and label_filter != "all" and label_filter in self.label_names:
            target_id = self.label_names.index(label_filter)
            mask &= df["label"] == target_id

        q = query.strip().lower()
        if q:
            mask &= df["text"].str.lower().str.contains(q, regex=False)

        filtered = df[mask]
        total_matching = int(len(filtered))
        page = filtered.iloc[offset : offset + limit]

        items = [
            {
                "index": int(idx),
                "text": str(row["text"]),
                "true_id": int(row["label"]),
                "true_label": self.label_names[int(row["label"])],
            }
            for idx, row in page.iterrows()
        ]
        return {
            "total_matching": total_matching,
            "offset": offset,
            "limit": limit,
            "items": items,
        }

    def predict_test_sample(self, index: int) -> dict[str, Any]:
        if index < 0 or index >= len(self.test_df):
            raise IndexError(f"Indeks próbki {index} poza zakresem 0..{len(self.test_df) - 1}")
        row = self.test_df.iloc[index]
        text = str(row["text"])
        true_id = int(row["label"])
        true_label = self.label_names[true_id]

        pred = self.predict(text)
        pred["test_index"] = int(index)
        pred["true_id"] = true_id
        pred["true_label"] = true_label
        pred["is_correct"] = pred["predicted_id"] == true_id
        return pred

    def predict_random_test_sample(self, label_filter: str = "all") -> dict[str, Any]:
        df = self.test_df
        if label_filter and label_filter != "all" and label_filter in self.label_names:
            target_id = self.label_names.index(label_filter)
            candidates = df.index[df["label"] == target_id].tolist()
        else:
            candidates = df.index.tolist()
        if not candidates:
            raise ValueError(f"Brak próbek testowych dla etykiety '{label_filter}'.")
        chosen_idx = int(random.choice(candidates))
        return self.predict_test_sample(chosen_idx)

    def evaluate_random_subset(self, n: int = 50) -> dict[str, Any]:
        n_clamped = max(1, min(int(n), len(self.test_df)))
        indices = random.sample(range(len(self.test_df)), k=n_clamped)
        y_true: list[int] = []
        y_pred: list[int] = []
        samples: list[dict[str, Any]] = []

        for idx in indices:
            res = self.predict_test_sample(idx)
            y_true.append(int(res["true_id"]))
            y_pred.append(int(res["predicted_id"]))
            samples.append(
                {
                    "index": idx,
                    "text": res["text"],
                    "true_label": res["true_label"],
                    "predicted_label": res["predicted_label"],
                    "confidence": res["confidence"],
                    "is_correct": res["is_correct"],
                }
            )

        metrics = compute_classification_metrics(y_true, y_pred, label_names=self.label_names)
        return {
            "count": n_clamped,
            "accuracy": float(metrics["accuracy"]),
            "macro_f1": float(metrics["macro_f1"]),
            "weighted_f1": float(metrics["weighted_f1"]),
            "samples": samples[:10],
        }


# 100% self-contained offline HTML/CSS/JS (ZERO external links or CDNs)
DEMO_HTML = r"""<!DOCTYPE html>
<html lang="pl">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Klasyfikacja Emocji w Tekście — Demo (PUG Etap 2)</title>
<style>
  :root {
    --bg: #faf7f4;
    --surface: #ffffff;
    --border: #e7dfd8;
    --text: #1c1917;
    --muted: #57534e;
    --accent: #ea580c;
    --accent-dark: #c2410c;
    --accent-soft: #fff1e6;
    --ok: #15803d;
    --ok-bg: #dcfce7;
    --err: #b91c1c;
    --err-bg: #fee2e2;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    background: var(--bg);
    color: var(--text);
    line-height: 1.5;
  }
  header {
    background: linear-gradient(135deg, #ea580c 0%, #c2410c 100%);
    color: #fff;
    padding: 24px 20px;
    border-bottom: 3px solid #9a3412;
  }
  .container {
    max-width: 1080px;
    margin: 0 auto;
    padding: 0 18px;
  }
  header h1 {
    margin: 0 0 6px 0;
    font-size: 1.7rem;
    letter-spacing: -0.02em;
  }
  header p {
    margin: 0;
    opacity: 0.92;
    font-size: 0.95rem;
  }
  .meta-bar {
    display: flex;
    flex-wrap: wrap;
    gap: 10px;
    margin-top: 14px;
  }
  .meta-pill {
    background: rgba(255,255,255,0.16);
    border: 1px solid rgba(255,255,255,0.28);
    padding: 4px 10px;
    border-radius: 999px;
    font-size: 0.82rem;
    font-family: ui-monospace, SFMono-Regular, Consolas, monospace;
  }
  main { padding: 24px 0 48px 0; }
  .tabs {
    display: flex;
    gap: 8px;
    margin-bottom: 18px;
    border-bottom: 2px solid var(--border);
    padding-bottom: 10px;
  }
  .tab-btn {
    border: 1px solid var(--border);
    background: var(--surface);
    color: var(--text);
    padding: 10px 18px;
    border-radius: 8px;
    cursor: pointer;
    font-weight: 600;
    font-size: 0.95rem;
    transition: all 0.15s ease;
  }
  .tab-btn.active {
    background: var(--accent);
    color: #fff;
    border-color: var(--accent-dark);
  }
  .grid {
    display: grid;
    grid-template-columns: 1.1fr 0.9fr;
    gap: 20px;
    align-items: start;
  }
  @media (max-width: 860px) {
    .grid { grid-template-columns: 1fr; }
  }
  .card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 20px;
    box-shadow: 0 2px 10px rgba(28, 25, 23, 0.04);
  }
  .card h2 {
    margin: 0 0 12px 0;
    font-size: 1.15rem;
  }
  textarea, input[type="text"], input[type="number"], select {
    width: 100%;
    padding: 11px 12px;
    border: 1px solid #d6cdc5;
    border-radius: 8px;
    font-size: 0.96rem;
    font-family: inherit;
    background: #fff;
    color: var(--text);
  }
  textarea:focus, input:focus, select:focus {
    outline: 2px solid var(--accent);
    border-color: var(--accent);
  }
  .btn-row {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    margin-top: 12px;
  }
  button.primary {
    background: var(--accent);
    color: #fff;
    border: none;
    padding: 10px 18px;
    border-radius: 8px;
    font-weight: 600;
    cursor: pointer;
    font-size: 0.95rem;
  }
  button.primary:hover { background: var(--accent-dark); }
  button.secondary {
    background: var(--accent-soft);
    color: var(--accent-dark);
    border: 1px solid #fed7aa;
    padding: 8px 13px;
    border-radius: 8px;
    font-weight: 600;
    cursor: pointer;
    font-size: 0.86rem;
  }
  button.secondary:hover { background: #ffedd5; }
  .presets {
    margin-top: 14px;
    display: flex;
    flex-wrap: wrap;
    gap: 7px;
  }
  .result-hero {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    padding: 14px 16px;
    border-radius: 10px;
    background: #fff7ed;
    border: 1px solid #fed7aa;
    margin-bottom: 16px;
  }
  .emotion-badge {
    display: inline-block;
    padding: 6px 14px;
    border-radius: 999px;
    font-weight: 700;
    font-size: 1.05rem;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    color: #fff;
  }
  .emo-sadness  { background: #2563eb; }
  .emo-joy      { background: #d97706; }
  .emo-love     { background: #db2777; }
  .emo-anger    { background: #dc2626; }
  .emo-fear     { background: #7c3aed; }
  .emo-surprise { background: #0d9488; }
  .verdict {
    display: inline-block;
    padding: 4px 10px;
    border-radius: 6px;
    font-weight: 700;
    font-size: 0.85rem;
  }
  .verdict.ok  { background: var(--ok-bg); color: var(--ok); }
  .verdict.err { background: var(--err-bg); color: var(--err); }
  .prob-row {
    display: grid;
    grid-template-columns: 88px 1fr 58px;
    align-items: center;
    gap: 10px;
    margin-bottom: 9px;
    font-size: 0.9rem;
  }
  .prob-track {
    height: 12px;
    background: #f1ece7;
    border-radius: 999px;
    overflow: hidden;
  }
  .prob-fill {
    height: 100%;
    border-radius: 999px;
    transition: width 0.25s ease;
  }
  .tokens {
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
    margin-top: 8px;
  }
  .tok {
    padding: 3px 8px;
    border-radius: 6px;
    font-size: 0.82rem;
    font-family: ui-monospace, SFMono-Regular, Consolas, monospace;
    border: 1px solid #d6cdc5;
    background: #f8f5f2;
  }
  .tok.unk {
    background: #fef2f2;
    border-color: #fecaca;
    color: #991b1b;
  }
  .filter-bar {
    display: grid;
    grid-template-columns: 150px 1fr 110px;
    gap: 8px;
    margin-bottom: 12px;
  }
  .sample-list {
    max-height: 360px;
    overflow-y: auto;
    border: 1px solid var(--border);
    border-radius: 8px;
  }
  .sample-item {
    padding: 10px 12px;
    border-bottom: 1px solid var(--border);
    cursor: pointer;
    transition: background 0.12s;
  }
  .sample-item:last-child { border-bottom: none; }
  .sample-item:hover { background: var(--accent-soft); }
  .sample-meta {
    display: flex;
    justify-content: space-between;
    font-size: 0.8rem;
    color: var(--muted);
    margin-bottom: 3px;
  }
  .muted { color: var(--muted); font-size: 0.88rem; }
  .hidden { display: none; }
  .batch-box {
    margin-top: 14px;
    padding: 12px;
    background: #f8f5f2;
    border: 1px solid var(--border);
    border-radius: 8px;
    font-size: 0.9rem;
  }
</style>
</head>
<body>
<header>
  <div class="container">
    <h1>Klasyfikacja emocji w tekście w języku angielskim</h1>
    <p>Aplikacja demonstracyjna (Etap 2 PUG) — w pełni offline, model BiLSTM trenowany od zera na dair-ai/emotion</p>
    <div class="meta-bar" id="metaBar">Ładowanie informacji o modelu...</div>
  </div>
</header>

<main class="container">
  <div class="tabs">
    <button class="tab-btn active" id="tabLiveBtn" onclick="switchTab('live')">Tekst na żywo (Live)</button>
    <button class="tab-btn" id="tabTestBtn" onclick="switchTab('test')">Wyizolowany zbiór testowy</button>
  </div>

  <div class="grid">
    <!-- Left Column -->
    <div>
      <!-- Live Input Card -->
      <div class="card" id="panelLive">
        <h2>Wpisz tekst w języku angielskim</h2>
        <textarea id="liveText" rows="5" placeholder="Np. I am thrilled to see how well this model predicts emotions!"></textarea>
        <div class="btn-row">
          <button class="primary" onclick="classifyLive()">Klasyfikuj emocję</button>
          <button class="secondary" onclick="document.getElementById('liveText').value='';">Wyczyść</button>
        </div>
        <div style="margin-top:16px;">
          <div class="muted"><strong>Przykłady testowe (media społecznościowe — kliknij, aby sprawdzić):</strong></div>
          <div class="presets" id="presetsBox"></div>
        </div>
      </div>

      <!-- Isolated Test Dataset Card -->
      <div class="card hidden" id="panelTest">
        <h2>Eksplorator wyizolowanego zbioru testowego</h2>
        <div class="filter-bar">
          <select id="labelFilter" onchange="loadTestList()">
            <option value="all">Wszystkie klasy</option>
          </select>
          <input type="text" id="searchQuery" placeholder="Szukaj słowa w tekście..." onkeydown="if(event.key==='Enter') loadTestList();" />
          <button class="primary" onclick="loadTestList()">Filtruj</button>
        </div>
        <div class="btn-row" style="margin-bottom:12px;">
          <button class="secondary" onclick="predictRandomTest()">Losuj próbkę testową</button>
          <button class="secondary" onclick="runBatchSampleEval()">Szybka ewaluacja 50 losowych próbek</button>
          <span style="display:inline-flex;align-items:center;gap:6px;margin-left:auto;">
            <span class="muted">Indeks:</span>
            <input type="number" id="sampleIndexInput" min="0" value="0" style="width:92px;padding:6px 8px;" />
            <button class="secondary" onclick="predictByIndex()">Sprawdź</button>
          </span>
        </div>
        <div class="muted" id="testCountInfo" style="margin-bottom:8px;"></div>
        <div class="sample-list" id="sampleList"></div>
        <div class="batch-box hidden" id="batchEvalBox"></div>
      </div>
    </div>

    <!-- Right Column: Prediction Output -->
    <div class="card">
      <h2>Wynik klasyfikacji modelu</h2>
      <div id="resultEmpty" class="muted">
        Wpisz tekst po lewej stronie lub wybierz próbkę z wyizolowanego zbioru testowego, aby zobaczyć predykcję modelu.
      </div>
      <div id="resultContent" class="hidden">
        <div class="result-hero">
          <div>
            <div class="muted" style="font-size:0.8rem;">Przewidziana emocja</div>
            <span id="predBadge" class="emotion-badge"></span>
          </div>
          <div style="text-align:right;">
            <div class="muted" style="font-size:0.8rem;">Pewność (softmax)</div>
            <div id="predConfidence" style="font-size:1.35rem;font-weight:700;"></div>
          </div>
        </div>

        <div id="groundTruthBox" class="hidden" style="margin-bottom:14px;padding:10px 12px;border-radius:8px;border:1px solid var(--border);background:#fcfaf8;">
          <div style="display:flex;justify-content:space-between;align-items:center;">
            <span>Prawdziwa etykieta (test #<span id="gtIndex"></span>): <strong id="gtLabel"></strong></span>
            <span id="gtVerdict" class="verdict"></span>
          </div>
        </div>

        <div style="margin-bottom:14px;">
          <div class="muted" style="margin-bottom:4px;"><strong>Analizowany tekst:</strong></div>
          <div id="analyzedText" style="padding:10px;background:#f8f5f2;border-radius:8px;border:1px solid var(--border);font-size:0.93rem;"></div>
        </div>

        <div style="margin-bottom:16px;">
          <div class="muted" style="margin-bottom:8px;"><strong>Rozkład prawdopodobieństw (6 klas):</strong></div>
          <div id="probBars"></div>
        </div>

        <div>
          <div class="muted"><strong>Podgląd lokalnej tokenizacji</strong> (<span id="tokenStats"></span> — czerwone = <code>&lt;UNK&gt;</code>):</div>
          <div class="tokens" id="tokensBox"></div>
        </div>
      </div>
    </div>
  </div>
</main>

<script>
const EMO_COLORS = {
  sadness: "#2563eb",
  joy: "#d97706",
  love: "#db2777",
  anger: "#dc2626",
  fear: "#7c3aed",
  surprise: "#0d9488"
};

let appInfo = null;

async function init() {
  const res = await fetch("/api/info");
  appInfo = await res.json();

  const m = appInfo.metrics || {};
  const valF1 = m.val_macro_f1 !== undefined ? Number(m.val_macro_f1).toFixed(4) : "n/a";
  const testF1 = m.test_macro_f1 !== undefined ? Number(m.test_macro_f1).toFixed(4) : "n/a";
  const arch = (appInfo.model_config && appInfo.model_config.arch || "bilstm").toUpperCase();

  document.getElementById("metaBar").innerHTML = [
    `<span class="meta-pill">Model: ${arch} (offline)</span>`,
    `<span class="meta-pill">Słownik: ${appInfo.vocab_size} słów</span>`,
    `<span class="meta-pill">Epoka: ${appInfo.epoch}</span>`,
    `<span class="meta-pill">Val Macro F1: ${valF1}</span>`,
    `<span class="meta-pill">Test Macro F1: ${testF1}</span>`,
    `<span class="meta-pill">Zbiór testowy: ${appInfo.test_set_size} (seed=${appInfo.data_seed}, sha=${appInfo.test_sha256})</span>`,
    `<span class="meta-pill">Urządzenie: ${appInfo.device}</span>`
  ].join("");

  const filterEl = document.getElementById("labelFilter");
  appInfo.label_names.forEach(lbl => {
    const opt = document.createElement("option");
    opt.value = lbl;
    opt.textContent = lbl;
    filterEl.appendChild(opt);
  });
  document.getElementById("sampleIndexInput").max = Math.max(0, appInfo.test_set_size - 1);

  const presetsBox = document.getElementById("presetsBox");
  presetsBox.innerHTML = "";
  (appInfo.presets || []).forEach(p => {
    const btn = document.createElement("button");
    btn.className = "secondary";
    btn.textContent = p.title;
    btn.onclick = () => {
      document.getElementById("liveText").value = p.text;
      classifyLive();
    };
    presetsBox.appendChild(btn);
  });

  loadTestList();
}

function switchTab(tab) {
  const isLive = tab === "live";
  document.getElementById("panelLive").classList.toggle("hidden", !isLive);
  document.getElementById("panelTest").classList.toggle("hidden", isLive);
  document.getElementById("tabLiveBtn").classList.toggle("active", isLive);
  document.getElementById("tabTestBtn").classList.toggle("active", !isLive);
}

async function classifyLive() {
  const text = document.getElementById("liveText").value.trim();
  if (!text) return;
  const res = await fetch("/api/predict", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ text })
  });
  const data = await res.json();
  renderResult(data);
}

async function loadTestList() {
  const label = document.getElementById("labelFilter").value;
  const q = encodeURIComponent(document.getElementById("searchQuery").value.trim());
  const res = await fetch(`/api/test_samples?label=${encodeURIComponent(label)}&q=${q}&limit=30`);
  const data = await res.json();

  document.getElementById("testCountInfo").textContent =
    `Pasujące próbki: ${data.total_matching} (wyświetlono pierwsze ${data.items.length})`;

  const listEl = document.getElementById("sampleList");
  listEl.innerHTML = "";
  data.items.forEach(item => {
    const div = document.createElement("div");
    div.className = "sample-item";
    div.onclick = () => predictTestIndex(item.index);
    div.innerHTML = `
      <div class="sample-meta">
        <span><strong>#${item.index}</strong></span>
        <span style="font-weight:700;color:${EMO_COLORS[item.true_label] || '#333'}">${item.true_label}</span>
      </div>
      <div>${escapeHtml(item.text)}</div>
    `;
    listEl.appendChild(div);
  });
}

async function predictTestIndex(idx) {
  document.getElementById("sampleIndexInput").value = idx;
  const res = await fetch(`/api/predict_test?index=${idx}`);
  const data = await res.json();
  renderResult(data);
}

function predictByIndex() {
  const idx = parseInt(document.getElementById("sampleIndexInput").value || "0", 10);
  predictTestIndex(idx);
}

async function predictRandomTest() {
  const label = document.getElementById("labelFilter").value;
  const res = await fetch(`/api/predict_random_test?label=${encodeURIComponent(label)}`);
  const data = await res.json();
  if (data.test_index !== undefined) {
    document.getElementById("sampleIndexInput").value = data.test_index;
  }
  renderResult(data);
}

async function runBatchSampleEval() {
  const box = document.getElementById("batchEvalBox");
  box.classList.remove("hidden");
  box.textContent = "Trwa ewaluacja 50 losowych próbek testowych...";
  const res = await fetch("/api/eval_sample?n=50");
  const data = await res.json();
  box.innerHTML = `
    <strong>Wynik na próbie ${data.count} losowych wpisów testowych:</strong><br/>
    Macro F1: <strong>${data.macro_f1.toFixed(4)}</strong> |
    Weighted F1: <strong>${data.weighted_f1.toFixed(4)}</strong> |
    Accuracy: <strong>${(data.accuracy * 100).toFixed(1)}%</strong>
  `;
}

function renderResult(data) {
  document.getElementById("resultEmpty").classList.add("hidden");
  document.getElementById("resultContent").classList.remove("hidden");

  const badge = document.getElementById("predBadge");
  badge.textContent = data.predicted_label;
  badge.className = "emotion-badge emo-" + data.predicted_label;
  document.getElementById("predConfidence").textContent = (data.confidence * 100).toFixed(1) + "%";
  document.getElementById("analyzedText").textContent = data.text;

  const gtBox = document.getElementById("groundTruthBox");
  if (data.true_label !== undefined) {
    gtBox.classList.remove("hidden");
    document.getElementById("gtIndex").textContent = data.test_index;
    document.getElementById("gtLabel").textContent = data.true_label;
    const verdict = document.getElementById("gtVerdict");
    verdict.textContent = data.is_correct ? "POPRAWNA PREDYKCJA" : "BŁĘDNA PREDYKCJA";
    verdict.className = "verdict " + (data.is_correct ? "ok" : "err");
  } else {
    gtBox.classList.add("hidden");
  }

  const barsEl = document.getElementById("probBars");
  barsEl.innerHTML = "";
  (data.ranked_probabilities || []).forEach(item => {
    const pct = (item.probability * 100).toFixed(1);
    const color = EMO_COLORS[item.label] || "#ea580c";
    const row = document.createElement("div");
    row.className = "prob-row";
    row.innerHTML = `
      <span style="font-weight:600;">${item.label}</span>
      <div class="prob-track"><div class="prob-fill" style="width:${pct}%;background:${color};"></div></div>
      <span style="text-align:right;font-family:monospace;">${pct}%</span>
    `;
    barsEl.appendChild(row);
  });

  document.getElementById("tokenStats").textContent =
    `${data.num_tokens} tokenów, ${data.unknown_tokens} nieznanych`;
  const tokEl = document.getElementById("tokensBox");
  tokEl.innerHTML = "";
  (data.tokens || []).forEach(t => {
    const span = document.createElement("span");
    span.className = "tok" + (t.known ? "" : " unk");
    span.textContent = t.known ? t.token : `${t.token} (UNK)`;
    tokEl.appendChild(span);
  });
}

function escapeHtml(str) {
  return String(str)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;");
}

init();
</script>
</body>
</html>
"""


def create_http_server(backend: DemoBackend, host: str, port: int) -> ThreadingHTTPServer:
    """Create a 100% offline ThreadingHTTPServer bound to the given backend."""

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            # Keep terminal clean unless debugging
            return

        def _send_json(self, payload: dict[str, Any], status: int = HTTPStatus.OK) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _send_html(self, html: str) -> None:
            body = html.encode("utf-8")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            qs = parse_qs(parsed.query)
            try:
                if parsed.path in ("/", "/index.html"):
                    self._send_html(DEMO_HTML)
                elif parsed.path == "/api/info":
                    self._send_json(backend.get_info())
                elif parsed.path == "/api/test_samples":
                    label = qs.get("label", ["all"])[0]
                    query = qs.get("q", [""])[0]
                    offset = int(qs.get("offset", ["0"])[0])
                    limit = int(qs.get("limit", ["20"])[0])
                    self._send_json(backend.list_test_samples(label, query, offset, limit))
                elif parsed.path == "/api/predict_test":
                    index = int(qs.get("index", ["0"])[0])
                    self._send_json(backend.predict_test_sample(index))
                elif parsed.path == "/api/predict_random_test":
                    label = qs.get("label", ["all"])[0]
                    self._send_json(backend.predict_random_test_sample(label))
                elif parsed.path == "/api/eval_sample":
                    n = int(qs.get("n", ["50"])[0])
                    self._send_json(backend.evaluate_random_subset(n))
                else:
                    self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)
            except Exception as exc:
                self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            try:
                if parsed.path == "/api/predict":
                    content_len = int(self.headers.get("Content-Length", "0"))
                    raw_body = self.rfile.read(content_len).decode("utf-8")
                    data = json.loads(raw_body) if raw_body else {}
                    text = str(data.get("text", "")).strip()
                    if not text:
                        self._send_json({"error": "Tekst nie może być pusty."}, status=HTTPStatus.BAD_REQUEST)
                        return
                    self._send_json(backend.predict(text))
                else:
                    self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)
            except Exception as exc:
                self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)

    return ThreadingHTTPServer((host, port), Handler)


def _print_cli_prediction(res: dict[str, Any]) -> None:
    print("-" * 72)
    print(f"Tekst      : {res['text']}")
    print(f"Predykcja  : {res['predicted_label'].upper()} (pewność: {res['confidence'] * 100:.1f}%)")
    if "true_label" in res:
        mark = "POPRAWNA" if res["is_correct"] else "BŁĘDNA"
        print(f"Prawda     : {res['true_label'].upper()} (test #{res['test_index']}) -> [{mark}]")
    probs_str = " | ".join(
        f"{item['label']}: {item['probability'] * 100:5.1f}%"
        for item in res["ranked_probabilities"]
    )
    print(f"Rozkład    : {probs_str}")
    print("-" * 72)


def run_cli_demo(backend: DemoBackend) -> None:
    """Interactive terminal demo for headless environments (Colab / Kaggle / SSH)."""
    info = backend.get_info()
    print("=" * 72)
    print("KLASYFIKACJA EMOCJI W TEKŚCIE ANGIELSKIM — DEMO CLI (OFFLINE)")
    print(
        f"Checkpoint: {info['checkpoint_path']} | Arch: {info['model_config'].get('arch')} | "
        f"Test samples: {info['test_set_size']:,} | Device: {info['device']}"
    )
    print("=" * 72)

    while True:
        print(
            "\nWybierz opcję:\n"
            "  [1] Wpisz własny tekst w języku angielskim (live)\n"
            "  [2] Losowa próbka z wyizolowanego zbioru testowego\n"
            "  [3] Próbka testowa po numerze indeksu\n"
            "  [4] Przetestuj 6 gotowych przykładów (media społecznościowe)\n"
            "  [q] Wyjście"
        )
        choice = input("Wybór: ").strip().lower()
        if choice in {"q", "quit", "exit"}:
            print("Zakończono aplikację demo.")
            break
        elif choice == "1":
            text = input("Wpisz tekst (EN): ").strip()
            if text:
                _print_cli_prediction(backend.predict(text))
        elif choice == "2":
            _print_cli_prediction(backend.predict_random_test_sample())
        elif choice == "3":
            raw_idx = input(f"Podaj indeks (0..{len(backend.test_df) - 1}): ").strip()
            try:
                _print_cli_prediction(backend.predict_test_sample(int(raw_idx)))
            except Exception as exc:
                print(f"Błąd: {exc}")
        elif choice == "4":
            for preset in LIVE_SOCIAL_MEDIA_PRESETS:
                res = backend.predict(preset["text"])
                res["true_label"] = preset["expected"]
                res["test_index"] = -1
                res["is_correct"] = res["predicted_label"] == preset["expected"]
                _print_cli_prediction(res)
        else:
            print("Nieznana opcja.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Offline Demo Application — Klasyfikacja emocji w tekście (PUG Etap 2)"
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=config.CHECKPOINTS_DIR / "best_model.pt",
        help="Ścieżka do zapisanego checkpointu modelu (.pt).",
    )
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--cli", action="store_true", help="Uruchom w trybie terminalowym (CLI).")
    parser.add_argument("--no-browser", action="store_true", help="Nie otwieraj automatycznie przeglądarki.")
    parser.add_argument("--cpu", action="store_true", help="Wymuś inferencję na CPU.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    backend = DemoBackend(checkpoint_path=args.checkpoint, prefer_cpu=args.cpu)

    if args.cli:
        run_cli_demo(backend)
        return

    server = create_http_server(backend, host=args.host, port=args.port)
    url = f"http://{args.host}:{args.port}"
    print("=" * 72)
    print(f"Aplikacja Demo uruchomiona (100% offline): {url}")
    print(f"Załadowany checkpoint: {args.checkpoint}")
    print("Naciśnij Ctrl+C, aby zatrzymać serwer.")
    print("=" * 72)

    if not args.no_browser:
        webbrowser.open(url)

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nZatrzymywanie serwera Demo...")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
