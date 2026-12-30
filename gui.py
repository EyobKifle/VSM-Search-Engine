"""Modern Google-style web GUI for the VSM search engine.

Starts a lightweight local HTTP server using Python's built-in http.server
and opens a clean, responsive Google-inspired UI in your default browser.
"""

import json
import os
import threading
import urllib.parse
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from index_constructor import build_index, load_index, save_index, count_documents
from retrieval import search, phrase_search
from preprocessing import preprocess, preprocess_medical
from evaluation import (
    precision_at_k, recall_at_k, f1_at_k,
    average_precision, mean_average_precision,
    mean_reciprocal_rank, ndcg_at_k, load_relevance,
)

try:
    from pypdf import PdfReader
except ImportError:
    try:
        from PyPDF2 import PdfReader
    except ImportError:
        PdfReader = None


CORPUS_DIR = os.path.abspath("corpus")
INDEX_PATH = os.path.abspath("index.json")

STATE = {
    "index": None,
    "doc_count": 0,
    "building": False,
    "model": "bm25",
    "medical": True,
}


def ensure_index() -> None:
    """Load index.json if present, otherwise build it from corpus/."""
    if os.path.isfile(INDEX_PATH):
        try:
            idx = load_index(INDEX_PATH)
            STATE["index"] = idx
            STATE["doc_count"] = len(
                {doc_id for postings in idx.values() for doc_id in postings}
            )
            return
        except Exception:
            pass

    if os.path.isdir(CORPUS_DIR):
        rebuild_index()


def rebuild_index() -> None:
    """Build and save index.json."""
    if STATE["building"] or not os.path.isdir(CORPUS_DIR):
        return
    STATE["building"] = True
    try:
        idx = build_index(CORPUS_DIR)
        save_index(idx, INDEX_PATH)
        STATE["index"] = idx
        STATE["doc_count"] = count_documents(CORPUS_DIR)
    finally:
        STATE["building"] = False


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Medical Corpus Search</title>
<style>
  :root {
    --bg: #ffffff;
    --text: #202124;
    --muted: #5f6368;
    --link: #1a0dab;
    --border: #dfe1e5;
    --hover-shadow: 0 1px 6px rgba(32, 33, 36, 0.28);
    --btn-bg: #f8f9fa;
    --btn-border: #dadce0;
    --highlight: #fff3a8;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    font-family: "Segoe UI", Roboto, Arial, sans-serif;
    background: var(--bg);
    color: var(--text);
    min-height: 100vh;
    display: flex;
    flex-direction: column;
    position: relative;
    overflow-x: hidden;
  }
  .medical-bg {
    position: fixed;
    inset: 0;
    z-index: 0;
    pointer-events: none;
    clip-path: polygon(100% 0, 100% 100%, 0 100%);
    background-color: #dcf4f7;
    background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='120' height='120' viewBox='0 0 120 120'%3E%3Cg fill='none' stroke='%230097a7' stroke-width='1.5' stroke-opacity='0.38'%3E%3Cpath d='M25 18v14M18 25h14'/%3E%3Cpath d='M85 78v14M78 85h14'/%3E%3Ccircle cx='90' cy='28' r='8'/%3E%3Cpath d='M10 92 q10 -12 20 0 t20 0'/%3E%3Cpath d='M55 48 l6 0 l3 -8 l5 16 l4 -8 l7 0'/%3E%3C/g%3E%3C/svg%3E");
  }
  .medical-bg::after {
    content: "";
    position: absolute;
    inset: 0;
    backdrop-filter: blur(4px);
    -webkit-backdrop-filter: blur(4px);
    background: linear-gradient(
      to top,
      rgba(200, 242, 248, 0.25) 0%,
      rgba(255, 255, 255, 0.45) 75%,
      rgba(255, 255, 255, 0.92) 90%,
      #ffffff 100%
    );
  }
  .home-wrapper, .main-content {
    position: relative;
    z-index: 1;
  }
  .home-wrapper {
    flex: 1;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    padding: 24px;
    transition: all 0.2s ease;
  }
  body.has-results .home-wrapper {
    flex: 0;
    align-items: flex-start;
    padding: 18px 32px 14px;
    border-bottom: 1px solid #ebebeb;
    background: rgba(255, 255, 255, 0.92);
    backdrop-filter: blur(8px);
  }
  .logo {
    font-family: "Georgia", "Cambria", "Times New Roman", serif;
    font-size: 52px;
    font-weight: 600;
    letter-spacing: -0.5px;
    margin-bottom: 24px;
    user-select: none;
    cursor: pointer;
    display: inline-flex;
    align-items: center;
    gap: 12px;
  }
  .med-cross {
    width: 38px;
    height: 38px;
    flex-shrink: 0;
  }
  body.has-results .med-cross {
    width: 22px;
    height: 22px;
  }
  body.has-results .logo {
    font-size: 26px;
    margin-bottom: 0;
    margin-right: 28px;
  }
  .c-black { color: #000000; }
  .c-red { color: #ea4335; }
  .c-yellow { color: #fbbc05; }
  .c-green { color: #34a853; }

  .search-area {
    width: 100%;
    max-width: 584px;
    display: flex;
    flex-direction: column;
    align-items: center;
  }
  body.has-results .header-row {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    width: 100%;
    max-width: 960px;
    gap: 10px 0;
  }
  body.has-results .search-area {
    flex-direction: row;
    max-width: 620px;
    gap: 12px;
  }
  .search-box {
    width: 100%;
    display: flex;
    align-items: center;
    border: 1px solid var(--border);
    border-radius: 24px;
    padding: 0 16px;
    height: 46px;
    background: #fff;
    transition: box-shadow 0.15s ease, border-color 0.15s ease;
  }
  .search-box:hover, .search-box:focus-within {
    box-shadow: var(--hover-shadow);
    border-color: rgba(223, 225, 229, 0);
  }
  .search-icon {
    color: #9aa0a6;
    font-size: 16px;
    margin-right: 12px;
    user-select: none;
  }
  #queryInput {
    flex: 1;
    border: none;
    outline: none;
    font-size: 16px;
    color: var(--text);
    background: transparent;
  }
  #clearBtn {
    display: none;
    border: none;
    background: transparent;
    color: var(--muted);
    font-size: 18px;
    cursor: pointer;
    padding: 4px 6px;
  }
  #clearBtn:hover { color: var(--text); }

  .actions {
    margin-top: 22px;
    display: flex;
    gap: 12px;
  }
  body.has-results .actions {
    margin-top: 0;
  }
  .btn {
    background: var(--btn-bg);
    border: 1px solid var(--btn-bg);
    border-radius: 4px;
    color: #3c4043;
    font-size: 14px;
    padding: 9px 18px;
    cursor: pointer;
    transition: border-color 0.15s ease, box-shadow 0.15s ease;
  }
  .btn:hover {
    border-color: var(--btn-border);
    box-shadow: 0 1px 1px rgba(0, 0, 0, 0.1);
  }
  .status-line {
    margin-top: 14px;
    font-size: 13px;
    color: var(--muted);
  }
  body.has-results .status-line {
    display: none;
  }
  .rebuild-link {
    color: var(--muted);
    text-decoration: underline;
    cursor: pointer;
    margin-left: 6px;
  }
  .rebuild-link:hover { color: var(--text); }

  .main-content {
    display: none;
    width: 100%;
    max-width: 720px;
    margin: 20px 0 48px 156px;
    padding: 0 16px;
  }
  body.has-results .main-content {
    display: block;
  }
  body.has-compare .main-content {
    max-width: min(1240px, calc(100vw - 48px));
    margin: 20px auto 48px;
  }
  .compare-grid {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 24px;
    align-items: start;
  }
  .compare-col {
    background: rgba(255, 255, 255, 0.72);
    border: 1px solid #e8eaed;
    border-radius: 12px;
    padding: 16px;
  }
  .compare-col-title {
    font-size: 16px;
    font-weight: 600;
    margin: 0 0 14px;
    padding-bottom: 10px;
    border-bottom: 2px solid #00acc1;
    color: var(--text);
  }
  @media (max-width: 900px) {
    .compare-grid { grid-template-columns: 1fr; }
  }
  body.has-doc .main-content {
    max-width: min(1040px, calc(100vw - 64px));
    margin: 20px auto 48px;
  }
  .controls-row {
    display: flex;
    flex-wrap: wrap;
    gap: 14px 20px;
    align-items: center;
    justify-content: center;
    width: 100%;
    margin-top: 16px;
    font-size: 13px;
    color: var(--muted);
  }
  body.has-results .controls-row {
    justify-content: flex-start;
    margin-top: 8px;
    padding-left: 206px;
  }
  .controls-row label {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    cursor: pointer;
    user-select: none;
  }
  .controls-row select {
    border: 1px solid var(--btn-border);
    border-radius: 6px;
    background: #fff;
    color: var(--text);
    font-size: 13px;
    padding: 4px 8px;
    cursor: pointer;
    outline: none;
    max-width: 220px;
    text-overflow: ellipsis;
    overflow: hidden;
    white-space: nowrap;
  }
  .controls-row select:focus {
    border-color: #00acc1;
  }
  .controls-row input[type="checkbox"] {
    accent-color: #00acc1;
    width: 15px;
    height: 15px;
    cursor: pointer;
  }
  @media (max-width: 820px) {
    .controls-row { padding-left: 0; }
    .main-content { margin-left: 0; }
    body.has-results .header-row { flex-direction: column; align-items: flex-start; gap: 12px; }
  }
  .results-meta {
    display: none;
  }
  .result-card {
    margin-bottom: 22px;
    padding: 14px 16px;
    border-radius: 10px;
    background: rgba(255, 255, 255, 0.85);
    border: 1px solid #f0f1f3;
    transition: box-shadow 0.15s ease, border-color 0.15s ease;
  }
  .result-card:hover {
    border-color: #dfe1e5;
    box-shadow: 0 2px 8px rgba(32, 33, 36, 0.06);
  }
  .result-header {
    display: flex;
    align-items: center;
    gap: 10px;
    flex-wrap: wrap;
    margin-bottom: 6px;
  }
  .result-title {
    font-size: 18px;
    font-weight: 500;
    color: var(--link);
    text-decoration: none;
    cursor: pointer;
    overflow-wrap: anywhere;
    word-break: break-word;
    max-width: 100%;
  }
  .topic-badge {
    font-size: 11px;
    font-weight: 500;
    color: #007c91;
    background: #e0f7fa;
    padding: 2px 8px;
    border-radius: 12px;
    max-width: 100%;
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
  }
  .result-title:hover { text-decoration: underline; }
  .result-snippet {
    font-size: 14px;
    line-height: 1.55;
    color: #4d5156;
  }
  .result-score {
    display: none;
  }
  mark {
    background: var(--highlight);
    color: inherit;
    padding: 0 2px;
    border-radius: 2px;
  }
  .doc-view {
    animation: fadeIn 0.15s ease;
  }
  .back-link {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    color: var(--link);
    font-size: 14px;
    font-weight: 500;
    cursor: pointer;
    margin-bottom: 18px;
    padding: 6px 12px;
    border-radius: 6px;
    background: #f8f9fa;
    border: 1px solid var(--btn-border);
    text-decoration: none;
    transition: background 0.15s ease;
  }
  .back-link:hover {
    background: #f1f3f4;
    text-decoration: none;
  }
  .doc-header {
    display: flex;
    align-items: center;
    gap: 12px;
    flex-wrap: wrap;
    margin-bottom: 16px;
  }
  .doc-title {
    font-size: 22px;
    font-weight: 600;
    margin: 0;
    overflow-wrap: anywhere;
    word-break: break-word;
    max-width: 100%;
  }
  .doc-body {
    font-size: 15px;
    line-height: 1.7;
    white-space: pre-wrap;
    color: var(--text);
    background: #ffffff;
    border: 1px solid #e8eaed;
    border-radius: 10px;
    padding: 24px;
    box-shadow: 0 1px 4px rgba(32, 33, 36, 0.05);
  }
  .doc-toolbar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 10px;
    margin-bottom: 18px;
  }
  .doc-toolbar .back-link {
    margin-bottom: 0;
  }
  .view-toggle {
    display: inline-flex;
    gap: 6px;
  }
  .view-toggle .btn.active {
    background: #e0f7fa;
    border-color: #00acc1;
    color: #007c91;
    font-weight: 500;
  }
  .pdf-pages {
    display: flex;
    flex-direction: column;
    align-items: center;
    gap: 18px;
    padding: 16px;
    background: #f4f6f8;
    border: 1px solid #e8eaed;
    border-radius: 10px;
  }
  .pdf-page-wrap {
    position: relative;
    max-width: 100%;
    box-shadow: 0 2px 8px rgba(32, 33, 36, 0.12);
    border-radius: 4px;
    overflow: hidden;
  }
  .pdf-page-canvas {
    display: block;
    max-width: 100%;
    height: auto !important;
    background: #fff;
  }
  .pdf-highlight {
    position: absolute;
    background: rgba(255, 235, 59, 0.45);
    border-radius: 2px;
    pointer-events: none;
  }
  @keyframes fadeIn {
    from { opacity: 0; transform: translateY(4px); }
    to { opacity: 1; transform: translateY(0); }
  }
</style>
</head>
<body>
  <div class="medical-bg" aria-hidden="true"></div>
  <div class="home-wrapper">
    <div class="header-row">
      <div class="logo" onclick="goHome()" title="Home">
        <svg class="med-cross" viewBox="0 0 36 36" fill="none" xmlns="http://www.w3.org/2000/svg">
          <rect x="13" y="3" width="10" height="30" rx="2.5" fill="#00acc1"/>
          <rect x="3" y="13" width="30" height="10" rx="2.5" fill="#00acc1"/>
        </svg>
        <span class="c-black">Medical Corpus</span>
        
                    </div>
      <div class="search-area">
        <div class="search-box">
          <span class="search-icon">&#128269;</span>
          <input id="queryInput" type="text" placeholder="Search documents..." autocomplete="off" autofocus />
          <button id="clearBtn" title="Clear">&times;</button>
        </div>
        <div class="actions">
          <button class="btn" id="searchBtn">Search</button>
       </div>
     </div>
     <div class="controls-row" id="controlsRow">
       <label>Model:
         <select id="modelSel">
           <option value="bm25" selected>BM25</option>
           <option value="tfidf">TF-IDF</option>
         </select>
       </label>
       <label><input type="checkbox" id="medicalChk" checked /> Medical stopwords</label>
       <label>Topic:
         <select id="topicSel"><option value="">All</option></select>
       </label>
       <button class="btn" id="compareBtn" onclick="runCompare()" style="padding:5px 12px;font-size:13px;">Compare BM25 vs TF-IDF</button>
       <button class="btn" id="evalBtn" onclick="openEvaluation()" style="padding:5px 12px;font-size:13px;">Generate Evaluation</button>
     </div>
   </div>
    <div class="status-line">
      <span id="statusText">Loading index...</span>
      <span class="rebuild-link" onclick="rebuildIndex()">Rebuild index</span>
    </div>
  </div>

  <div class="main-content" id="mainContent"></div>

<script>
  const queryInput = document.getElementById("queryInput");
  const clearBtn = document.getElementById("clearBtn");
  const searchBtn = document.getElementById("searchBtn");
  const statusText = document.getElementById("statusText");
  const mainContent = document.getElementById("mainContent");

  let lastQuery = "";
  let lastResults = [];

  async function fetchStatus() {
    const res = await fetch("/api/status");
    const data = await res.json();
    if (data.building) {
      statusText.textContent = "Building index...";
      setTimeout(fetchStatus, 800);
    } else if (data.ready) {
      statusText.textContent = `${data.doc_count} documents indexed`;
    } else {
      statusText.textContent = "Corpus not found";
    }
  }

  async function rebuildIndex() {
    statusText.textContent = "Rebuilding index...";
    await fetch("/api/rebuild", { method: "POST" });
    fetchStatus();
   fetchTopics();
  }

  function goHome() {
    document.body.classList.remove("has-results", "has-doc", "has-compare");
    mainContent.innerHTML = "";
    queryInput.value = "";
    clearBtn.style.display = "none";
    queryInput.focus();
  }

  function escapeHtml(str) {
    return str.replace(/[&<>"']/g, m => ({
      "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"
    }[m]));
  }

  const UI_STOPWORDS = new Set([
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from",
    "has", "he", "in", "is", "it", "its", "of", "on", "or", "that",
    "the", "to", "was", "were", "will", "with"
  ]);

  function highlightTerms(text, query) {
    let html = escapeHtml(text);
    const terms = [...new Set(query.match(/\w+/g) || [])].filter(
      t => t.length > 1 && !UI_STOPWORDS.has(t.toLowerCase())
    );
    for (const term of terms) {
      const re = new RegExp(`\\b(${term.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")})\\b`, "gi");
      html = html.replace(re, "<mark>$1</mark>");
    }
    return html;
  }

   async function fetchTopics() {
     const res = await fetch("/api/topics");
     const data = await res.json();
     const sel = document.getElementById("topicSel");
     for (const t of (data.topics || [])) {
       const opt = document.createElement("option");
       opt.value = t;
       opt.textContent = t.replace(/_/g, " ");
       sel.appendChild(opt);
     }
   }

   function buildSearchUrl(q) {
     const model = document.getElementById("modelSel").value;
     const medical = document.getElementById("medicalChk").checked;
     const topic = document.getElementById("topicSel").value;
     let url = `/api/search?q=${encodeURIComponent(q)}&model=${model}&medical=${medical}`;
     if (topic) url += `&topic=${encodeURIComponent(topic)}`;
     return url;
   }

   async function runSearch() {
     const q = queryInput.value.trim();
     if (!q) return;
     lastQuery = q;

     const res = await fetch(buildSearchUrl(q));
     const data = await res.json();
     lastResults = data.results || [];

     document.body.classList.add("has-results");
     document.getElementById("controlsRow").style.display = "flex";
     renderResults();
   }

  function getTopicBadge(docId) {
    const parts = docId.split(/[\\/]/);
    if (parts.length > 1) {
      const label = parts[0].replace(/_/g, " ");
      return `<span class="topic-badge" title="${escapeHtml(label)}">${escapeHtml(label)}</span>`;
    }
    return "";
  }

  function formatDocTitle(docId) {
    const parts = docId.split(/[\\/]/);
    const filename = parts[parts.length - 1];
    return filename.replace(/_/g, " ");
  }

  function renderResults() {
    document.body.classList.remove("has-doc", "has-compare");
    const modelLabel = document.getElementById("modelSel").value.toUpperCase();
    if (!lastResults.length) {
      mainContent.innerHTML = `<div class="results-meta">No results found for <b>${escapeHtml(lastQuery)}</b> (${modelLabel}).</div>`;
      return;
    }
    let html = `<div class="results-meta">About ${lastResults.length} results &middot; Model: <b>${modelLabel}</b></div>`;
    for (let i = 0; i < lastResults.length; i++) {
      const item = lastResults[i];
      html += `
        <div class="result-card">
          <div class="result-header">
            <a class="result-title" onclick="openDocByIndex(${i})">${escapeHtml(formatDocTitle(item.doc_id))}</a>
            ${getTopicBadge(item.doc_id)}
          </div>
          <div class="result-snippet">${highlightTerms(item.snippet, lastQuery)}</div>
          <div class="result-score">Score: ${item.score.toFixed(4)}</div>
        </div>`;
    }
    mainContent.innerHTML = html;
  }

  function openDocByIndex(idx) {
    const item = lastResults[idx];
    if (item) openDoc(item.doc_id);
  }

  async function renderPdfPages(pdfUrl, container) {
    if (!window.pdfjsLib) {
      await new Promise((resolve, reject) => {
        const s = document.createElement("script");
        s.src = "https://cdnjs.cloudflare.com/ajax/libs/pdf.js/3.11.174/pdf.min.js";
        s.onload = resolve;
        s.onerror = reject;
        document.head.appendChild(s);
      });
      window.pdfjsLib.GlobalWorkerOptions.workerSrc =
        "https://cdnjs.cloudflare.com/ajax/libs/pdf.js/3.11.174/pdf.worker.min.js";
    }
    const queryTerms = [...new Set((lastQuery.match(/\w+/g) || []))].filter(
      t => t.length > 1 && !UI_STOPWORDS.has(t.toLowerCase())
    );
    const termRegex = queryTerms.length
      ? new RegExp(`\\b(${queryTerms.map(t => t.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")).join("|")})\\b`, "gi")
      : null;

    const pdf = await window.pdfjsLib.getDocument(pdfUrl).promise;
    container.innerHTML = "";
    for (let p = 1; p <= pdf.numPages; p++) {
      const page = await pdf.getPage(p);
      const viewport = page.getViewport({ scale: 1.4 });
      const wrap = document.createElement("div");
      wrap.className = "pdf-page-wrap";
      wrap.style.width = `${viewport.width}px`;

      const canvas = document.createElement("canvas");
      canvas.className = "pdf-page-canvas";
      canvas.width = viewport.width;
      canvas.height = viewport.height;
      wrap.appendChild(canvas);
      container.appendChild(wrap);
      await page.render({ canvasContext: canvas.getContext("2d"), viewport }).promise;

      if (termRegex) {
        const textContent = await page.getTextContent();
        for (const item of textContent.items) {
          if (!item.str) continue;
          const matches = [...item.str.matchAll(termRegex)];
          if (!matches.length) continue;
          const tx = window.pdfjsLib.Util.transform(viewport.transform, item.transform);
          const fontHeight = Math.hypot(tx[2], tx[3]) || (item.height * viewport.scale) || 14;
          const totalWidth = item.width * viewport.scale;
          const len = item.str.length || 1;
          for (const m of matches) {
            const startFrac = m.index / len;
            const widthFrac = m[0].length / len;
            const hl = document.createElement("div");
            hl.className = "pdf-highlight";
            hl.style.left = `${((tx[4] + startFrac * totalWidth) / viewport.width) * 100}%`;
            hl.style.top = `${((tx[5] - fontHeight) / viewport.height) * 100}%`;
            hl.style.width = `${((widthFrac * totalWidth) / viewport.width) * 100}%`;
            hl.style.height = `${(fontHeight * 1.15 / viewport.height) * 100}%`;
            wrap.appendChild(hl);
          }
        }
      }
    }
  }

  function openEvaluation() {
    const q = queryInput.value.trim() || lastQuery;
    const medical = document.getElementById("medicalChk").checked;
    const topic = document.getElementById("topicSel").value;
    let url = `/evaluation?medical=${medical}`;
    if (q) url += `&q=${encodeURIComponent(q)}`;
    if (topic) url += `&topic=${encodeURIComponent(topic)}`;
    window.open(url, "_blank");
  }

  async function runCompare() {
    const q = queryInput.value.trim() || lastQuery;
    if (!q) return;
    lastQuery = q;
    const medical = document.getElementById("medicalChk").checked;
    const topic = document.getElementById("topicSel").value;
    let base = `/api/search?q=${encodeURIComponent(q)}&medical=${medical}`;
    if (topic) base += `&topic=${encodeURIComponent(topic)}`;

    const [bm25Res, tfidfRes] = await Promise.all([
      fetch(`${base}&model=bm25`).then(r => r.json()),
      fetch(`${base}&model=tfidf`).then(r => r.json()),
    ]);
    const bm25List = bm25Res.results || [];
    const tfidfList = tfidfRes.results || [];
    lastResults = bm25List;

    document.body.classList.add("has-results", "has-compare");
    document.body.classList.remove("has-doc");

    const renderCol = (title, items) => {
      if (!items.length) {
        return `<div class="compare-col"><h3 class="compare-col-title">${title}</h3><div style="color:var(--muted);font-size:14px;">No results found.</div></div>`;
      }
      let cards = "";
      for (const item of items) {
        const idx = lastResults.length;
        lastResults.push(item);
        cards += `
          <div class="result-card">
            <div class="result-header">
              <a class="result-title" onclick="openDocByIndex(${idx})">${escapeHtml(formatDocTitle(item.doc_id))}</a>
              ${getTopicBadge(item.doc_id)}
            </div>
            <div class="result-snippet">${highlightTerms(item.snippet, lastQuery)}</div>
          </div>`;
      }
      return `<div class="compare-col"><h3 class="compare-col-title">${title}</h3>${cards}</div>`;
    };

    lastResults = [];
    mainContent.innerHTML = `
      <div class="compare-grid">
        ${renderCol("Okapi BM25", bm25List)}
        ${renderCol("TF-IDF (Term Frequency-Inverse Document Frequency)", tfidfList)}
      </div>`;
  }

  async function openDoc(docId, mode = "pdf") {
    document.body.classList.add("has-doc");
    const isPdf = docId.toLowerCase().endsWith(".pdf");
    const escapedId = escapeHtml(docId).replace(/\\/g, "\\\\");
    const toolbar = `
      <div class="doc-toolbar">
        <a class="back-link" onclick="renderResults()">&larr; Back to results</a>
        ${isPdf ? `
          <div class="view-toggle">
            <button class="btn ${mode === "pdf" ? "active" : ""}" onclick="openDoc('${escapedId}', 'pdf')">Formatted PDF</button>
            <button class="btn ${mode === "text" ? "active" : ""}" onclick="openDoc('${escapedId}', 'text')">Highlighted Text</button>
          </div>` : ""}
      </div>`;

    if (isPdf && mode === "pdf") {
      mainContent.innerHTML = `
        <div class="doc-view">
          ${toolbar}
          <div class="doc-header">
            <h2 class="doc-title">${escapeHtml(formatDocTitle(docId))}</h2>
            ${getTopicBadge(docId)}
          </div>
          <div class="pdf-pages" id="pdfPages">Loading formatted PDF...</div>
        </div>`;
      window.scrollTo(0, 0);
      try {
        await renderPdfPages(`/api/pdf?id=${encodeURIComponent(docId)}`, document.getElementById("pdfPages"));
      } catch (e) {
        openDoc(docId, "text");
      }
      return;
    }

    const res = await fetch(`/api/doc?id=${encodeURIComponent(docId)}`);
    const data = await res.json();
    mainContent.innerHTML = `
      <div class="doc-view">
        ${toolbar}
        <div class="doc-header">
          <h2 class="doc-title">${escapeHtml(formatDocTitle(docId))}</h2>
          ${getTopicBadge(docId)}
        </div>
        <div class="doc-body">${highlightTerms(data.content || "", lastQuery)}</div>
      </div>`;
    window.scrollTo(0, 0);
  }

  queryInput.addEventListener("input", () => {
    clearBtn.style.display = queryInput.value ? "block" : "none";
  });
  queryInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter") runSearch();
  });
  clearBtn.addEventListener("click", () => {
    queryInput.value = "";
    clearBtn.style.display = "none";
    queryInput.focus();
  });
  searchBtn.addEventListener("click", runSearch);

  fetchStatus();
</script>
</body>
</html>
"""


EVALUATION_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Search Engine Evaluation — BM25 vs TF-IDF</title>
<style>
  * { box-sizing: border-box; }
  body {
    margin: 0;
    font-family: "Segoe UI", Roboto, Arial, sans-serif;
    background: #f6f8fa;
    color: #202124;
    padding: 32px 24px 64px;
  }
  .container {
    max-width: 1080px;
    margin: 0 auto;
  }
  h1 {
    font-size: 26px;
    margin: 0 0 6px;
  }
  .subtitle {
    color: #5f6368;
    font-size: 14px;
    margin-bottom: 28px;
  }
  .cards {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
    gap: 16px;
    margin-bottom: 28px;
  }
  .card {
    background: #fff;
    border: 1px solid #e8eaed;
    border-radius: 10px;
    padding: 16px 18px;
    box-shadow: 0 1px 3px rgba(32, 33, 36, 0.05);
  }
  .card-label {
    font-size: 12px;
    color: #5f6368;
    margin-bottom: 8px;
    font-weight: 600;
  }
  .card-vals {
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    gap: 12px;
  }
  .val-bm25 { font-size: 20px; font-weight: 700; color: #00838f; }
  .val-tfidf { font-size: 20px; font-weight: 700; color: #e65100; }
  .legend {
    display: flex;
    gap: 20px;
    font-size: 13px;
    margin-bottom: 16px;
  }
  .dot {
    display: inline-block;
    width: 12px;
    height: 12px;
    border-radius: 3px;
    margin-right: 6px;
    vertical-align: middle;
  }
  .panel {
    background: #fff;
    border: 1px solid #e8eaed;
    border-radius: 10px;
    padding: 22px;
    margin-bottom: 24px;
    box-shadow: 0 1px 3px rgba(32, 33, 36, 0.05);
  }
  .panel h2 {
    font-size: 18px;
    margin: 0 0 16px;
  }
  .bar-row {
    margin-bottom: 14px;
  }
  .bar-label {
    font-size: 13px;
    font-weight: 500;
    margin-bottom: 6px;
  }
  .bar-track {
    display: flex;
    flex-direction: column;
    gap: 4px;
  }
  .bar-line {
    display: flex;
    align-items: center;
    gap: 8px;
    font-size: 12px;
  }
  .bar-fill {
    height: 16px;
    border-radius: 4px;
    min-width: 2px;
    transition: width 0.4s ease;
  }
  table {
    width: 100%;
    border-collapse: collapse;
    font-size: 13px;
  }
  th, td {
    text-align: left;
    padding: 10px 12px;
    border-bottom: 1px solid #eee;
  }
  th {
    background: #f8f9fa;
    font-weight: 600;
    color: #3c4043;
  }
  .note {
    font-size: 12px;
    color: #5f6368;
    margin: 14px 0 0;
    line-height: 1.5;
  }
  .metric-explain {
    font-size: 13px;
    line-height: 1.55;
  }
</style>
</head>
<body>
  <div class="container">
    <h1>Information Retrieval Evaluation: Okapi BM25 vs TF-IDF</h1>
    <div class="subtitle" id="meta">Running evaluation against relevance judgments...</div>
    <div class="legend">
      <span><span class="dot" style="background:#00838f;"></span>Okapi BM25</span>
      <span><span class="dot" style="background:#e65100;"></span>TF-IDF (Term Frequency-Inverse Document Frequency)</span>
    </div>
    <div id="liveSection"></div>
    <div class="cards" id="summaryCards"></div>
    <div class="panel">
      <h2>Metric Explanations</h2>
      <div class="metric-explain" style="overflow-x:auto;">
        <table>
          <thead>
            <tr>
              <th style="width:180px;">Metric</th>
              <th>What it measures</th>
              <th>Simple meaning</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td><b>Mean Average Precision (MAP)</b></td>
              <td>How high the good results sit.</td>
              <td>Do the good answers come out early? (0 = bad, 1 = best)</td>
            </tr>
            <tr>
              <td><b>Mean Reciprocal Rank (MRR)</b></td>
              <td>How fast you get to the first good result.</td>
              <td>Do you see a good answer right away? (1 = first try)</td>
            </tr>
            <tr>
              <td><b>Normalized Discounted Cumulative Gain (NDCG@10)</b></td>
              <td>How well the top 10 are ordered.</td>
              <td>Are the best stuff near the top? (0 = bad, 1 = best)</td>
            </tr>
            <tr>
              <td><b>Precision@10</b></td>
              <td>Of the 10 you get, how many are good?</td>
              <td>Are the results actually relevant?</td>
            </tr>
            <tr>
              <td><b>Recall@10</b></td>
              <td>Of all the good ones that exist, how many did you find?</td>
              <td>Did you miss any?</td>
            </tr>
            <tr>
              <td><b>F1-Score@10</b></td>
              <td>Score that balances the two above.</td>
              <td>Overall, is it a good mix? (0–1)</td>
            </tr>
          </tbody>
        </table>
              </div>
    </div>
    <div id="liveSection"></div>
    <div class="panel" id="liveChartPanel" style="display:none;">
      <h2>Live Score Comparison Graph (Top-10 Results)</h2>
      <div id="chartArea"></div>
    </div>
  </div>
<script>
  async function loadEval() {
    try {
      const qs = window.location.search || "";
      const res = await fetch(`/api/evaluate${qs}`);
      const data = await res.json();
      if (data.error) {
        document.getElementById("meta").textContent = data.error;
        return;
      }
      if (!data.live) {
        document.getElementById("meta").textContent =
          "Search a query first, then click Generate Evaluation to see live metrics and graphs.";
        return;
      }

      document.getElementById("meta").textContent =
        `Live evaluation for "${data.live.query}" · Medical stopwords: ${data.medical ? "On" : "Off"} · Topic: ${data.topic}`;

      const bmList = data.live.bm25 || [];
      const tfList = data.live.tfidf || [];
      const bmSet = new Set(bmList.map(x => x.doc_id));
      const tfSet = new Set(tfList.map(x => x.doc_id));
      const overlap = tfList.filter(x => bmSet.has(x.doc_id)).length;
      const unionSize = new Set([...bmSet, ...tfSet]).size || 1;
      const jaccard = overlap / unionSize;
      const bmAvg = bmList.length ? bmList.reduce((a, b) => a + b.score, 0) / bmList.length : 0;
      const tfAvg = tfList.length ? tfList.reduce((a, b) => a + b.score, 0) / tfList.length : 0;
      const bmTop = bmList.length ? bmList[0].score : 0;
      const tfTop = tfList.length ? tfList[0].score : 0;
      const maxScore = Math.max(bmTop, tfTop, 0.0001);

      const rows = Math.max(bmList.length, tfList.length);
      let liveRows = "";
      const chartEl = document.getElementById("chartArea");
      chartEl.innerHTML = "";
      for (let i = 0; i < rows; i++) {
        const b = bmList[i];
        const t = tfList[i];
        const bScore = b ? b.score : 0;
        const tScore = t ? t.score : 0;
        liveRows += `
          <tr>
            <td>#${i + 1}</td>
            <td>${b ? `${b.doc_id.split(/[\\/]/).pop().replace(/_/g, " ")} <span style="color:#00838f;font-weight:600;">(${bScore.toFixed(4)})</span>` : "—"}</td>
            <td>${t ? `${t.doc_id.split(/[\\/]/).pop().replace(/_/g, " ")} <span style="color:#e65100;font-weight:600;">(${tScore.toFixed(4)})</span>` : "—"}</td>
          </tr>`;
        chartEl.innerHTML += `
          <div class="bar-row">
            <div class="bar-label">Rank #${i + 1}</div>
            <div class="bar-track">
              <div class="bar-line">
                <div class="bar-fill" style="width:${(bScore / maxScore) * 100}%;background:#00838f;"></div>
                <span>BM25: ${bScore.toFixed(4)}</span>
              </div>
              <div class="bar-line">
                <div class="bar-fill" style="width:${(tScore / maxScore) * 100}%;background:#e65100;"></div>
                <span>TF-IDF: ${tScore.toFixed(4)}</span>
              </div>
            </div>
          </div>`;
      }
      const bmM = (data.live.metrics && data.live.metrics.bm25) || {};
      const tfM = (data.live.metrics && data.live.metrics.tfidf) || {};
      const METRICS = [
        ["precision", "Precision@10"],
        ["recall", "Recall@10"],
        ["f1", "F1-Score@10"],
        ["ap", "Average Precision (AP)"],
        ["mrr", "Mean Reciprocal Rank (MRR)"],
        ["ndcg", "Normalized Discounted Cumulative Gain (NDCG@10)"]
      ];
      let metricCards = "";
      for (const [key, label] of METRICS) {
        const bVal = bmM[key] || 0;
        const tVal = tfM[key] || 0;
        metricCards += `
          <div class="card">
            <div class="card-label">${label}</div>
            <div class="card-vals">
              <span class="val-bm25">${bVal.toFixed(4)}</span>
              <span class="val-tfidf">${tVal.toFixed(4)}</span>
            </div>
          </div>`;
      }
      document.getElementById("liveChartPanel").style.display = rows ? "block" : "none";
      document.getElementById("liveSection").innerHTML = `
        <div class="cards" style="margin-bottom:20px;">
          ${metricCards}
        </div>
        <div class="cards" style="margin-bottom:20px;">
          <div class="card"><div class="card-label">Live Query</div><div style="font-size:16px;font-weight:600;">"${data.live.query}"</div></div>
          <div class="card"><div class="card-label">Top-10 Overlap (Jaccard)</div><div style="font-size:20px;font-weight:700;color:#00838f;">${overlap}/${rows} (${(jaccard * 100).toFixed(1)}%)</div></div>
          <div class="card"><div class="card-label">Top-1 Score (BM25 / TF-IDF)</div><div class="card-vals"><span class="val-bm25">${bmTop.toFixed(4)}</span><span class="val-tfidf">${tfTop.toFixed(4)}</span></div></div>
          <div class="card"><div class="card-label">Mean Top-10 Score (BM25 / TF-IDF)</div><div class="card-vals"><span class="val-bm25">${bmAvg.toFixed(4)}</span><span class="val-tfidf">${tfAvg.toFixed(4)}</span></div></div>
        </div>
        <div class="panel">
          <h2>Live Query Comparison: "${data.live.query}"</h2>
          <div style="overflow-x:auto;">
            <table>
              <thead><tr><th>Rank</th><th>Okapi BM25</th><th>TF-IDF</th></tr></thead>
              <tbody>${liveRows}</tbody>
            </table>
          </div>
        </div>`;
    } catch (err) {
      document.getElementById("meta").textContent = "Failed to load evaluation: " + err.message;
    }
  }
  loadEval();
</script>
</body>
</html>
"""


class SearchHandler(BaseHTTPRequestHandler):
    """HTTP request handler for the search UI and JSON API."""

    def log_message(self, format: str, *args) -> None:
        return  # Keep terminal quiet

    def _send_json(self, payload: dict, status: int = 200) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_html(self, html: str, status: int = 200) -> None:
        body = html.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        parsed = urllib.parse.urlparse(self.path)

        if parsed.path == "/":
            body = HTML_PAGE.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        if parsed.path == "/api/topics":
            topics = sorted({d.split("/")[0] for d in (
                doc_id for postings in (STATE["index"] or {}).values() for doc_id in postings
            )})
            self._send_json({"topics": topics})
            return

        if parsed.path == "/evaluation":
            self._send_html(EVALUATION_PAGE)
            return

        if parsed.path == "/api/evaluate":
            if STATE["index"] is None:
                ensure_index()
            rel_path = os.path.abspath("relevance.json")
            if not os.path.isfile(rel_path) or STATE["index"] is None:
                self._send_json({"error": "Index or relevance.json not ready."}, status=400)
                return
            params = urllib.parse.parse_qs(parsed.query)
            live_q = params.get("q", [""])[0].strip()
            medical = params.get("medical", ["true"])[0].lower() == "true"
            topic = params.get("topic", [""])[0].strip() or None
            relevance = load_relevance(rel_path)
            idx = STATE["index"]
            N = STATE["doc_count"]
            top_k = 10
            out = {"medical": medical, "topic": topic or "All"}
            prep_fn = preprocess_medical if medical else preprocess
            if live_q:
                bm_live = search(live_q, idx, N, top_k=top_k, preprocess_fn=prep_fn, model="bm25")
                tf_live = search(live_q, idx, N, top_k=top_k, preprocess_fn=prep_fn, model="tfidf")
                if topic:
                    bm_live = [(d, s) for d, s in bm_live if d.startswith(topic + "/") or d.startswith(topic + "\\")]
                    tf_live = [(d, s) for d, s in tf_live if d.startswith(topic + "/") or d.startswith(topic + "\\")]
                bm_docs = [d for d, _ in bm_live]
                tf_docs = [d for d, _ in tf_live]
                rel_docs = relevance.get(live_q) or list(dict.fromkeys(bm_docs[:5] + tf_docs[:5]))
                live_metrics = {}
                for m_name, docs in (("bm25", bm_docs), ("tfidf", tf_docs)):
                    live_metrics[m_name] = {
                        "precision": precision_at_k(docs, rel_docs, top_k),
                        "recall": recall_at_k(docs, rel_docs, top_k),
                        "f1": f1_at_k(docs, rel_docs, top_k),
                        "ap": average_precision(docs, rel_docs),
                        "mrr": mean_reciprocal_rank({live_q: (docs, rel_docs)}),
                        "ndcg": ndcg_at_k(docs, rel_docs, top_k),
                    }
                out["live"] = {
                    "query": live_q,
                    "ground_truth": live_q in relevance,
                    "metrics": live_metrics,
                    "bm25": [{"doc_id": d, "score": s} for d, s in bm_live],
                    "tfidf": [{"doc_id": d, "score": s} for d, s in tf_live],
                }
            for model_name in ("bm25", "tfidf"):
                results_by_query = {}
                per_query = {}
                for query, relevant in relevance.items():
                    res = search(query, idx, N, top_k=top_k, preprocess_fn=prep_fn, model=model_name)
                    if topic:
                        res = [(d, s) for d, s in res if d.startswith(topic + "/") or d.startswith(topic + "\\")]
                    retrieved = [doc_id for doc_id, _ in res]
                    results_by_query[query] = (retrieved, relevant)
                    per_query[query] = {
                        "precision": precision_at_k(retrieved, relevant, top_k),
                        "recall": recall_at_k(retrieved, relevant, top_k),
                        "f1": f1_at_k(retrieved, relevant, top_k),
                        "ap": average_precision(retrieved, relevant),
                        "ndcg": ndcg_at_k(retrieved, relevant, top_k),
                    }
                n_q = len(per_query) or 1
                out[model_name] = {
                    "num_queries": len(relevance),
                    "top_k": top_k,
                    "map": mean_average_precision(results_by_query),
                    "mrr": mean_reciprocal_rank(results_by_query),
                    "ndcg": sum(m["ndcg"] for m in per_query.values()) / n_q,
                    "precision": sum(m["precision"] for m in per_query.values()) / n_q,
                    "recall": sum(m["recall"] for m in per_query.values()) / n_q,
                    "f1": sum(m["f1"] for m in per_query.values()) / n_q,
                    "per_query": per_query,
                }
            self._send_json(out)
            return

        if parsed.path == "/api/status":
            self._send_json({
                "ready": STATE["index"] is not None,
                "doc_count": STATE["doc_count"],
                "building": STATE["building"],
            })
            return

        if parsed.path == "/api/search":
            params = urllib.parse.parse_qs(parsed.query)
            q = params.get("q", [""])[0].strip()
            if not q or STATE["index"] is None:
                self._send_json({"results": []})
                return

            # Allow per-request overrides of model/medical from the UI.
            m = params.get("model", [STATE["model"]])[0]
            if m in ("tfidf", "bm25"):
                STATE["model"] = m
            med = params.get("medical", [""])[0].lower()
            if med in ("true", "false"):
                STATE["medical"] = (med == "true")

            preprocess_fn = preprocess_medical if STATE["medical"] else preprocess
            phrase = q.startswith('"') and q.endswith('"') and len(q) > 1
            if phrase:
                doc_ids = phrase_search(q[1:-1], STATE["index"], preprocess_fn=preprocess_fn)
                results = []
                for doc_id in doc_ids[:20]:
                    snippet = _read_snippet(doc_id)
                    results.append({"doc_id": doc_id, "score": 1.0, "snippet": snippet})
                self._send_json({"results": results})
                return

            topic = params.get("topic", [""])[0].strip()
            raw_results = search(q, STATE["index"], STATE["doc_count"],
                                 model=STATE["model"], preprocess_fn=preprocess_fn)
            results = []
            for doc_id, score in raw_results:
                if topic and not doc_id.startswith(topic + "/"):
                    continue
                snippet = _read_snippet(doc_id)
                results.append({"doc_id": doc_id, "score": score, "snippet": snippet})
            self._send_json({"results": results})
            return

        if parsed.path == "/api/pdf":
            params = urllib.parse.parse_qs(parsed.query)
            doc_id = params.get("id", [""])[0]
            path = os.path.abspath(os.path.join(CORPUS_DIR, doc_id))
            if not path.startswith(CORPUS_DIR + os.sep) or not os.path.isfile(path):
                self.send_error(404)
                return
            with open(path, "rb") as f:
                data = f.read()
            self.send_response(200)
            self.send_header("Content-Type", "application/pdf")
            self.send_header("Content-Disposition", "inline")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return

        if parsed.path == "/api/doc":
            params = urllib.parse.parse_qs(parsed.query)
            doc_id = params.get("id", [""])[0]
            path = os.path.abspath(os.path.join(CORPUS_DIR, doc_id))
            if not path.startswith(CORPUS_DIR + os.sep) or not os.path.isfile(path):
                self._send_json({"content": "Document not found."}, status=404)
                return
            self._send_json({"content": _extract_text(path)})
            return

        self.send_error(404)

    def do_POST(self) -> None:
        if self.path == "/api/rebuild":
            threading.Thread(target=rebuild_index, daemon=True).start()
            self._send_json({"started": True})
            return
        self.send_error(404)


def _extract_text(path: str, max_pages: int | None = None) -> str:
    if path.lower().endswith(".pdf") and PdfReader is not None:
        try:
            reader = PdfReader(path)
            pages = reader.pages[:max_pages] if max_pages else reader.pages
            return "\n\n".join((p.extract_text() or "") for p in pages).strip()
        except Exception:
            return ""
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            return f.read()
    except Exception:
        return ""


def _read_snippet(doc_id: str, max_len: int = 200) -> str:
    path = os.path.abspath(os.path.join(CORPUS_DIR, doc_id))
    if not path.startswith(CORPUS_DIR + os.sep):
        return ""
    text = " ".join(_extract_text(path, max_pages=1).split())
    return text[:max_len] + ("..." if len(text) > max_len else "")


def main() -> None:
    threading.Thread(target=ensure_index, daemon=True).start()
    server = ThreadingHTTPServer(("127.0.0.1", 0), SearchHandler)
    port = server.server_address[1]
    url = f"http://127.0.0.1:{port}/"
    print(f"IR Search GUI running at {url} (Press Ctrl+C to stop)")
    webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
