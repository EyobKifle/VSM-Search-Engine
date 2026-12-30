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
  .controls-row {
    display: flex;
    flex-wrap: wrap;
    gap: 14px 20px;
    align-items: center;
    width: 100%;
    margin-top: 8px;
    padding-left: 206px;
    font-size: 13px;
    color: var(--muted);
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
    font-size: 13px;
    color: var(--muted);
    margin-bottom: 20px;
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
    font-size: 12px;
    color: var(--muted);
    margin-top: 4px;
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
     <div class="controls-row" id="controlsRow" style="display:none;">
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
    document.body.classList.remove("has-results");
    document.getElementById("controlsRow").style.display = "none";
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

  function highlightTerms(text, query) {
    let html = escapeHtml(text);
    const terms = [...new Set(query.match(/\w+/g) || [])].filter(t => t.length > 1);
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

  function renderResults() {
    const modelLabel = document.getElementById("modelSel").value.toUpperCase();
    if (!lastResults.length) {
      mainContent.innerHTML = `<div class="results-meta">No results found for <b>${escapeHtml(lastQuery)}</b> (${modelLabel}).</div>`;
      return;
    }
    let html = `<div class="results-meta">About ${lastResults.length} results &middot; Model: <b>${modelLabel}</b></div>`;
    for (const item of lastResults) {
      html += `
        <div class="result-card">
          <div class="result-header">
            <a class="result-title" onclick="openDoc('${escapeHtml(item.doc_id)}')">${escapeHtml(item.doc_id)}</a>
            ${getTopicBadge(item.doc_id)}
          </div>
          <div class="result-snippet">${highlightTerms(item.snippet, lastQuery)}</div>
          <div class="result-score">Score: ${item.score.toFixed(4)}</div>
        </div>`;
    }
    mainContent.innerHTML = html;
  }

  async function openDoc(docId) {
    const res = await fetch(`/api/doc?id=${encodeURIComponent(docId)}`);
    const data = await res.json();
    mainContent.innerHTML = `
      <div class="doc-view">
        <a class="back-link" onclick="renderResults()">&larr; Back to results</a>
        <div class="doc-header">
          <h2 class="doc-title">${escapeHtml(docId)}</h2>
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

        if parsed.path == "/api/doc":
            params = urllib.parse.parse_qs(parsed.query)
            doc_id = os.path.basename(params.get("id", [""])[0])
            path = os.path.join(CORPUS_DIR, doc_id)
            if not os.path.isfile(path):
                self._send_json({"content": "Document not found."}, status=404)
                return
            with open(path, "r", encoding="utf-8", errors="replace") as f:
                self._send_json({"content": f.read()})
            return

        self.send_error(404)

    def do_POST(self) -> None:
        if self.path == "/api/rebuild":
            threading.Thread(target=rebuild_index, daemon=True).start()
            self._send_json({"started": True})
            return
        self.send_error(404)


def _read_snippet(doc_id: str, max_len: int = 200) -> str:
    path = os.path.join(CORPUS_DIR, os.path.basename(doc_id))
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            text = " ".join(f.read().split())
        return text[:max_len] + ("..." if len(text) > max_len else "")
    except Exception:
        return ""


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
