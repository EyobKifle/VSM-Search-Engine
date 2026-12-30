"""Command-line entry point for the search engine.

Ties together preprocessing, index construction/loading, BM25/TF-IDF
retrieval, phrase search, and evaluation.

Usage:

    python search_engine.py build
    python search_engine.py search "query terms"          # TF-IDF (default)
    python search_engine.py search "query terms" bm25      # BM25 ranking
    python search_engine.py search "phrase" phrase         # phrase search
    python search_engine.py search                         # interactive mode
    python search_engine.py eval                           # evaluation (relevance.json)
    python search_engine.py eval relevance.json 10 bm25    # eval with BM25
"""

import os
import sys
import math

from index_constructor import build_index, save_index, load_index, count_documents
from retrieval import search, phrase_search
from evaluation import load_relevance
from preprocessing import preprocess, preprocess_medical, STOPWORDS, MEDICAL_STOPWORDS


CORPUS_DIR = "corpus"
INDEX_PATH = "index.json"
RELEVANCE_PATH = "relevance.json"


def _load_index():
    """Load the pre-built index and return (index, N)."""
    if not os.path.isfile(INDEX_PATH):
        print(f"Error: index file '{INDEX_PATH}' not found. Run 'build' first.")
        sys.exit(1)
    index = load_index(INDEX_PATH)
    N = len(set(doc_id for postings in index.values() for doc_id in postings))
    return index, N


def _safe(text):
    """Sanitize text for console output (replace non-encodable chars)."""
    if text is None:
        return ""
    if not isinstance(text, str):
        text = str(text)
    return text.encode(sys.stdout.encoding or "utf-8", errors="replace").decode(
        sys.stdout.encoding or "utf-8", errors="replace"
    )


def _snippet(doc_id, query_terms, max_len=200):
    """Return a query-term-in-context snippet for a document."""
    path = os.path.join(CORPUS_DIR, doc_id)
    if not os.path.isfile(path):
        return ""
    ext = os.path.splitext(path)[1].lower()
    try:
        if ext == ".txt":
            with open(path, "r", encoding="utf-8", errors="ignore") as fh:
                text = fh.read()
        elif ext == ".pdf":
            try:
                from pypdf import PdfReader
            except Exception:
                from PyPDF2 import PdfReader
            reader = PdfReader(path)
            text = "\n".join((pg.extract_text() or "") for pg in reader.pages)
        else:
            return ""
    except Exception:
        return ""

    text = " ".join(text.split())
    lower = text.lower()
    # Find the earliest occurrence of any query term.
    best_idx = None
    for term in query_terms:
        idx = lower.find(term.lower())
        if idx != -1 and (best_idx is None or idx < best_idx):
            best_idx = idx
    if best_idx is None:
        return text[:max_len] + ("..." if len(text) > max_len else "")
    start = max(0, best_idx - max_len // 2)
    end = min(len(text), best_idx + max_len // 2)
    snippet = text[start:end]
    if start > 0:
        snippet = "..." + snippet
    if end < len(text):
        snippet = snippet + "..."
    return snippet


def cmd_build(medical=False):
    """Build index.json from the corpus folder."""
    if not os.path.isdir(CORPUS_DIR):
        print(f"Error: corpus directory '{CORPUS_DIR}' not found.")
        sys.exit(1)
    preprocess_fn = preprocess_medical if medical else preprocess
    print(f"Building index from '{CORPUS_DIR}' ...")
    index = build_index(CORPUS_DIR, preprocess_fn=preprocess_fn)
    save_index(index, INDEX_PATH)
    N = count_documents(CORPUS_DIR)
    print(f"Indexed {N} documents, {len(index)} unique terms.")
    print(f"Saved index to '{INDEX_PATH}'.")
    return N


def cmd_search(query=None, interactive=False, model="tfidf", medical=False, phrase=False):
    """Run a search query (single or interactive)."""
    if not os.path.isfile(INDEX_PATH):
        print(f"Error: index file '{INDEX_PATH}' not found. Run 'build' first.")
        sys.exit(1)

    index = load_index(INDEX_PATH)
    N = len(set(doc_id for postings in index.values() for doc_id in postings))
    preprocess_fn = preprocess_medical if medical else preprocess

    if phrase and not interactive:
        # Phrase search: terms must appear in order.
        doc_ids = phrase_search(query, index, preprocess_fn=preprocess_fn)
        if not doc_ids:
            print("No matching documents found.")
            return
        print(f"\nPhrase: \"{query}\" -> {len(doc_ids)} document(s)")
        print("-" * 40)
        for rank, doc_id in enumerate(doc_ids, start=1):
            print(f"{rank:<6}{doc_id}")
        return

    if interactive:
        print(f"Loaded index with {N} documents (model={model}, medical={medical}).")
        print("Type queries (or 'quit' to exit).")
        print("Prefix a query with '\"' for phrase search, e.g. \"maternal health\"")
        while True:
            try:
                q = input("\nQuery> ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if not q or q.lower() in ("quit", "exit"):
                break
            is_phrase = q.startswith('"') and q.endswith('"') and len(q) > 1
            if is_phrase:
                doc_ids = phrase_search(q[1:-1], index, preprocess_fn=preprocess_fn)
                print(f"Phrase matches: {len(doc_ids)}")
                for doc_id in doc_ids[:10]:
                    print("  ", _safe(doc_id))
            else:
                results = search(q, index, N, model=model, preprocess_fn=preprocess_fn)
                _print_results(results, query_terms=preprocess_fn(q))
        return

    if not query:
        print("Usage:")
        print('  python search_engine.py search "query" [tfidf|bm25]')
        print('  python search_engine.py search "phrase" phrase')
        print("  python search_engine.py search")
        sys.exit(1)

    results = search(query, index, N, model=model, preprocess_fn=preprocess_fn)
    query_terms = preprocess_fn(query)
    _print_results(results, query_terms=query_terms)


def _load_index_for_eval():
    if not os.path.isfile(INDEX_PATH):
        print(f"Error: index file '{INDEX_PATH}' not found. Run 'build' first.")
        sys.exit(1)
    index = load_index(INDEX_PATH)
    N = len(set(doc_id for postings in index.values() for doc_id in postings))
    return index, N


def cmd_eval(relevance_path=None, top_k=10, model="tfidf", medical=False):
    """Run evaluation over relevance judgments and print metrics."""
    relevance_path = relevance_path or RELEVANCE_PATH
    if not os.path.isfile(relevance_path):
        print(f"Error: relevance file '{relevance_path}' not found.")
        sys.exit(1)
    index, N = _load_index_for_eval()
    preprocess_fn = preprocess_medical if medical else preprocess

    # Temporarily bind the chosen model + preprocess into evaluate via a wrapper.
    from retrieval import search as _search
    relevance = load_relevance(relevance_path)

    results_by_query = {}
    per_query = {}
    for query, relevant in relevance.items():
        results = _search(query, index, N, model=model, preprocess_fn=preprocess_fn)
        retrieved = [doc_id for doc_id, _ in results]
        results_by_query[query] = (retrieved, relevant)
        per_query[query] = {
            "precision": _p_at_k(retrieved, relevant, top_k),
            "recall": _r_at_k(retrieved, relevant, top_k),
            "f1": _f1_at_k(retrieved, relevant, top_k),
            "ap": _ap(retrieved, relevant),
            "ndcg": _ndcg(retrieved, relevant, top_k),
        }

    ndcgs = [m["ndcg"] for m in per_query.values()]
    aps = [_ap(r, rel) for r, rel in results_by_query.values()]
    mrrs = []
    for retrieved, relevant in results_by_query.values():
        rel_set = set(relevant)
        rank = next((i for i, d in enumerate(retrieved, 1) if d in rel_set), None)
        mrrs.append(1.0 / rank if rank else 0.0)

    print(f"\nEvaluation over {len(relevance)} queries (top_k={top_k}, model={model}, medical={medical})")
    print(f"{'Query':<42}{'P@k':>7}{'R@k':>7}{'F1@k':>7}{'AP':>7}{'NDCG':>7}")
    print("-" * 82)
    for query, m in per_query.items():
        print(f"{query[:42]:<42}{m['precision']:>7.3f}{m['recall']:>7.3f}"
              f"{m['f1']:>7.3f}{m['ap']:>7.3f}{m['ndcg']:>7.3f}")
    print("-" * 82)
    print(f"MAP : {sum(aps) / len(aps) if aps else 0:.4f}")
    print(f"MRR : {sum(mrrs) / len(mrrs) if mrrs else 0:.4f}")
    print(f"NDCG: {sum(ndcgs) / len(ndcgs) if ndcgs else 0:.4f}")


def _p_at_k(retrieved, relevant, k):
    rel_set = set(relevant)
    rk = retrieved[:k]
    return sum(1 for d in rk if d in rel_set) / len(rk) if rk else 0.0


def _r_at_k(retrieved, relevant, k):
    rel_set = set(relevant)
    if not rel_set:
        return 0.0
    rk = retrieved[:k]
    return sum(1 for d in rk if d in rel_set) / len(rel_set)


def _f1_at_k(retrieved, relevant, k):
    p = _p_at_k(retrieved, relevant, k)
    r = _r_at_k(retrieved, relevant, k)
    return 2 * p * r / (p + r) if (p + r) else 0.0


def _ap(retrieved, relevant):
    rel_set = set(relevant)
    if not rel_set:
        return 0.0
    hits = 0
    precs = []
    for i, doc in enumerate(retrieved, 1):
        if doc in rel_set:
            hits += 1
            precs.append(hits / i)
    return sum(precs) / len(precs) if precs else 0.0


def _ndcg(retrieved, relevant, k):
    rel_set = set(relevant)
    if not rel_set:
        return 0.0
    dcg = sum(1.0 / math.log2(i + 1) for i, d in enumerate(retrieved[:k], 1) if d in rel_set)
    n_rel = min(len(rel_set), k)
    idcg = sum(1.0 / math.log2(i + 1) for i in range(1, n_rel + 1))
    return dcg / idcg if idcg else 0.0


def _print_results(results, query_terms=None):
    """Pretty-print ranked search results with snippets."""
    if not results:
        print("No matching documents found.")
        return
    print(f"\n{'Rank':<6}{'Doc ID':<46}{'Score'}")
    print("-" * 70)
    for rank, (doc_id, score) in enumerate(results, start=1):
        snip = _snippet(doc_id, query_terms or []) if query_terms else ""
        print(f"{_safe(rank):<6}{_safe(doc_id):<46}{_safe(f'{score:.4f}')}")
        if snip:
            print(f"{_safe(''):<6}  {_safe(snip)}")


def main():
    args = sys.argv[1:]
    if not args:
        print("Usage:")
        print("  python search_engine.py build [medical]")
        print('  python search_engine.py search "query" [tfidf|bm25] [medical]')
        print('  python search_engine.py search "phrase" phrase [medical]')
        print("  python search_engine.py search [medical]")
        print("  python search_engine.py eval [relevance_file] [top_k] [tfidf|bm25] [medical]")
        sys.exit(1)

    command = args[0].lower()
    rest = args[1:]

    def _flag(flags):
        return any(f in rest for f in flags)

    if command == "build":
        cmd_build(medical=_flag(["medical"]))
    elif command == "search":
        model = "tfidf"
        medical = _flag(["medical"])
        phrase = _flag(["phrase"])
        remaining = [a for a in rest if a not in ("tfidf", "bm25", "medical", "phrase")]
        for a in rest:
            if a in ("tfidf", "bm25"):
                model = a
        query = " ".join(remaining) if remaining else None
        interactive = query is None
        cmd_search(query=query, interactive=interactive, model=model,
                   medical=medical, phrase=phrase)
    elif command == "eval":
        relevance_path = rest[0] if len(rest) > 0 and not rest[0].isdigit() else None
        top_k = int(rest[1]) if len(rest) > 1 and rest[1].isdigit() else (
            int(rest[0]) if len(rest) > 0 and rest[0].isdigit() else 10)
        model = "tfidf"
        medical = _flag(["medical"])
        for a in rest:
            if a in ("tfidf", "bm25"):
                model = a
        cmd_eval(relevance_path=relevance_path, top_k=top_k, model=model, medical=medical)
    else:
        print(f"Unknown command: {command}")
        sys.exit(1)


if __name__ == "__main__":
    main()
