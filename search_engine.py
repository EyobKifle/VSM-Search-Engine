"""Command-line entry point for the search engine.

Ties together preprocessing, index construction/loading, and VSM
retrieval. Usage:

    python search_engine.py build        # build index.json from corpus/
    python search_engine.py search       # interactive search mode
    python search_engine.py search "query terms"  # single query
    python search_engine.py eval         # evaluation (uses relevance.json)
"""

import os
import sys

from index_constructor import build_index, save_index, load_index
from retrieval import search
from evaluation import evaluate, load_relevance


CORPUS_DIR = "corpus"
INDEX_PATH = "index.json"
RELEVANCE_PATH = "relevance.json"


def cmd_build():
    """Build index.json from the corpus folder."""
    if not os.path.isdir(CORPUS_DIR):
        print(f"Error: corpus directory '{CORPUS_DIR}' not found.")
        sys.exit(1)
    print(f"Building index from '{CORPUS_DIR}' ...")
    index = build_index(CORPUS_DIR)
    save_index(index, INDEX_PATH)
    N = len([f for f in os.listdir(CORPUS_DIR) if f.lower().endswith(".txt")])
    print(f"Indexed {N} documents, {len(index)} unique terms.")
    print(f"Saved index to '{INDEX_PATH}'.")
    return N


def cmd_search(query=None, interactive=False):
    """Run a search query (single or interactive)."""
    if not os.path.isfile(INDEX_PATH):
        print(f"Error: index file '{INDEX_PATH}' not found. Run 'build' first.")
        sys.exit(1)

    index = load_index(INDEX_PATH)
    N = len(set(
        doc_id
        for postings in index.values()
        for doc_id in postings
    ))

    if interactive:
        print(f"Loaded index with {N} documents. Type queries (or 'quit' to exit).")
        while True:
            try:
                q = input("\nQuery> ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if not q or q.lower() in ("quit", "exit"):
                break
            results = search(q, index, N)
            _print_results(results)
        return

    if not query:
        print("Usage: python search_engine.py search \"your query here\"")
        sys.exit(1)

    results = search(query, index, N)
    _print_results(results)


def _load_index():
    """Load the pre-built index and return (index, N)."""
    if not os.path.isfile(INDEX_PATH):
        print(f"Error: index file '{INDEX_PATH}' not found. Run 'build' first.")
        sys.exit(1)
    index = load_index(INDEX_PATH)
    N = len(set(doc_id for postings in index.values() for doc_id in postings))
    return index, N


def cmd_eval(relevance_path=None, top_k=10):
    """Run evaluation over relevance judgments and print metrics."""
    relevance_path = relevance_path or RELEVANCE_PATH
    if not os.path.isfile(relevance_path):
        print(f"Error: relevance file '{relevance_path}' not found.")
        sys.exit(1)
    index, N = _load_index()
    relevance = load_relevance(relevance_path)
    metrics = evaluate(index, N, relevance, top_k=top_k)

    print(f"\nEvaluation over {metrics['num_queries']} queries (top_k={top_k})")
    print(f"{'Query':<42}{'P@k':>7}{'R@k':>7}{'F1@k':>7}{'AP':>7}")
    print("-" * 68)
    for query, m in metrics["per_query"].items():
        print(f"{query[:42]:<42}{m['precision']:>7.3f}{m['recall']:>7.3f}"
              f"{m['f1']:>7.3f}{m['ap']:>7.3f}")
    print("-" * 68)
    print(f"MAP: {metrics['map']:.4f}")
    print(f"MRR: {metrics['mrr']:.4f}")


def _print_results(results):
    """Pretty-print ranked search results."""
    if not results:
        print("No matching documents found.")
        return
    print(f"\n{'Rank':<6}{'Doc ID':<16}{'Score'}")
    print("-" * 34)
    for rank, (doc_id, score) in enumerate(results, start=1):
        print(f"{rank:<6}{doc_id:<16}{score:.4f}")


def main():
    args = sys.argv[1:]
    if not args:
        print("Usage:")
        print("  python search_engine.py build")
        print('  python search_engine.py search "query"')
        print("  python search_engine.py search")
        print("  python search_engine.py eval [relevance_file] [top_k]")
        sys.exit(1)

    command = args[0].lower()
    if command == "build":
        cmd_build()
    elif command == "search":
        query = " ".join(args[1:]) if len(args) > 1 else None
        interactive = query is None
        cmd_search(query=query, interactive=interactive)
    elif command == "eval":
        relevance_path = args[1] if len(args) > 1 else None
        top_k = int(args[2]) if len(args) > 2 else 10
        cmd_eval(relevance_path=relevance_path, top_k=top_k)
    else:
        print(f"Unknown command: {command}")
        sys.exit(1)


if __name__ == "__main__":
    main()
