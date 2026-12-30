"""Evaluation module for the search engine.

Computes standard IR metrics (precision/recall/F1 at k, Average Precision,
and Mean Reciprocal Rank) over a set of queries with known relevance
judgments, using a pre-built inverted index.

Relevance judgments are provided as a JSON file mapping a query string to
a list of relevant document IDs, e.g.:

    {
        "information retrieval ranking": ["doc_001.txt", "doc_002.txt"],
        "tf idf cosine similarity": ["doc_004.txt", "doc_005.txt"]
    }
"""

import json
import math

from retrieval import search


def precision_at_k(retrieved, relevant, k):
    """Precision@k: fraction of retrieved (top-k) docs that are relevant."""
    relevant_set = set(relevant)
    retrieved_k = retrieved[:k]
    if len(retrieved_k) == 0:
        return 0.0
    hits = sum(1 for doc in retrieved_k if doc in relevant_set)
    return hits / len(retrieved_k)


def recall_at_k(retrieved, relevant, k):
    """Recall@k: fraction of all relevant docs found in the top-k."""
    relevant_set = set(relevant)
    if len(relevant_set) == 0:
        return 0.0
    retrieved_k = retrieved[:k]
    hits = sum(1 for doc in retrieved_k if doc in relevant_set)
    return hits / len(relevant_set)


def f1_at_k(retrieved, relevant, k):
    """F1@k: harmonic mean of precision@k and recall@k."""
    p = precision_at_k(retrieved, relevant, k)
    r = recall_at_k(retrieved, relevant, k)
    if p + r == 0:
        return 0.0
    return 2 * p * r / (p + r)


def average_precision(retrieved, relevant):
    """Average Precision (AP): mean precision at each relevant hit."""
    relevant_set = set(relevant)
    if len(relevant_set) == 0:
        return 0.0
    hits = 0
    precisions = []
    for rank, doc in enumerate(retrieved, start=1):
        if doc in relevant_set:
            hits += 1
            precisions.append(hits / rank)
    if not precisions:
        return 0.0
    return sum(precisions) / len(precisions)


def mean_average_precision(results_by_query):
    """MAP: mean of per-query Average Precision."""
    aps = [average_precision(r, rel) for r, rel in results_by_query.values()]
    return sum(aps) / len(aps) if aps else 0.0


def mean_reciprocal_rank(results_by_query):
    """MRR: mean reciprocal rank of the first relevant document."""
    rr = []
    for retrieved, relevant in results_by_query.values():
        relevant_set = set(relevant)
        rank = None
        for i, doc in enumerate(retrieved, start=1):
            if doc in relevant_set:
                rank = i
                break
        rr.append(1.0 / rank if rank else 0.0)
    return sum(rr) / len(rr) if rr else 0.0


def dcg_at_k(retrieved, relevant, k):
    """Discounted Cumulative Gain at k (binary relevance)."""
    relevant_set = set(relevant)
    dcg = 0.0
    for i, doc in enumerate(retrieved[:k], start=1):
        if doc in relevant_set:
            dcg += 1.0 / math.log2(i + 1)
    return dcg


def idcg_at_k(relevant, k):
    """Ideal DCG at k (all relevant docs ranked first)."""
    relevant_set = set(relevant)
    n_rel = min(len(relevant_set), k)
    dcg = 0.0
    for i in range(1, n_rel + 1):
        dcg += 1.0 / math.log2(i + 1)
    return dcg


def ndcg_at_k(retrieved, relevant, k):
    """Normalized Discounted Cumulative Gain at k."""
    ideal = idcg_at_k(relevant, k)
    if ideal == 0:
        return 0.0
    return dcg_at_k(retrieved, relevant, k) / ideal


def evaluate(index, N, relevance, top_k=10):
    """Run queries and compute metrics.

    Args:
        index: {term: {doc_id: tf, ...}} inverted index.
        N: total number of documents.
        relevance: {query: [relevant_doc_ids, ...]}.
        top_k: number of results to retrieve per query.

    Returns:
        dict with per-query metrics and MAP/MRR aggregates.
    """
    results_by_query = {}
    per_query = {}

    for query, relevant in relevance.items():
        results = search(query, index, N, top_k=top_k)
        retrieved = [doc_id for doc_id, _ in results]
        results_by_query[query] = (retrieved, relevant)
        per_query[query] = {
            "precision": precision_at_k(retrieved, relevant, top_k),
            "recall": recall_at_k(retrieved, relevant, top_k),
            "f1": f1_at_k(retrieved, relevant, top_k),
            "ap": average_precision(retrieved, relevant),
            "ndcg": ndcg_at_k(retrieved, relevant, top_k),
        }

    ndcgs = [m["ndcg"] for m in per_query.values()]

    return {
        "num_queries": len(relevance),
        "top_k": top_k,
        "map": mean_average_precision(results_by_query),
        "mrr": mean_reciprocal_rank(results_by_query),
        "ndcg": sum(ndcgs) / len(ndcgs) if ndcgs else 0.0,
        "per_query": per_query,
    }


def load_relevance(path):
    """Load a JSON relevance file.

    Args:
        path: JSON file path mapping query -> [relevant doc IDs].

    Returns:
        dict: {query: [doc_id, ...], ...}
    """
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)
