"""Term Weighting + Retrieval subsystem.

Supports two retrieval models:
- Vector Space Model with TF-IDF weighting and cosine similarity.
- BM25 ranking (term-frequency saturation + document-length normalization).

Also supports phrase search when a positional index is provided.
"""

import math

from preprocessing import preprocess, preprocess_medical


def tf_idf(tf, df, N):
    """TF-IDF weight for a term in a document.

    weight = tf * log10(N / df)
    """
    if df <= 0:
        return 0.0
    return tf * math.log10(N / df)


def cosine_similarity(query_vec, doc_vec):
    """Cosine similarity between two sparse vectors (dict term->weight)."""
    dot = 0.0
    for term, qw in query_vec.items():
        dw = doc_vec.get(term)
        if dw is not None:
            dot += qw * dw

    q_norm = math.sqrt(sum(w * w for w in query_vec.values()))
    d_norm = math.sqrt(sum(w * w for w in doc_vec.values()))

    if q_norm == 0.0 or d_norm == 0.0:
        return 0.0
    return dot / (q_norm * d_norm)


def bm25(tf, df, N, doc_len, avgdl, k1=1.5, b=0.75):
    """BM25 score for a term in a document.

    score = idf * (tf * (k1 + 1)) / (tf + k1 * (1 - b + b * doc_len / avgdl))
    where idf = log((N - df + 0.5) / (df + 0.5) + 1)
    """
    if df <= 0:
        return 0.0
    idf = math.log((N - df + 0.5) / (df + 0.5) + 1.0)
    denom = tf + k1 * (1 - b + b * (doc_len / avgdl))
    if denom <= 0:
        return 0.0
    return idf * (tf * (k1 + 1)) / denom


def _doc_lengths(index):
    """Total indexed terms per document (for BM25 length normalization)."""
    lengths = {}
    for term, postings in index.items():
        for doc_id, val in postings.items():
            # val is tf (int) or positions (list). Count occurrences.
            count = len(val) if isinstance(val, list) else val
            lengths[doc_id] = lengths.get(doc_id, 0) + count
    return lengths


def search(query, index, N, top_k=10, preprocess_fn=preprocess, model="tfidf"):
    """Rank documents by similarity to the query.

    Args:
        query: Raw query string.
        index: {term: {doc_id: tf or [positions], ...}} inverted index.
        N: Total number of documents in the corpus.
        top_k: Maximum number of results to return.
        preprocess_fn: Function(text) -> list of normalized terms.
        model: "tfidf" (default) or "bm25".

    Returns:
        list of (doc_id, score) tuples, sorted descending by score.
    """
    query_terms = preprocess_fn(query)
    q_tf = {}
    for term in query_terms:
        q_tf[term] = q_tf.get(term, 0) + 1

    df = {term: len(postings) for term, postings in index.items()}

    if model == "bm25":
        doc_lengths = _doc_lengths(index)
        avgdl = (sum(doc_lengths.values()) / len(doc_lengths)) if doc_lengths else 0.0
        k1, b = 1.5, 0.75

        # BM25 accumulates per-document scores across query terms.
        scores = {}
        for term, qtf in q_tf.items():
            dft = df.get(term, 0)
            postings = index.get(term, {})
            for doc_id, val in postings.items():
                tf = len(val) if isinstance(val, list) else val
                dl = doc_lengths.get(doc_id, 0)
                scores[doc_id] = scores.get(doc_id, 0.0) + bm25(
                    tf, dft, N, dl, avgdl, k1=k1, b=b
                )

        results = [(doc_id, score) for doc_id, score in scores.items() if score > 0.0]
        results.sort(key=lambda x: x[1], reverse=True)
        return results[:top_k]

    # --- TF-IDF + cosine similarity ---
    query_vec = {}
    for term, qtf in q_tf.items():
        dft = df.get(term, 0)
        query_vec[term] = tf_idf(qtf, dft, N)

    doc_vectors = {}
    for term, qweight in query_vec.items():
        postings = index.get(term, {})
        for doc_id, val in postings.items():
            dft = df.get(term, 0)
            tf = len(val) if isinstance(val, list) else val
            weight = tf_idf(tf, dft, N)
            doc_vectors.setdefault(doc_id, {})[term] = weight

    scores = []
    for doc_id, doc_vec in doc_vectors.items():
        score = cosine_similarity(query_vec, doc_vec)
        if score > 0.0:
            scores.append((doc_id, score))

    scores.sort(key=lambda x: x[1], reverse=True)
    return scores[:top_k]


def phrase_search(phrase, index, preprocess_fn=preprocess, max_gap=0):
    """Find documents containing all phrase terms in order (optional gap).

    Requires a positional index (term -> {doc_id: [positions, ...]}) for
    ordered matching. If the index stores term frequencies (ints) instead,
    falls back to an AND-match (documents containing every term).

    Args:
        phrase: Raw phrase string.
        index: Inverted index (positional or TF).
        preprocess_fn: Function(text) -> list of normalized terms.
        max_gap: Max allowed intervening terms between adjacent phrase terms
                 (0 = exact adjacency). Only used for positional index.

    Returns:
        list of doc_id strings matching the phrase.
    """
    terms = preprocess_fn(phrase)
    if not terms:
        return []

    # Detect whether the index is positional (values are position lists).
    sample = next(iter(index.values()), {})
    first_val = next(iter(sample.values()), None)
    positional = isinstance(first_val, list)

    if not positional:
        # Fallback: AND-match — docs containing every phrase term.
        candidates = None
        for term in terms:
            postings = index.get(term, {})
            doc_set = set(postings.keys())
            candidates = doc_set if candidates is None else (candidates & doc_set)
            if not candidates:
                break
        return sorted(candidates) if candidates else []

    # --- Positional ordered matching ---
    first_postings = index.get(terms[0], {})
    candidates = set(first_postings.keys())

    for term in terms[1:]:
        postings = index.get(term, {})
        next_candidates = set()
        for doc_id in candidates:
            if doc_id not in postings:
                continue
            first_positions = first_postings[doc_id]
            term_positions = postings[doc_id]
            found = False
            for p1 in first_positions:
                for p2 in term_positions:
                    if p2 > p1 and (p2 - p1 - 1) <= max_gap:
                        found = True
                        break
                if found:
                    break
            if found:
                next_candidates.add(doc_id)
        candidates = next_candidates
        first_postings = {d: postings[d] for d in candidates if d in postings}
        if not candidates:
            break

    return sorted(candidates)
