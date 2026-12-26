"""Term Weighting + Retrieval subsystem (Vector Space Model).

Computes TF-IDF weights and cosine similarity to rank documents
against a user query. Supports operation on a pre-built index.
"""

import math

from preprocessing import preprocess


def tf_idf(tf, df, N):
    """TF-IDF weight for a term in a document.

    Uses raw term frequency and inverse document frequency:
        weight = tf * log10(N / df)

    Args:
        tf: Term frequency in the document (int).
        df: Document frequency (number of docs containing the term) (int).
        N: Total number of documents in the corpus (int).

    Returns:
        float TF-IDF weight.
    """
    if df <= 0:
        return 0.0
    return tf * math.log10(N / df)


def cosine_similarity(query_vec, doc_vec):
    """Cosine similarity between two sparse vectors (dict term->weight).

    Args:
        query_vec: {term: weight, ...}
        doc_vec: {term: weight, ...}

    Returns:
        float similarity in [0, 1].
    """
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


def search(query, index, N, top_k=10, preprocess_fn=preprocess):
    """Rank documents by cosine similarity to the query.

    Args:
        query: Raw query string.
        index: {term: {doc_id: tf, ...}, ...} inverted index.
        N: Total number of documents in the corpus.
        top_k: Maximum number of results to return.
        preprocess_fn: Function(text) -> list of normalized terms.

    Returns:
        list of (doc_id, score) tuples, sorted descending by score.
    """
    query_terms = preprocess_fn(query)
    # Query term frequencies.
    q_tf = {}
    for term in query_terms:
        q_tf[term] = q_tf.get(term, 0) + 1

    # Document frequencies for query terms.
    df = {term: len(postings) for term, postings in index.items()}

    # Query vector (TF-IDF weighted).
    query_vec = {}
    for term, qtf in q_tf.items():
        dft = df.get(term, 0)
        query_vec[term] = tf_idf(qtf, dft, N)

    # Document vectors restricted to query terms.
    doc_vectors = {}
    for term, qweight in query_vec.items():
        postings = index.get(term, {})
        for doc_id, tf in postings.items():
            dft = df.get(term, 0)
            weight = tf_idf(tf, dft, N)
            doc_vectors.setdefault(doc_id, {})[term] = weight

    # Score each candidate document.
    scores = []
    for doc_id, doc_vec in doc_vectors.items():
        score = cosine_similarity(query_vec, doc_vec)
        if score > 0.0:
            scores.append((doc_id, score))

    scores.sort(key=lambda x: x[1], reverse=True)
    return scores[:top_k]
