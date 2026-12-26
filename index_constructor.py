"""Index Construction module.

Builds an inverted index mapping each term to its postings
({doc_id: term_frequency}) from a corpus of text documents.
Supports saving to and loading from a JSON file so the retrieval
subsystem can operate on a pre-built index.
"""

import json
import os

from preprocessing import preprocess


def build_index(corpus_dir, preprocess_fn=preprocess):
    """Construct an inverted index from all .txt files in corpus_dir.

    Args:
        corpus_dir: Path to folder containing document text files.
        preprocess_fn: Function(text) -> list of normalized terms.

    Returns:
        dict: {term: {doc_id: term_frequency, ...}, ...}
    """
    index = {}
    doc_ids = sorted(
        f for f in os.listdir(corpus_dir) if f.lower().endswith(".txt")
    )

    for doc_id in doc_ids:
        path = os.path.join(corpus_dir, doc_id)
        with open(path, "r", encoding="utf-8", errors="ignore") as fh:
            text = fh.read()
        terms = preprocess_fn(text)
        # Count term frequencies within this document.
        tf = {}
        for term in terms:
            tf[term] = tf.get(term, 0) + 1
        # Merge into the inverted index.
        for term, count in tf.items():
            if term not in index:
                index[term] = {}
            index[term][doc_id] = count

    return index


def save_index(index, path):
    """Persist the inverted index to a JSON file.

    Args:
        index: {term: {doc_id: tf, ...}, ...}
        path: Output file path.
    """
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(index, fh, indent=2, ensure_ascii=False)


def load_index(path):
    """Load a pre-built inverted index from a JSON file.

    Args:
        path: Input JSON file path.

    Returns:
        dict: {term: {doc_id: tf, ...}, ...}
    """
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)
