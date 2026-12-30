"""Index Construction module.

Builds an inverted index mapping each term to its postings
({doc_id: term_frequency}) from a corpus of text documents.
Supports .txt and .pdf files, recursively across topic subfolders.
Optionally builds a positional index ({term: {doc_id: [positions]}})
for phrase/proximity search.
Supports saving to and loading from a JSON file so the retrieval
subsystem can operate on a pre-built index.

Problematic/unreadable PDFs are skipped (with a warning) so a single
bad file cannot hang the entire build.
"""

import json
import os
import sys

try:
    from pypdf import PdfReader
except Exception:  # pragma: no cover - fallback to legacy PyPDF2
    from PyPDF2 import PdfReader

from preprocessing import preprocess, preprocess_medical

INDEXABLE_EXTENSIONS = (".txt", ".pdf")


def _pdf_extract_worker(path, out):
    """Extract PDF text into the shared ``out`` list (runs in a thread)."""
    try:
        reader = PdfReader(path)
        parts = []
        for page in reader.pages:
            try:
                parts.append(page.extract_text() or "")
            except Exception:
                parts.append("")
        out.append("\n".join(parts))
    except Exception:
        out.append("")


def _extract_pdf_text(path, timeout=25):
    """Extract text from a PDF with a per-file timeout.

    Runs extraction in a daemon thread so a malformed/hanging PDF cannot
    block the whole build. Returns "" on failure/timeout.
    """
    import threading

    out = []
    proc = threading.Thread(target=_pdf_extract_worker, args=(path, out), daemon=True)
    proc.start()
    proc.join(timeout)
    if proc.is_alive():
        print(f"Warning: timeout extracting '{path}', skipping file.", file=sys.stderr)
        return ""
    return out[0] if out else ""


def _extract_text(path):
    """Extract text from a .txt or .pdf file."""
    ext = os.path.splitext(path)[1].lower()
    if ext == ".txt":
        with open(path, "r", encoding="utf-8", errors="ignore") as fh:
            return fh.read()
    if ext == ".pdf":
        return _extract_pdf_text(path)
    return ""


def build_index(corpus_dir, preprocess_fn=preprocess, positional=False):
    """Construct an inverted index from all .txt/.pdf files in corpus_dir.

    Walks topic subfolders recursively. Document IDs are relative paths
    from corpus_dir (e.g. "01_Maternal_Health_and_Childbirth/file.pdf")
    so files in different topics never collide.

    Args:
        corpus_dir: Path to folder containing document text/PDF files.
        preprocess_fn: Function(text) -> list of normalized terms.
        positional: If True, store term positions per document for phrase search.

    Returns:
        dict: {term: {doc_id: tf, ...}, ...} or
              {term: {doc_id: [positions, ...]}, ...} when positional=True.
    """
    index = {}
    doc_paths = []
    for root, _dirs, files in os.walk(corpus_dir):
        for fname in files:
            if fname.lower().endswith(INDEXABLE_EXTENSIONS):
                doc_paths.append(os.path.join(root, fname))

    doc_paths.sort()

    for path in doc_paths:
        doc_id = os.path.relpath(path, corpus_dir).replace(os.sep, "/")
        text = _extract_text(path)
        if not text.strip():
            print(f"Warning: no extractable text in '{doc_id}' "
                  f"(scanned/image-only PDF?) skipping for indexing.",
                  file=sys.stderr)
            continue
        terms = preprocess_fn(text)
        if positional:
            positions = {}
            for pos, term in enumerate(terms):
                positions.setdefault(term, []).append(pos)
            for term, pos_list in positions.items():
                if term not in index:
                    index[term] = {}
                index[term][doc_id] = pos_list
        else:
            tf = {}
            for term in terms:
                tf[term] = tf.get(term, 0) + 1
            for term, count in tf.items():
                if term not in index:
                    index[term] = {}
                index[term][doc_id] = count

    return index


def save_index(index, path):
    """Persist the inverted index to a JSON file.

    Args:
        index: {term: {doc_id: tf or [positions], ...}, ...}
        path: Output file path.
    """
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(index, fh, indent=2, ensure_ascii=False)


def load_index(path):
    """Load a pre-built inverted index from a JSON file.

    Args:
        path: Input JSON file path.

    Returns:
        dict: {term: {doc_id: tf or [positions], ...}, ...}
    """
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def count_documents(corpus_dir):
    """Count indexable documents (.txt/.pdf) recursively under corpus_dir."""
    count = 0
    for root, _dirs, files in os.walk(corpus_dir):
        for fname in files:
            if fname.lower().endswith(INDEXABLE_EXTENSIONS):
                count += 1
    return count
