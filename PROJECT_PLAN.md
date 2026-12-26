 IR Group Project 2 — Implementation Plan

Project: Search Engine Components Development  
Deadline: December 27, 2026  
Corpus size:** 100+ documents  
Working directory:** `C:\Users\eyobk\OneDrive\Desktop\IR Assignment 2`



1. Chosen Components

Three modules will be implemented to satisfy the "at least two distinct modules" requirement:

| Module | Responsibility |
|--------|--------------|
| **Preprocessing / Conflation** | Tokenization, stopword removal, stemming/conflation |
| **Index Construction** | Build inverted index mapping terms → postings (doc ID, term frequency) |
| **Term Weighting + Retrieval (VSM)** | TF-IDF weighting, cosine similarity, ranked result retrieval |

Retrieval model: **Vector Space Model (TF·IDF + cosine similarity)**.

## 2. Tech Stack

- Language: **Python 3** (standard library only; optional `nltk` for stemming if available, otherwise a lightweight custom Porter-like stemmer)
- Index format: JSON file (`index.json`) mapping term → {doc_id: tf}
- Corpus: 100+ plain-text documents in `corpus/` folder
- CLI interface: `python search_engine.py`
- Report: Markdown/Word/PDF with sections per assignment

## 3. Project Structure

```
IR Assignment 2/
├── corpus/                 # 100+ text documents (doc_001.txt ... doc_100.txt)
├── index.json              # Pre-built inverted index (output of index module)
├── preprocessing.py        # Module 1: tokenization, stopwords, stemming
├── index_constructor.py    # Module 2: build inverted index from corpus
├── retrieval.py            # Module 3: TF-IDF weighting + VSM search
├── search_engine.py        # CLI entry point tying modules together
├── requirements.txt        # Python dependencies
├── README.md               # How to run
└── report/                 # Project report (per required structure)
    ├── 1_Introduction.md
    ├── 2_Flowchart.md
    ├── 3_System_Description.md
    └── 4_Interface_Screenshots_Code.md
```

## 4. Module Designs

### Module 1 — Preprocessing / Conflation (`preprocessing.py`)
**Inputs:** raw document text, stopword list  
**Outputs:** normalized token list per document

Functions:
- `tokenize(text) -> list[str]` — lowercase, split on whitespace/punctuation
- `remove_stopwords(tokens, stopwords) -> list[str]`
- `stem(token) -> str` — conflation (suffix stripping / Porter-lite)
- `preprocess(text) -> list[str]` — full pipeline

### Module 2 — Index Construction (`index_constructor.py`)
**Inputs:** corpus folder path, preprocess function  
**Outputs:** `index.json` — `{term: {doc_id: tf, ...}, ...}`

Functions:
- `build_index(corpus_dir) -> dict`
- `save_index(index, path)`
- `load_index(path) -> dict` (supports "pre-built index" option)

### Module 3 — Term Weighting + Retrieval (`retrieval.py`)
**Inputs:** index, query string, preprocess function  
**Outputs:** ranked list of (doc_id, score)

Functions:
- `tf_idf(tf, df, N) -> float`
- `cosine_similarity(query_vec, doc_vec) -> float`
- `search(query, index, top_k=10) -> list[(doc_id, score)]`

### Entry Point (`search_engine.py`)
- Load corpus + index
- Accept user query via CLI
- Preprocess query, score documents, print ranked results

## 5. Data Flow (for flowchart)

```
Corpus files → Preprocessing (tokens) → Index Construction → index.json
                                              │
                                              ▼
Query input → Preprocessing (query tokens) → Retrieval (TF-IDF + cosine) → Ranked results
```

## 6. Report Structure (per assignment)

| Section | Content |
|---------|---------|
| 1. Introduction | Objective, retrieval model (VSM/TF-IDF), scope |
| 2. Flowchart | Control/data flow diagrams for loading index, query processing, scoring, results |
| 3. System Description | Module I/O, data structures, assumptions (index format, tokenization, stopwords, stemming, cosine formula) |
| 4. Interface & Code | Annotated screenshots/cli runs + complete commented source code |

## 7. Timeline (before Dec 27, 2026)

- **Week 1:** Corpus collection (100+ docs), preprocessing module, index constructor
- **Week 2:** TF-IDF weighting, VSM retrieval, CLI integration, testing
- **Week 3:** Report writing, screenshots, final review, submission

## 8. Deliverables Checklist

- [ ] 100+ corpus documents loaded
- [ ] ≥2 distinct modules implemented
- [ ] Pre-built index loadable (`index.json`)
- [ ] CLI search returns ranked results
- [ ] Report with all 4 required sections
- [ ] Annotated screenshots of test runs
- [ ] Complete, well-commented source code
