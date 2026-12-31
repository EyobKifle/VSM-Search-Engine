"""Generate flowcharts for the IR project.

Outputs:
  flowchart.png / flowchart.mmd                 (overall system flow)
  flowchart_index_construction.png / .mmd       (2.2 Index Construction flow)

Usage: python generate_flowchart.py
"""

DOT_OVERALL = r"""
digraph IRFlow {
    rankdir=TB;
    node [shape=box, style="rounded,filled", fillcolor="#e8f4f8", fontname="Helvetica"];
    edge [fontname="Helvetica", fontsize=10];

    corpus [label="MEDICAL DOCUMENT COLLECTION", fillcolor="#ffe0b2"];
    ic [label="Index Construction"];
    ext [label="PDF/TXT Text Extraction"];
    pre [label="Preprocessing"];
    tok [label="Tokenization and Stopwords"];
    stem [label="Porter Stemming"];
    inv [label="Inverted Index"];
    idx [label="index.json", fillcolor="#c8e6c9"];

    corpus -> ic -> ext -> pre -> tok -> stem -> inv -> idx;

    subgraph cluster_online {
        label="Online Query Processing";
        color="#90a4ae";
        q [label="User Query", fillcolor="#bbdefb"];
        qp [label="Query Preprocessing"];
        rp [label="Retrieve Postings"];
        rm [label="Ranking Model Selection"];
        tf [label="TF-IDF", fillcolor="#bbdefb"];
        bm [label="BM25", fillcolor="#bbdefb"];
        dr [label="Document Ranking"];
        sr [label="Search Results"];
        gui [label="GUI / CLI", fillcolor="#c8e6c9"];

        q -> qp -> rp -> rm;
        rm -> tf;
        rm -> bm;
        tf -> dr;
        bm -> dr;
        dr -> sr -> gui;
    }

    subgraph cluster_eval {
        label="Evaluation";
        color="#90a4ae";
        eq [label="Evaluation Queries", fillcolor="#fff9c4"];
        rel [label="relevance.json", fillcolor="#fff9c4"];
        rr [label="Run Retrieval"];
        cm [label="Calculate Metrics", fillcolor="#fff9c4"];
        metrics [label="MAP, MRR, NDCG, P, R, F1", fillcolor="#fff9c4"];

        eq -> rel -> rr -> cm -> metrics;
    }

    idx -> q [label="query-time index"];
    idx -> rr [label="index"];
}
"""

DOT_INDEX = r"""
digraph IndexConstruction {
    rankdir=TB;
    node [shape=box, style="rounded,filled", fillcolor="#e8f4f8", fontname="Helvetica"];
    edge [fontname="Helvetica", fontsize=10];

    start [label="Start", shape=ellipse, fillcolor="#fff9c4"];
    coll [label="Read Document Collection\n(medical .txt / .pdf, recursive)", fillcolor="#ffe0b2"];
    walk [label="Walk Subfolders\n(list .txt/.pdf files)"];
    extract [label="Extract Text\n(PDF via pypdf/PyPDF2, .txt direct)"];
    check [label="Text\nEmpty?", shape=diamond, fillcolor="#fff9c4"];
    skip [label="Warn & Skip\n(scanned PDF, no text)", shape=box, fillcolor="#ffcdd2"];
    preproc [label="Preprocessing\n(tokenize -> stopwords -> Porter stem)"];
    tf [label="Count Term Frequencies\n(doc -> {term: tf})"];
    idx [label="Build Inverted Index\n{term: {doc_id: tf}}", fillcolor="#c8e6c9"];
    save [label="Save index.json", fillcolor="#c8e6c9"];
    end [label="End", shape=ellipse, fillcolor="#fff9c4"];

    start -> coll -> walk -> extract -> check;
    check -> skip [label="yes"];
    check -> preproc [label="no"];
    skip -> walk [label="next file"];
    preproc -> tf -> idx -> save -> end;
}
"""

MERMAID_OVERALL = """flowchart TD
    A["MEDICAL DOCUMENT COLLECTION"] --> B["Index Construction"]
    B --> C["PDF/TXT Text Extraction"]
    C --> D["Preprocessing"]
    D --> E["Tokenization and Stopwords"]
    E --> F["Porter Stemming"]
    F --> G["Inverted Index"]
    G --> H["index.json"]
    H --> I["User Query"]
    H --> J["Evaluation Queries"]
    I --> K["Query Preprocessing"]
    J --> L["relevance.json"]
    K --> M["Retrieve Postings"]
    L --> N["Run Retrieval"]
    M --> O["Ranking Model Selection"]
    N --> P["Calculate Metrics"]
    O --> Q["TF-IDF"]
    O --> R["BM25"]
    Q --> S["Document Ranking"]
    R --> S
    P --> T["MAP, MRR, NDCG, P, R, F1"]
    S --> U["Search Results"]
    T --> U
    U --> V["GUI / CLI"]
"""

MERMAID_INDEX = """flowchart TD
    S([Start]) --> C["Read Document Collection<br/>(medical .txt/.pdf, recursive)"]
    C --> W["Walk Subfolders<br/>(list .txt/.pdf files)"]
    W --> X["Extract Text<br/>(PDF via pypdf/PyPDF2, .txt direct)"]
    X --> Ch{Text Empty?}
    Ch -->|yes| SK["Warn & Skip<br/>(scanned PDF, no text)"]
    Ch -->|no| P["Preprocessing<br/>(tokenize -> stopwords -> Porter stem)"]
    SK --> W
    P --> TF["Count Term Frequencies<br/>(doc -> {term: tf})"]
    TF --> I["Build Inverted Index<br/>{term: {doc_id: tf}}"]
    I --> SV["Save index.json"]
    SV --> E([End])
"""


def _render(dot, out_base):
    try:
        import graphviz
        graphviz.Source(dot).render(out_base, format="png", cleanup=True)
        print(f"Wrote {out_base}.png (via graphviz).")
    except Exception as e:
        print(f"graphviz not available ({e}); skipping PNG for {out_base}.")


def main():
    _render(DOT_OVERALL, "flowchart")
    _render(DOT_INDEX, "flowchart_index_construction")

    with open("flowchart.mmd", "w", encoding="utf-8") as fh:
        fh.write(MERMAID_OVERALL)
    with open("flowchart_index_construction.mmd", "w", encoding="utf-8") as fh:
        fh.write(MERMAID_INDEX)
    print("Wrote flowchart.mmd and flowchart_index_construction.mmd (Mermaid).")


if __name__ == "__main__":
    main()
