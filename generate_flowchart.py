"""Generate a flowchart of the search engine system.

Produces:
  - flowchart.mmd  (Mermaid diagram - renders in GitHub/Markdown viewers)
  - flowchart.png  (PNG image, only if graphviz is installed)

Usage:
    python generate_flowchart.py
"""

MERMAID = r"""flowchart TD
    A[User Query] --> B[Preprocessing]
    B --> B1[Tokenize]
    B1 --> B2[Remove Stopwords]
    B2 --> B3[Porter Stemming]
    B3 --> Q[Normalized Query Terms]

    subgraph IndexBuild["Index Construction (offline)"]
        D[Corpus PDF/TXT Files] --> E[Extract Text]
        E --> F[Preprocessing]
        F --> G[Build Inverted Index]
        G --> H["index.json\n(term -> {doc_id: tf})"]
    end

    H --> I[Load Index]
    I --> J[Compute TF-IDF / BM25 Weights]
    Q --> J
    J --> K[Score Documents]
    K --> L[Rank by Score]
    L --> M[Top-k Results]
    M --> N[Snippets + Display]
    N --> O[User Results]

    subgraph Eval["Evaluation"]
        R[relevance.json] --> S[Compute Metrics]
        M --> S
        S --> T["P/R/F1/AP/MAP/MRR/NDCG"]
    end
"""

GRAPHVIZ_DOT = r"""
digraph SearchEngine {
    rankdir=TB;
    node [shape=box, style=rounded];

    A [label="User Query"];
    B [label="Preprocessing\n(tokenize, stopword removal, stemming)"];
    Q [label="Normalized Query Terms"];
    D [label="Corpus PDF/TXT Files"];
    E [label="Extract Text"];
    F [label="Preprocessing"];
    G [label="Build Inverted Index"];
    H [label="index.json\n(term -> {doc_id: tf})"];
    I [label="Load Index"];
    J [label="TF-IDF / BM25 Weighting"];
    K [label="Score Documents"];
    L [label="Rank by Score"];
    M [label="Top-k Results"];
    N [label="Snippets + Display"];
    O [label="User Results"];
    R [label="relevance.json"];
    S [label="Compute Metrics\n(P/R/F1/AP/MAP/MRR/NDCG)"];
    T [label="Evaluation Report"];

    A -> B -> Q;
    D -> E -> F -> G -> H;
    H -> I -> J;
    Q -> J -> K -> L -> M -> N -> O;
    R -> S;
    M -> S -> T;
}
"""


def main():
    # Always write the Mermaid diagram (portable, no dependencies).
    with open("flowchart.mmd", "w", encoding="utf-8") as fh:
        fh.write(MERMAID)
    print("Wrote flowchart.mmd (Mermaid - open in any Markdown viewer).")

    # Try graphviz for a PNG image.
    try:
        import graphviz
        src = graphviz.Source(GRAPHVIZ_DOT)
        src.render("flowchart", format="png", cleanup=True)
        print("Wrote flowchart.png (via graphviz).")
    except Exception as e:
        print(f"graphviz not available ({e}); skipping PNG.")
        print("Install graphviz (pip install graphviz) for a PNG export.")


if __name__ == "__main__":
    main()
