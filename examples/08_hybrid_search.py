"""Compare BM25, vector and hybrid (RRF) retrieval side by side on the sample corpus.

Run: uv run python examples/08_hybrid_search.py
"""

from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document

from hybrid_rag import HybridRetriever
from hybrid_rag.evaluation import load_corpus
from hybrid_rag.models import load_embeddings

DATA_DIR = Path(__file__).resolve().parents[1] / "data"

QUERIES = [
    "ERR_DHCP_EXHAUSTED",  # exact identifier: BM25's strength
    "my wifi doesn't reach the upstairs bedroom",  # paraphrase: vectors' strength
    "RT-4410X keeps restarting and overheating",  # both
]


def show(label: str, docs: list[Document]) -> None:
    print(f"  {label:<7}", "  ".join(f"{d.id}" for d in docs))


def main() -> None:
    corpus = load_corpus(DATA_DIR / "corpus.jsonl")
    texts = {doc.id: doc.page_content for doc in corpus}
    store = Chroma(collection_name="hybrid_demo", embedding_function=load_embeddings())
    retriever = HybridRetriever(store, corpus, bm25_weight=0.5, k=3)

    for query in QUERIES:
        print(f"\nQuery: {query!r}")
        show("BM25", retriever.bm25_search(query))
        show("Vector", retriever.vector_search(query))
        hybrid = retriever.search_with_scores(query)
        show("Hybrid", [doc for doc, _ in hybrid])
        top, score = hybrid[0]
        print(f"  top hybrid hit (RRF {score:.4f}): {texts[top.id]}")

    print("\nAdding a document at runtime...")
    retriever.add_documents(
        [
            Document(
                id="kb-100",
                page_content="Error E3300 means the MESH-220 lost its backhaul link.",
                metadata={"type": "error"},
            )
        ]
    )
    show("Hybrid", retriever.search("E3300 on a mesh satellite"))


if __name__ == "__main__":
    main()
