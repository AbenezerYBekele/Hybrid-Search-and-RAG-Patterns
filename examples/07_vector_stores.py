"""Persistent Chroma store: distance scores and metadata filtering.

Run: uv run python examples/07_vector_stores.py
"""

import tempfile

from langchain_chroma import Chroma
from langchain_core.documents import Document

from hybrid_rag.models import load_embeddings

PERSIST_DIR = "chroma_db"  # git-ignored

SAMPLE_DOCS = [
    Document(
        id="langchain",
        page_content="LangChain is a framework for building applications with language models.",
        metadata={"source": "langchain_docs", "topic": "framework"},
    ),
    Document(
        id="langgraph",
        page_content="LangGraph builds stateful, multi-step agent workflows as graphs.",
        metadata={"source": "langgraph_docs", "topic": "framework"},
    ),
    Document(
        id="vector-stores",
        page_content="Vector stores are databases optimized for storing and searching embeddings.",
        metadata={"source": "vector_guide", "topic": "database"},
    ),
    Document(
        id="rag",
        page_content="RAG retrieves relevant documents and passes them to the model as context.",
        metadata={"source": "rag_guide", "topic": "architecture"},
    ),
    Document(
        id="embeddings",
        page_content="Embeddings turn text into vectors so similar meanings are close together.",
        metadata={"source": "embeddings_guide", "topic": "fundamentals"},
    ),
    Document(
        id="chroma",
        page_content="Chroma is an open-source embedding database for AI applications.",
        metadata={"source": "chroma_docs", "topic": "database"},
    ),
    Document(
        id="faiss",
        page_content="FAISS is a library for efficient similarity search over dense vectors.",
        metadata={"source": "faiss_docs", "topic": "database"},
    ),
]


def similarity_with_scores(embeddings) -> None:
    store = Chroma(
        collection_name="vector_store_demo",
        embedding_function=embeddings,
        persist_directory=PERSIST_DIR,
    )
    # Explicit IDs make this an upsert: re-running the script does not add duplicates.
    store.add_documents(SAMPLE_DOCS, ids=[doc.id for doc in SAMPLE_DOCS])

    query = "Explain vector stores."
    print(f"Top 3 for {query!r} (Chroma returns a distance: lower is more similar)")
    for doc, distance in store.similarity_search_with_score(query, k=3):
        print(f"  distance={distance:.4f}  [{doc.metadata['source']}] {doc.page_content}")


def metadata_filtering(embeddings) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        store = Chroma.from_documents(
            SAMPLE_DOCS, embeddings, ids=[d.id for d in SAMPLE_DOCS], persist_directory=tmp
        )
        query, where = "Where can I store embeddings?", {"topic": "database"}
        print(f"\n{query!r} filtered by {where}")
        for doc in store.similarity_search(query, k=5, filter=where):
            print(f"  [{doc.metadata['source']}] {doc.page_content}")


def main() -> None:
    embeddings = load_embeddings()
    similarity_with_scores(embeddings)
    metadata_filtering(embeddings)


if __name__ == "__main__":
    main()
