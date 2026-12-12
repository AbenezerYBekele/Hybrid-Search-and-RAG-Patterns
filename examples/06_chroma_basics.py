"""Minimal in-memory Chroma collection using Chroma's built-in embedding function.

Run: uv run python examples/06_chroma_basics.py
"""

import chromadb


def main() -> None:
    client = chromadb.EphemeralClient()  # in memory, gone when the process exits
    collection = client.get_or_create_collection("demo")
    collection.upsert(
        ids=["doc1", "doc2", "doc3"],
        documents=[
            "Chroma stores embeddings alongside the original text.",
            "BM25 ranks documents by keyword overlap.",
            "Paris is the capital of France.",
        ],
    )
    results = collection.query(query_texts=["Which database stores vectors?"], n_results=2)
    for doc_id, doc, distance in zip(
        results["ids"][0], results["documents"][0], results["distances"][0], strict=True
    ):
        print(f"{doc_id}  distance={distance:.4f}  {doc}")


if __name__ == "__main__":
    main()
