"""Embed text locally and rank documents by cosine similarity, computed by hand.

Run: uv run python examples/05_embeddings.py
"""

import numpy as np

from hybrid_rag.models import load_embeddings


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def inspect_vector(embeddings) -> None:
    text = "What is the capital of France?"
    vector = np.array(embeddings.embed_query(text))
    print(f"{text!r}: dimension {vector.size}, norm {np.linalg.norm(vector):.4f}")
    print(f"first 5 values: {np.round(vector[:5], 4)}")


def rank_documents(embeddings) -> None:
    docs = [
        "Python is a programming language.",
        "JavaScript is used for web development.",
        "The capital of France is Paris.",
        "The largest mammal is the blue whale.",
    ]
    query = "Which city is the capital of France?"
    doc_vectors = np.array(embeddings.embed_documents(docs))
    query_vector = np.array(embeddings.embed_query(query))

    scores = [cosine_similarity(query_vector, v) for v in doc_vectors]
    print(f"\nQuery: {query!r}")
    for score, doc in sorted(zip(scores, docs, strict=True), reverse=True):
        print(f"  {score:.4f}  {doc}")


def main() -> None:
    embeddings = load_embeddings()
    inspect_vector(embeddings)
    rank_documents(embeddings)


if __name__ == "__main__":
    main()
