"""Benchmark BM25, vector and hybrid retrieval on the labelled queries in data/.

Run: uv run python scripts/evaluate_retrieval.py [--k 5] [--weights 0.3 0.5 0.7]

Prints a Markdown table of Recall@k and MRR@k overall and per query category
(exact identifiers, paraphrases, mixed).
"""

import argparse
from pathlib import Path

from langchain_core.vectorstores import InMemoryVectorStore

from hybrid_rag import HybridRetriever
from hybrid_rag.evaluation import evaluate, format_results, load_corpus, load_queries
from hybrid_rag.models import DEFAULT_EMBEDDING_MODEL, load_embeddings

DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--k", type=int, default=5, help="results per query (default 5)")
    parser.add_argument(
        "--weights", type=float, nargs="+", default=[0.3, 0.5, 0.7], help="BM25 weights to try"
    )
    parser.add_argument("--embedding-model", default=DEFAULT_EMBEDDING_MODEL)
    parser.add_argument("--output", type=Path, help="also write the table to this file")
    args = parser.parse_args()

    corpus = load_corpus(DATA_DIR / "corpus.jsonl")
    queries = load_queries(DATA_DIR / "eval_queries.jsonl")
    print(f"{len(corpus)} documents, {len(queries)} queries, model {args.embedding_model}\n")

    # Embed the corpus once; every configuration shares the same vector store.
    store = InMemoryVectorStore(load_embeddings(args.embedding_model))
    base = HybridRetriever(store, corpus, k=args.k, fetch_k=max(10, args.k))

    results = [
        evaluate("BM25 only", lambda q: base.bm25_search(q, args.k), queries, args.k),
        evaluate("Vector only", lambda q: base.vector_search(q, args.k), queries, args.k),
    ]
    for weight in args.weights:
        base.bm25_weight = weight
        results.append(evaluate(f"Hybrid (BM25 weight {weight})", base.search, queries, args.k))

    table = format_results(results)
    print(table)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(table + "\n", encoding="utf-8")
        print(f"\nWrote {args.output}")


if __name__ == "__main__":
    main()
