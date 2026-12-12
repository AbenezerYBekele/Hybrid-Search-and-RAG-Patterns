import pytest
from langchain_core.vectorstores import InMemoryVectorStore

from hybrid_rag.evaluation import (
    EvalQuery,
    evaluate,
    format_results,
    load_corpus,
    load_queries,
    recall_at_k,
    reciprocal_rank,
)
from hybrid_rag.retriever import HybridRetriever
from tests.conftest import DATA_DIR, make_doc


def test_recall_at_k():
    assert recall_at_k(["a", "b", "c"], {"a", "c"}, k=3) == 1.0
    assert recall_at_k(["a", "b", "c"], {"a", "c"}, k=2) == 0.5
    assert recall_at_k([], {"a"}, k=3) == 0.0
    with pytest.raises(ValueError):
        recall_at_k(["a"], set(), k=1)


def test_reciprocal_rank():
    assert reciprocal_rank(["x", "a"], {"a"}) == 0.5
    assert reciprocal_rank(["a"], {"a"}) == 1.0
    assert reciprocal_rank(["x"], {"a"}) == 0.0


def test_evaluate_averages_over_queries_and_categories():
    docs = {"q1": [make_doc("a", "")], "q2": [make_doc("x", ""), make_doc("b", "")]}
    queries = [
        EvalQuery("q1", frozenset({"a"}), "identifier"),
        EvalQuery("q2", frozenset({"b"}), "paraphrase"),
    ]
    result = evaluate("fake", lambda q: docs[q], queries, k=1)
    assert result.recall == 0.5
    assert result.mrr == 0.5
    assert result.recall_by_category == {"identifier": 1.0, "paraphrase": 0.0}
    assert "| fake | 0.500 | 0.500 | 1.000 | 0.000 |" in format_results([result])


def test_benchmark_dataset_is_consistent():
    corpus = load_corpus(DATA_DIR / "corpus.jsonl")
    queries = load_queries(DATA_DIR / "eval_queries.jsonl")
    ids = [doc.id for doc in corpus]
    assert len(ids) == len(set(ids)), "duplicate document IDs"
    assert queries
    for q in queries:
        assert q.relevant_ids <= set(ids), f"unknown IDs in {q.query!r}"


def test_benchmark_runs_end_to_end(embeddings):
    corpus = load_corpus(DATA_DIR / "corpus.jsonl")
    queries = load_queries(DATA_DIR / "eval_queries.jsonl")
    retriever = HybridRetriever(InMemoryVectorStore(embeddings), corpus, k=5)
    result = evaluate("hybrid", retriever.search, queries, k=5)
    assert 0.0 <= result.recall <= 1.0
    # Exact identifiers are the case BM25 exists for; the lexical side must find them.
    bm25 = evaluate("bm25", lambda q: retriever.bm25_search(q, 5), queries, k=5)
    assert bm25.recall_by_category["identifier"] >= 0.9


def test_evaluate_requires_queries():
    with pytest.raises(ValueError):
        evaluate("empty", lambda q: [], [], k=3)


def test_format_results_empty():
    assert format_results([]) == ""
