"""Retrieval evaluation: labelled queries, Recall@k and MRR."""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from langchain_core.documents import Document

from hybrid_rag.fusion import document_key

SearchFn = Callable[[str], Sequence[Document]]


@dataclass(frozen=True)
class EvalQuery:
    """A query and the IDs of the documents that answer it."""

    query: str
    relevant_ids: frozenset[str]
    category: str = "general"


@dataclass
class EvalResult:
    name: str
    k: int
    recall: float
    mrr: float
    num_queries: int
    recall_by_category: dict[str, float] = field(default_factory=dict)


def recall_at_k(retrieved_ids: Sequence[str], relevant_ids: Iterable[str], k: int) -> float:
    """Fraction of the relevant documents found in the top ``k`` results."""
    relevant = set(relevant_ids)
    if not relevant:
        raise ValueError("a query needs at least one relevant document")
    return len(relevant.intersection(retrieved_ids[:k])) / len(relevant)


def reciprocal_rank(retrieved_ids: Sequence[str], relevant_ids: Iterable[str]) -> float:
    """1 / rank of the first relevant result, or 0 if none was retrieved."""
    relevant = set(relevant_ids)
    for rank, doc_id in enumerate(retrieved_ids, start=1):
        if doc_id in relevant:
            return 1.0 / rank
    return 0.0


def evaluate(name: str, search: SearchFn, queries: Sequence[EvalQuery], k: int) -> EvalResult:
    """Run every query through ``search`` and average Recall@k and MRR@k."""
    if not queries:
        raise ValueError("no queries to evaluate")
    recalls: list[float] = []
    ranks: list[float] = []
    by_category: dict[str, list[float]] = defaultdict(list)
    for q in queries:
        retrieved = [document_key(doc) for doc in search(q.query)][:k]
        recall = recall_at_k(retrieved, q.relevant_ids, k)
        recalls.append(recall)
        ranks.append(reciprocal_rank(retrieved, q.relevant_ids))
        by_category[q.category].append(recall)
    return EvalResult(
        name=name,
        k=k,
        recall=sum(recalls) / len(recalls),
        mrr=sum(ranks) / len(ranks),
        num_queries=len(queries),
        recall_by_category={c: sum(v) / len(v) for c, v in sorted(by_category.items())},
    )


def format_results(results: Sequence[EvalResult]) -> str:
    """Render results as a Markdown table, one row per retriever."""
    if not results:
        return ""
    k = results[0].k
    categories = sorted({c for r in results for c in r.recall_by_category})
    header = ["Retriever", f"Recall@{k}", f"MRR@{k}"] + [f"Recall@{k} ({c})" for c in categories]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for r in results:
        cells = [r.name, f"{r.recall:.3f}", f"{r.mrr:.3f}"]
        cells += [f"{r.recall_by_category.get(c, float('nan')):.3f}" for c in categories]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def load_corpus(path: str | Path) -> list[Document]:
    """Load a JSONL corpus with ``id``, ``text`` and optional ``metadata`` per line."""
    docs = []
    for record in _read_jsonl(path):
        metadata = {"id": record["id"], **record.get("metadata", {})}
        docs.append(Document(page_content=record["text"], metadata=metadata, id=record["id"]))
    return docs


def load_queries(path: str | Path) -> list[EvalQuery]:
    """Load JSONL queries with ``query``, ``relevant_ids`` and optional ``category``."""
    return [
        EvalQuery(
            query=record["query"],
            relevant_ids=frozenset(record["relevant_ids"]),
            category=record.get("category", "general"),
        )
        for record in _read_jsonl(path)
    ]


def _read_jsonl(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]
