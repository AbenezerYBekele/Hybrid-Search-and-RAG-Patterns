"""Reciprocal Rank Fusion (RRF) for merging ranked result lists.

RRF scores a document by its *rank* in each list rather than by the raw scores, so
retrievers with incompatible scales (BM25 scores vs. cosine distances) can be combined
without any normalization:

    score(d) = sum over lists r of  w_r / (rrf_k + rank_r(d))      (rank starts at 1)

Reference: Cormack, Clarke & Buettcher, "Reciprocal Rank Fusion outperforms Condorcet
and individual Rank Learning Methods" (SIGIR 2009).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

from langchain_core.documents import Document

DEFAULT_RRF_K = 60


def document_key(doc: Document) -> str:
    """Identity used to recognise the same document across retrievers.

    Prefers ``doc.id``, then ``metadata["id"]``, and falls back to the text itself.
    """
    if doc.id:
        return doc.id
    meta_id = doc.metadata.get("id")
    if meta_id is not None:
        return str(meta_id)
    return doc.page_content


def reciprocal_rank_fusion(
    ranked_lists: Sequence[Sequence[Document]],
    weights: Sequence[float] | None = None,
    *,
    k: int | None = None,
    rrf_k: int = DEFAULT_RRF_K,
    key: Callable[[Document], str] = document_key,
) -> list[tuple[Document, float]]:
    """Merge several ranked lists of documents into one, best first.

    Args:
        ranked_lists: One list per retriever, each ordered best first.
        weights: Per-list multiplier. Defaults to 1.0 for every list.
        k: Number of fused results to return. ``None`` returns all of them.
        rrf_k: Smoothing constant; larger values flatten the gap between ranks.
        key: Function giving a document's identity, used to merge duplicates.

    Returns:
        ``(document, score)`` pairs sorted by descending score. Ties keep the order in
        which documents were first seen, so results are deterministic.
    """
    if weights is None:
        weights = [1.0] * len(ranked_lists)
    if len(weights) != len(ranked_lists):
        raise ValueError(f"got {len(ranked_lists)} ranked lists but {len(weights)} weights")
    if any(w < 0 for w in weights):
        raise ValueError("weights must be non-negative")
    if rrf_k < 0:
        raise ValueError("rrf_k must be non-negative")
    if k is not None and k < 0:
        raise ValueError("k must be non-negative")

    scores: dict[str, float] = {}
    first_seen: dict[str, Document] = {}
    for results, weight in zip(ranked_lists, weights, strict=True):
        seen_in_this_list: set[str] = set()
        for rank, doc in enumerate(results, start=1):
            doc_key = key(doc)
            # A retriever that returns the same document twice only gets credit once.
            if doc_key in seen_in_this_list:
                continue
            seen_in_this_list.add(doc_key)
            first_seen.setdefault(doc_key, doc)
            scores[doc_key] = scores.get(doc_key, 0.0) + weight / (rrf_k + rank)

    # sorted() is stable, and dicts keep insertion order, so ties stay in first-seen order.
    fused = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    if k is not None:
        fused = fused[:k]
    return [(first_seen[doc_key], score) for doc_key, score in fused]
