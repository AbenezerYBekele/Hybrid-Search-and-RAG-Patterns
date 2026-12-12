"""Lexical (keyword) search with BM25, tuned for technical identifiers."""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence

from langchain_core.documents import Document
from rank_bm25 import BM25Okapi

# A "word" is a run of letters/digits, optionally joined by -, _ or . so that
# identifiers such as SKU-7742X, E_CONN_REFUSED, wan.mtu or 192.168.1.1 stay whole.
_TOKEN = re.compile(r"[a-z0-9]+(?:[-_.][a-z0-9]+)*")
_PART = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    """Lowercase, split into words, and keep compound identifiers plus their parts.

    >>> tokenize("Error E_CONN_REFUSED.")
    ['error', 'e_conn_refused', 'e', 'conn', 'refused']

    Emitting both the compound and its parts lets "SKU-7742X" match a query that
    writes "sku 7742x", while an exact match on the compound still scores higher.
    """
    tokens: list[str] = []
    for word in _TOKEN.findall(text.lower()):
        tokens.append(word)
        parts = _PART.findall(word)
        if len(parts) > 1:
            tokens.extend(parts)
    return tokens


class BM25Index:
    """An immutable BM25 index over a list of documents.

    ``rank_bm25`` cannot add documents incrementally, so callers rebuild the index
    when the corpus changes. That is O(corpus) and fine for small and medium corpora.
    """

    def __init__(
        self,
        documents: Sequence[Document],
        *,
        tokenizer: Callable[[str], list[str]] = tokenize,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        self._documents = list(documents)
        self._tokenizer = tokenizer
        corpus = [tokenizer(doc.page_content) for doc in self._documents]
        self._token_sets = [set(tokens) for tokens in corpus]
        # BM25Okapi divides by the average document length, so it needs some tokens.
        self._bm25 = BM25Okapi(corpus, k1=k1, b=b) if any(corpus) else None

    def __len__(self) -> int:
        return len(self._documents)

    def search(self, query: str, k: int) -> list[Document]:
        """Return up to ``k`` documents sharing at least one term with the query."""
        if self._bm25 is None or k <= 0:
            return []
        query_tokens = self._tokenizer(query)
        if not query_tokens:
            return []
        # Only documents sharing a term with the query are candidates; ranking the rest
        # would only add noise to the fusion step. (Filtering on score > 0 is not enough:
        # Okapi IDF is exactly 0 for a term found in half the documents.)
        query_set = set(query_tokens)
        candidates = [i for i, tokens in enumerate(self._token_sets) if tokens & query_set]
        scores = self._bm25.get_scores(query_tokens)
        candidates.sort(key=lambda i: scores[i], reverse=True)
        return [self._documents[i] for i in candidates[:k]]
