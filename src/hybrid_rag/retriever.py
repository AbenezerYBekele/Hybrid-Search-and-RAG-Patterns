"""Hybrid retriever: BM25 for exact terms, dense vectors for meaning, merged with RRF."""

from __future__ import annotations

import uuid
from collections.abc import Iterable

from langchain_core.documents import Document
from langchain_core.vectorstores import VectorStore

from hybrid_rag.bm25 import BM25Index
from hybrid_rag.fusion import DEFAULT_RRF_K, reciprocal_rank_fusion


class HybridRetriever:
    """Combine lexical (BM25) and semantic (vector) search with Reciprocal Rank Fusion.

    The retriever owns indexing: pass an *empty* vector store and add documents through
    :meth:`add_documents`, so the BM25 index and the vector store always hold the same
    corpus with the same IDs.

    Args:
        vectorstore: Any LangChain vector store, e.g. ``InMemoryVectorStore`` or ``Chroma``.
        documents: Initial corpus.
        bm25_weight: Weight of the BM25 list in the fusion; the vector list gets
            ``1 - bm25_weight``.
        k: Number of fused results returned by :meth:`search`.
        fetch_k: Candidates taken from each retriever before fusion. Fetching more than
            ``k`` lets a document ranked moderately by both retrievers rise to the top.
        rrf_k: RRF smoothing constant.
    """

    def __init__(
        self,
        vectorstore: VectorStore,
        documents: Iterable[Document] = (),
        *,
        bm25_weight: float = 0.5,
        k: int = 4,
        fetch_k: int = 10,
        rrf_k: int = DEFAULT_RRF_K,
    ) -> None:
        if not 0.0 <= bm25_weight <= 1.0:
            raise ValueError("bm25_weight must be between 0 and 1")
        if k < 1:
            raise ValueError("k must be at least 1")
        if fetch_k < k:
            raise ValueError("fetch_k must be at least k")

        self.vectorstore = vectorstore
        self.bm25_weight = bm25_weight
        self.k = k
        self.fetch_k = fetch_k
        self.rrf_k = rrf_k
        self._documents: dict[str, Document] = {}
        self._bm25 = BM25Index([])
        self.add_documents(documents)

    @property
    def vector_weight(self) -> float:
        return 1.0 - self.bm25_weight

    def __len__(self) -> int:
        return len(self._documents)

    def add_documents(self, documents: Iterable[Document]) -> list[str]:
        """Index documents in both retrievers. Re-adding an ID replaces that document."""
        docs = [_with_id(doc) for doc in documents]
        if not docs:
            return []
        ids = [doc.id for doc in docs]
        self.vectorstore.add_documents(docs, ids=ids)
        for doc in docs:
            self._documents[doc.id] = doc
        # Rebuild from the full documents (metadata included), not from the vector
        # store's raw text, so BM25 hits keep their metadata.
        self._bm25 = BM25Index(list(self._documents.values()))
        return ids

    def bm25_search(self, query: str, k: int | None = None) -> list[Document]:
        return self._bm25.search(query, k or self.k)

    def vector_search(self, query: str, k: int | None = None) -> list[Document]:
        if not self._documents:
            return []
        return self.vectorstore.similarity_search(query, k=min(k or self.k, len(self)))

    def search_with_scores(self, query: str) -> list[tuple[Document, float]]:
        """Fused results with their RRF scores, best first."""
        return reciprocal_rank_fusion(
            [self.bm25_search(query, self.fetch_k), self.vector_search(query, self.fetch_k)],
            [self.bm25_weight, self.vector_weight],
            k=self.k,
            rrf_k=self.rrf_k,
        )

    def search(self, query: str) -> list[Document]:
        """Top ``k`` documents for the query, best first."""
        return [doc for doc, _ in self.search_with_scores(query)]


def _with_id(doc: Document) -> Document:
    """Return a copy of ``doc`` with a stable ``id`` (existing id, metadata id, or new)."""
    doc_id = doc.id or doc.metadata.get("id") or uuid.uuid4().hex
    return Document(page_content=doc.page_content, metadata=dict(doc.metadata), id=str(doc_id))
