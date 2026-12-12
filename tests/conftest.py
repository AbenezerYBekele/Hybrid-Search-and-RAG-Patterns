"""Shared test fixtures.

Tests use a tiny deterministic "hashing" embedding instead of a neural model so they
run offline, in milliseconds, and give the same answer every time.
"""

from __future__ import annotations

import hashlib
import math
from pathlib import Path

import pytest
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from hybrid_rag.bm25 import tokenize

DATA_DIR = Path(__file__).resolve().parents[1] / "data"


class HashingEmbeddings(Embeddings):
    """Bag-of-words vectors: each token increments one of ``dim`` hashed buckets."""

    def __init__(self, dim: int = 256) -> None:
        self.dim = dim

    def _embed(self, text: str) -> list[float]:
        vector = [0.0] * self.dim
        for token in tokenize(text):
            bucket = int(hashlib.md5(token.encode()).hexdigest(), 16) % self.dim
            vector[bucket] += 1.0
        norm = math.sqrt(sum(v * v for v in vector)) or 1.0
        return [v / norm for v in vector]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


def make_doc(doc_id: str, text: str, **metadata) -> Document:
    return Document(page_content=text, metadata=metadata, id=doc_id)


@pytest.fixture
def embeddings() -> HashingEmbeddings:
    return HashingEmbeddings()
