"""Factories for the embedding and chat models used by the examples.

Imports are done inside the functions because these packages live in the optional
``examples`` extra; the core library does not need them.
"""

from __future__ import annotations

import os
from collections.abc import Sequence

from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel
from langchain_core.runnables import Runnable

DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# Groq retires models regularly; override with GROQ_MODELS="model-a,model-b".
# Current list: https://console.groq.com/docs/models
DEFAULT_GROQ_MODELS = ("llama-3.3-70b-versatile", "llama-3.1-8b-instant")


def load_embeddings(model_name: str = DEFAULT_EMBEDDING_MODEL) -> Embeddings:
    """Local sentence-transformers embeddings (downloads the model on first use)."""
    from langchain_huggingface import HuggingFaceEmbeddings

    return HuggingFaceEmbeddings(model_name=model_name)


def groq_models_from_env() -> tuple[str, ...]:
    configured = os.getenv("GROQ_MODELS", "")
    models = tuple(m.strip() for m in configured.split(",") if m.strip())
    return models or DEFAULT_GROQ_MODELS


def groq_chat_model(model: str, temperature: float = 0.0) -> BaseChatModel:
    from langchain_groq import ChatGroq

    return ChatGroq(model=model, temperature=temperature, max_retries=1)


def chat_model_with_fallbacks(
    models: Sequence[str] | None = None, temperature: float = 0.0
) -> Runnable:
    """A Groq chat model that falls back to the next model if a request fails.

    Fallback happens per request (rate limit, outage, retired model), not once at
    start-up, and costs no extra API calls when the primary model works.
    """
    names = list(models or groq_models_from_env())
    if not names:
        raise ValueError("at least one model name is required")
    primary, *fallbacks = [groq_chat_model(name, temperature) for name in names]
    return primary.with_fallbacks(fallbacks) if fallbacks else primary
