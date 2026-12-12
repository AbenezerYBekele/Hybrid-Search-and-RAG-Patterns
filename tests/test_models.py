"""Tests for the model factories, using fake modules so no API key, network or
optional dependency is needed."""

import sys
import types

import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.runnables.fallbacks import RunnableWithFallbacks

from hybrid_rag import models


@pytest.mark.parametrize(
    ("env", "expected"),
    [
        (None, models.DEFAULT_GROQ_MODELS),
        ("", models.DEFAULT_GROQ_MODELS),
        (" , ", models.DEFAULT_GROQ_MODELS),
        ("model-a", ("model-a",)),
        (" model-a , model-b ,", ("model-a", "model-b")),
    ],
)
def test_groq_models_from_env(monkeypatch, env, expected):
    if env is None:
        monkeypatch.delenv("GROQ_MODELS", raising=False)
    else:
        monkeypatch.setenv("GROQ_MODELS", env)
    assert models.groq_models_from_env() == expected


@pytest.fixture
def fake_groq(monkeypatch):
    """Replace ChatGroq with a fake that records how it was built."""
    created = []

    def fake_chat_model(model, temperature=0.0):
        created.append((model, temperature))
        return FakeListChatModel(responses=[f"answer from {model}"])

    monkeypatch.setattr(models, "groq_chat_model", fake_chat_model)
    return created


def test_single_model_has_no_fallback_wrapper(fake_groq):
    llm = models.chat_model_with_fallbacks(["only"], temperature=0.3)
    assert not isinstance(llm, RunnableWithFallbacks)
    assert fake_groq == [("only", 0.3)]


def test_models_are_tried_in_order(fake_groq):
    llm = models.chat_model_with_fallbacks(["primary", "backup"])
    assert isinstance(llm, RunnableWithFallbacks)
    assert [m for m, _ in fake_groq] == ["primary", "backup"]
    assert llm.invoke("hi").content == "answer from primary"


def test_fallback_is_used_when_primary_fails(monkeypatch):
    class Broken(FakeListChatModel):
        def _call(self, *args, **kwargs):
            raise RuntimeError("rate limited")

    def factory(model, temperature=0.0):
        if model == "primary":
            return Broken(responses=["never"])
        return FakeListChatModel(responses=["from backup"])

    monkeypatch.setattr(models, "groq_chat_model", factory)
    assert models.chat_model_with_fallbacks(["primary", "backup"]).invoke("hi").content == (
        "from backup"
    )


def test_env_models_used_when_none_given(monkeypatch, fake_groq):
    monkeypatch.setenv("GROQ_MODELS", "a,b,c")
    models.chat_model_with_fallbacks()
    assert [m for m, _ in fake_groq] == ["a", "b", "c"]


def test_empty_model_list_raises(monkeypatch):
    monkeypatch.setattr(models, "groq_models_from_env", lambda: ())
    with pytest.raises(ValueError):
        models.chat_model_with_fallbacks([])


def test_groq_chat_model_passes_settings(monkeypatch):
    fake_module = types.ModuleType("langchain_groq")
    fake_module.ChatGroq = lambda **kwargs: kwargs
    monkeypatch.setitem(sys.modules, "langchain_groq", fake_module)
    assert models.groq_chat_model("m", 0.5) == {"model": "m", "temperature": 0.5, "max_retries": 1}


def test_load_embeddings_uses_requested_model(monkeypatch):
    fake_module = types.ModuleType("langchain_huggingface")
    fake_module.HuggingFaceEmbeddings = lambda model_name: f"embeddings:{model_name}"
    monkeypatch.setitem(sys.modules, "langchain_huggingface", fake_module)
    assert models.load_embeddings() == f"embeddings:{models.DEFAULT_EMBEDDING_MODEL}"
    assert models.load_embeddings("other") == "embeddings:other"
