import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel, GenericFakeChatModel
from langchain_core.messages import AIMessage

from hybrid_rag.cost import (
    BudgetedChatModel,
    BudgetExceededError,
    CachedChatModel,
    ModelRouter,
    ModelTier,
    NormalizedQueryCache,
    TokenBudget,
    classify_complexity,
    estimate_tokens,
    normalize_query,
)


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("What is 2 + 2?", "simple"),
        ("What color is the sky?", "simple"),
        ("Analyze the economic implications of AI on jobs.", "complex"),
        ("Why is the sky blue?", "complex"),
        ("one two three four five six seven eight nine ten eleven twelve thirteen", "complex"),
        ("Is this an explanation?", "simple"),  # whole words only, not substrings
    ],
)
def test_classify_complexity(query, expected):
    assert classify_complexity(query) == expected


def test_router_uses_cheap_tier_for_simple_queries_and_reported_usage_for_cost():
    usage = {"input_tokens": 1000, "output_tokens": 500, "total_tokens": 1500}
    cheap = ModelTier(
        "small", GenericFakeChatModel(messages=iter([AIMessage("4", usage_metadata=usage)])), 1, 2
    )
    capable = ModelTier("large", FakeListChatModel(responses=["unused"]), 10, 20)

    response = ModelRouter(cheap, capable).invoke("What is 2 + 2?")

    assert (response.text, response.tier, response.complexity) == ("4", "small", "simple")
    assert (response.input_tokens, response.output_tokens) == (1000, 500)
    assert response.cost == pytest.approx((1000 * 1 + 500 * 2) / 1_000_000)


def test_router_sends_complex_queries_to_capable_tier():
    cheap = ModelTier("small", FakeListChatModel(responses=["unused"]), 1, 2)
    capable = ModelTier("large", FakeListChatModel(responses=["long answer"]), 10, 20)
    response = ModelRouter(cheap, capable).invoke("Explain transformers.")
    assert response.tier == "large"
    assert response.input_tokens > 0  # estimated when the provider reports no usage


def test_normalize_query():
    assert normalize_query("  What IS   Python?? ") == "what is python"


def test_cache_hits_on_normalized_query_and_counts():
    model = FakeListChatModel(responses=["first", "second"])
    cached = CachedChatModel(model)
    assert cached.invoke("What is Python?") == ("first", False)
    assert cached.invoke("what is python") == ("first", True)
    assert cached.invoke("What is Rust?") == ("second", False)
    assert (cached.cache.hits, cached.cache.misses) == (1, 2)
    assert cached.cache.hit_rate == pytest.approx(1 / 3)


def test_cache_stores_empty_string_responses():
    cache = NormalizedQueryCache()
    cache.set("q", "")
    assert cache.get("q") == ""
    assert cache.hits == 1


def test_estimate_tokens():
    assert estimate_tokens("") == 0
    assert estimate_tokens("abc") == 1
    assert estimate_tokens("a" * 40) == 10


def test_budget_rejects_long_prompts_before_calling_model():
    model = FakeListChatModel(responses=["ok"])
    budgeted = BudgetedChatModel(model, TokenBudget(max_input_tokens=10))
    with pytest.raises(BudgetExceededError):
        budgeted.invoke("word " * 100)
    assert budgeted.budget.requests == 0
    assert budgeted.invoke("short") == "ok"
    assert budgeted.budget.stats()["requests"] == 1


def test_budget_requires_positive_limit():
    with pytest.raises(ValueError):
        TokenBudget(0)


def test_cache_len_counts_normalized_entries():
    cache = NormalizedQueryCache()
    cache.set("What is Python?", "a")
    cache.set("what is python", "b")
    assert len(cache) == 1
    assert cache.get("WHAT IS PYTHON") == "b"
