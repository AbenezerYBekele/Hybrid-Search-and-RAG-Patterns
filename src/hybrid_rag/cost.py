"""Cost controls for LLM calls: model routing, response caching and token budgets."""

from __future__ import annotations

import math
import re
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any, Literal

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage

Complexity = Literal["simple", "complex"]

COMPLEX_KEYWORDS = frozenset(
    {"analyze", "analyse", "explain", "compare", "evaluate", "implications", "reasoning", "why"}
)


def estimate_tokens(text: str) -> int:
    """Rough token count (about 4 characters per token for English text).

    Good enough for a pre-flight budget check; use the provider's reported usage for
    billing.
    """
    return max(1, math.ceil(len(text) / 4)) if text else 0


# --- Model routing -----------------------------------------------------------------


def classify_complexity(
    query: str, *, max_simple_words: int = 12, keywords: Iterable[str] = COMPLEX_KEYWORDS
) -> Complexity:
    """Heuristic: long queries or analytical verbs go to the larger model."""
    words = re.findall(r"[a-z']+", query.lower())
    if len(words) > max_simple_words or not set(keywords).isdisjoint(words):
        return "complex"
    return "simple"


@dataclass(frozen=True)
class ModelTier:
    """A chat model and its price in US dollars per million tokens."""

    name: str
    model: BaseChatModel
    input_cost_per_million: float
    output_cost_per_million: float

    def cost(self, input_tokens: int, output_tokens: int) -> float:
        return (
            input_tokens * self.input_cost_per_million
            + output_tokens * self.output_cost_per_million
        ) / 1_000_000


@dataclass(frozen=True)
class RoutedResponse:
    text: str
    tier: str
    complexity: Complexity
    input_tokens: int
    output_tokens: int
    cost: float


class ModelRouter:
    """Send simple queries to a cheap model and complex ones to a capable model."""

    def __init__(self, cheap: ModelTier, capable: ModelTier) -> None:
        self.cheap = cheap
        self.capable = capable

    def invoke(self, query: str) -> RoutedResponse:
        complexity = classify_complexity(query)
        tier = self.cheap if complexity == "simple" else self.capable
        message = tier.model.invoke(query)
        input_tokens, output_tokens = _usage(message, query)
        return RoutedResponse(
            text=_text(message),
            tier=tier.name,
            complexity=complexity,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cost=tier.cost(input_tokens, output_tokens),
        )


# --- Caching -----------------------------------------------------------------------


def normalize_query(query: str) -> str:
    """Case-fold, collapse whitespace and drop trailing punctuation."""
    return " ".join(query.lower().split()).rstrip("?!. ")


class NormalizedQueryCache:
    """Exact-match cache keyed on the normalized query.

    "What is Python?" and "what is python" share an entry; paraphrases such as
    "Tell me about Python" do not. Matching paraphrases needs a semantic cache
    (embedding similarity with a threshold).
    """

    def __init__(self) -> None:
        self._entries: dict[str, str] = {}
        self.hits = 0
        self.misses = 0

    def __len__(self) -> int:
        return len(self._entries)

    def get(self, query: str) -> str | None:
        value = self._entries.get(normalize_query(query))
        if value is None:
            self.misses += 1
        else:
            self.hits += 1
        return value

    def set(self, query: str, response: str) -> None:
        self._entries[normalize_query(query)] = response

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return self.hits / total if total else 0.0


class CachedChatModel:
    """Wrap a chat model so repeated (normalized) queries skip the API call."""

    def __init__(self, model: BaseChatModel, cache: NormalizedQueryCache | None = None) -> None:
        self.model = model
        self.cache = cache if cache is not None else NormalizedQueryCache()

    def invoke(self, query: str) -> tuple[str, bool]:
        """Return ``(response, served_from_cache)``."""
        cached = self.cache.get(query)
        if cached is not None:
            return cached, True
        response = _text(self.model.invoke(query))
        self.cache.set(query, response)
        return response, False


# --- Token budgets -----------------------------------------------------------------


class BudgetExceededError(ValueError):
    """Raised when a request would exceed its token budget."""


class TokenBudget:
    """Reject over-long prompts before calling the model and track actual usage."""

    def __init__(self, max_input_tokens: int = 4000) -> None:
        if max_input_tokens < 1:
            raise ValueError("max_input_tokens must be at least 1")
        self.max_input_tokens = max_input_tokens
        self.input_tokens = 0
        self.output_tokens = 0
        self.requests = 0

    def check(self, prompt: str) -> int:
        """Return the estimated prompt size, or raise if it is over budget."""
        estimate = estimate_tokens(prompt)
        if estimate > self.max_input_tokens:
            raise BudgetExceededError(
                f"prompt is about {estimate} tokens; the limit is {self.max_input_tokens}"
            )
        return estimate

    def record(self, input_tokens: int, output_tokens: int) -> None:
        self.input_tokens += input_tokens
        self.output_tokens += output_tokens
        self.requests += 1

    def stats(self) -> dict[str, float]:
        total = self.input_tokens + self.output_tokens
        return {
            "requests": self.requests,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "total_tokens": total,
            "avg_tokens_per_request": total / self.requests if self.requests else 0.0,
        }


class BudgetedChatModel:
    """Wrap a chat model with a per-request input token limit."""

    def __init__(self, model: BaseChatModel, budget: TokenBudget) -> None:
        self.model = model
        self.budget = budget

    def invoke(self, prompt: str) -> str:
        self.budget.check(prompt)
        message = self.model.invoke(prompt)
        self.budget.record(*_usage(message, prompt))
        return _text(message)


# --- Helpers -----------------------------------------------------------------------


def _text(message: Any) -> str:
    return message.content if isinstance(message, AIMessage) else str(message)


def _usage(message: Any, prompt: str) -> tuple[int, int]:
    """Token usage reported by the provider, or an estimate if it reported none."""
    usage = getattr(message, "usage_metadata", None)
    if usage:
        return usage["input_tokens"], usage["output_tokens"]
    return estimate_tokens(prompt), estimate_tokens(_text(message))
