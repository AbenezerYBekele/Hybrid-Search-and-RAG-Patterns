"""Cost controls: route by query complexity, cache repeated queries, cap prompt size.

Run: uv run python examples/10_cost_optimization.py   (needs GROQ_API_KEY)
"""

from dotenv import load_dotenv

from hybrid_rag.cost import (
    BudgetedChatModel,
    BudgetExceededError,
    CachedChatModel,
    ModelRouter,
    ModelTier,
    TokenBudget,
)
from hybrid_rag.models import groq_chat_model

# Example prices in USD per million tokens (input, output). Prices change: check
# https://groq.com/pricing before relying on these numbers.
SMALL_MODEL = ("llama-3.1-8b-instant", 0.05, 0.08)
LARGE_MODEL = ("llama-3.3-70b-versatile", 0.59, 0.79)


def tier(spec: tuple[str, float, float]) -> ModelTier:
    name, input_price, output_price = spec
    return ModelTier(name, groq_chat_model(name), input_price, output_price)


def demo_routing() -> None:
    router = ModelRouter(cheap=tier(SMALL_MODEL), capable=tier(LARGE_MODEL))
    total = 0.0
    for query in [
        "What is 2 + 2?",
        "Analyze the economic implications of AI on the job market in three sentences.",
        "What color is the sky?",
    ]:
        r = router.invoke(query)
        total += r.cost
        print(
            f"{query}\n  -> {r.tier} ({r.complexity}), {r.input_tokens}+{r.output_tokens} "
            f"tokens, ${r.cost:.6f}\n  {r.text[:80]!r}"
        )
    print(f"Total: ${total:.6f}")


def demo_caching() -> None:
    llm = CachedChatModel(groq_chat_model(SMALL_MODEL[0]))
    for query in ["What is Python?", "What is JavaScript?", "what is python", "What is Rust?"]:
        answer, cached = llm.invoke(query)
        print(f"[{'CACHE' if cached else 'MODEL'}] {query:<22} -> {answer[:50]!r}")
    print(f"Hit rate: {llm.cache.hit_rate:.0%}")


def demo_budget() -> None:
    llm = BudgetedChatModel(groq_chat_model(SMALL_MODEL[0]), TokenBudget(max_input_tokens=100))
    for query in ["What is AI? One sentence.", "Explain " + "very " * 200 + "complex topics."]:
        try:
            print(f"OK       {query[:40]!r} -> {llm.invoke(query)[:50]!r}")
        except BudgetExceededError as e:
            print(f"REJECTED {query[:40]!r}: {e}")
    print(f"Usage: {llm.budget.stats()}")


def main() -> None:
    load_dotenv()
    for title, demo in [
        ("Routing", demo_routing),
        ("Caching", demo_caching),
        ("Token budget", demo_budget),
    ]:
        print(f"\n=== {title} ===")
        demo()


if __name__ == "__main__":
    main()
