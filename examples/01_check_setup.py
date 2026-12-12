"""Check installed package versions and that the configured LLM APIs respond.

Run: uv run python examples/01_check_setup.py
"""

import importlib.metadata
import os

from dotenv import load_dotenv

from hybrid_rag.models import groq_chat_model, groq_models_from_env

PACKAGES = ["langchain-core", "langchain-groq", "langchain-chroma", "sentence-transformers"]
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
PROMPT = "Reply with exactly: setup complete"


def print_versions() -> None:
    for package in PACKAGES:
        try:
            print(f"{package:<24} {importlib.metadata.version(package)}")
        except importlib.metadata.PackageNotFoundError:
            print(f"{package:<24} NOT INSTALLED (run: uv sync --extra examples)")


def check_groq() -> bool:
    if not os.getenv("GROQ_API_KEY"):
        print("Groq:   skipped, GROQ_API_KEY is not set")
        return False
    model = groq_models_from_env()[0]
    reply = groq_chat_model(model).invoke(PROMPT)
    print(f"Groq:   {model} -> {reply.content!r}")
    return True


def check_gemini() -> bool:
    if not os.getenv("GOOGLE_API_KEY"):
        print("Gemini: skipped, GOOGLE_API_KEY is not set")
        return False
    from langchain_google_genai import ChatGoogleGenerativeAI

    reply = ChatGoogleGenerativeAI(model=GEMINI_MODEL, temperature=0).invoke(PROMPT)
    print(f"Gemini: {GEMINI_MODEL} -> {reply.content!r}")
    return True


def main() -> None:
    load_dotenv()
    print_versions()
    print()
    ok = [check_groq(), check_gemini()]
    print("\nSetup complete." if any(ok) else "\nNo LLM API key configured; see .env.example.")


if __name__ == "__main__":
    main()
