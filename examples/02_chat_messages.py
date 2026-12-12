"""Send a system + user message pair to a chat model.

Run: uv run python examples/02_chat_messages.py
"""

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage

from hybrid_rag.models import chat_model_with_fallbacks


def main() -> None:
    load_dotenv()
    llm = chat_model_with_fallbacks()
    reply = llm.invoke(
        [
            SystemMessage(content="You are a concise assistant. Answer in one sentence."),
            HumanMessage(content="What is the capital of France?"),
        ]
    )
    print(reply.content)


if __name__ == "__main__":
    main()
