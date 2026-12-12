"""Retrieval-augmented generation over the hybrid retriever, with model fallbacks.

Run: uv run python examples/09_rag_pipeline.py   (needs GROQ_API_KEY)
"""

from pathlib import Path

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda, RunnablePassthrough

from hybrid_rag import HybridRetriever
from hybrid_rag.evaluation import load_corpus
from hybrid_rag.models import chat_model_with_fallbacks, load_embeddings

DATA_DIR = Path(__file__).resolve().parents[1] / "data"

PROMPT = ChatPromptTemplate.from_template(
    """Answer the question using only the context below. Cite the document IDs you used
in square brackets, e.g. [kb-006]. If the context does not contain the answer, say
"I don't know based on the documentation."

Context:
{context}

Question: {question}

Answer:"""
)

QUESTIONS = [
    "What does ERR_DHCP_EXHAUSTED mean and how do I fix it?",
    "My internet gets slow every evening. What can I do?",
    "Which power adapter does the RT-4410X need?",
    "Who won the 2018 World Cup?",  # not in the documents: should decline
]


def format_docs(docs: list[Document]) -> str:
    return "\n\n".join(f"[{doc.id}] {doc.page_content}" for doc in docs)


def build_chain(retriever: HybridRetriever):
    return (
        {
            "context": RunnableLambda(retriever.search) | format_docs,
            "question": RunnablePassthrough(),
        }
        | PROMPT
        | chat_model_with_fallbacks(temperature=0.2)
        | StrOutputParser()
    )


def main() -> None:
    load_dotenv()
    store = Chroma(collection_name="rag_demo", embedding_function=load_embeddings())
    retriever = HybridRetriever(store, load_corpus(DATA_DIR / "corpus.jsonl"), k=3)
    chain = build_chain(retriever)

    for question in QUESTIONS:
        print(f"Q: {question}\nA: {chain.invoke(question)}\n")


if __name__ == "__main__":
    main()
