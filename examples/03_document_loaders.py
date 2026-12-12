"""Load plain-text and PDF files into LangChain Documents.

Run: uv run python examples/03_document_loaders.py [path/to/file.pdf]
"""

import argparse
import tempfile
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_core.documents import Document


def describe(documents: list[Document]) -> None:
    print(f"Loaded {len(documents)} document(s)")
    for i, doc in enumerate(documents, start=1):
        print(f"  [{i}] {doc.page_content[:80]!r}")
        print(f"      metadata: {doc.metadata}")


def load_text_demo() -> None:
    """Write a temporary .txt file and load it back."""
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "sample.txt"
        path.write_text("Sample text content for testing.\nSecond line.", encoding="utf-8")
        describe(TextLoader(str(path), encoding="utf-8").load())


def load_pdf(path: Path) -> None:
    """Load a PDF; PyPDFLoader returns one Document per page."""
    describe(PyPDFLoader(str(path)).load())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdf", nargs="?", type=Path, help="optional PDF file to load")
    args = parser.parse_args()

    print("=== Text file ===")
    load_text_demo()
    if args.pdf:
        print(f"\n=== PDF: {args.pdf} ===")
        load_pdf(args.pdf)
    else:
        print("\n(Pass a PDF path to try the PDF loader.)")


if __name__ == "__main__":
    main()
