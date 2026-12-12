"""Compare chunking strategies: chunk size, overlap, Markdown and code-aware splitting.

Run: uv run python examples/04_text_splitters.py
"""

from langchain_text_splitters import (
    Language,
    MarkdownHeaderTextSplitter,
    RecursiveCharacterTextSplitter,
)

SAMPLE_TEXT = """# Introduction to Machine Learning

Machine learning is a subset of artificial intelligence that enables systems to learn and improve from experience without being explicitly programmed.

## Types of Machine Learning

### Supervised Learning
Supervised learning uses labeled data to train models. The algorithm learns to map inputs to outputs based on example input-output pairs.

Common algorithms include:
- Linear Regression
- Decision Trees
- Neural Networks

### Unsupervised Learning
Unsupervised learning finds hidden patterns in unlabeled data. The algorithm discovers structure without predefined labels.

Common algorithms include:
- K-Means Clustering
- Principal Component Analysis
- Autoencoders

## Applications

Machine learning is used in many fields:
1. Image recognition
2. Natural language processing
3. Recommendation systems
4. Fraud detection
5. Autonomous vehicles
""".strip()

SAMPLE_CODE = '''
def quicksort(arr):
    """
    Quicksort implementation in Python.
    Time complexity: O(n log n) average, O(n²) worst case.
    """
    if len(arr) <= 1:
        return arr

    pivot = arr[len(arr) // 2]
    left = [x for x in arr if x < pivot]
    middle = [x for x in arr if x == pivot]
    right = [x for x in arr if x > pivot]

    return quicksort(left) + middle + quicksort(right)


def binary_search(arr, target):
    """
    Binary search implementation.
    Requires sorted array.
    Time complexity: O(log n)
    """
    left, right = 0, len(arr) - 1

    while left <= right:
        mid = (left + right) // 2
        if arr[mid] == target:
            return mid
        elif arr[mid] < target:
            left = mid + 1
        else:
            right = mid - 1

    return -1
'''


def chunk_sizes() -> None:
    """Smaller chunks give more precise retrieval but less context per chunk."""
    for size in (100, 300, 600):
        chunks = RecursiveCharacterTextSplitter(chunk_size=size, chunk_overlap=20).split_text(
            SAMPLE_TEXT
        )
        lengths = [len(c) for c in chunks]
        print(f"chunk_size={size:<4} -> {len(chunks):>2} chunks, lengths {lengths}")


def overlap_importance() -> None:
    """Overlap repeats the end of one chunk at the start of the next, so a sentence cut
    at a boundary still appears whole in at least one chunk."""
    text = "the quick brown fox jumps over the lazy dog. " * 10
    for overlap in (0, 20):
        chunks = RecursiveCharacterTextSplitter(chunk_size=50, chunk_overlap=overlap).split_text(
            text
        )
        print(f"overlap={overlap:<2} chunk 1 ends ...{chunks[0][-20:]!r}")
        print(f"           chunk 2 starts {chunks[1][:20]!r}...")


def markdown_headers() -> None:
    """Split on headings and keep the heading path as metadata for filtering/citations."""
    splitter = MarkdownHeaderTextSplitter([("#", "h1"), ("##", "h2"), ("###", "h3")])
    for doc in splitter.split_text(SAMPLE_TEXT):
        print(f"{doc.metadata} -> {doc.page_content[:50]!r}...")


def code_aware() -> None:
    """Language-aware separators split between functions rather than mid-function."""
    splitter = RecursiveCharacterTextSplitter.from_language(
        Language.PYTHON, chunk_size=500, chunk_overlap=0
    )
    for i, chunk in enumerate(splitter.split_text(SAMPLE_CODE), start=1):
        print(f"--- chunk {i} ({len(chunk)} chars): {chunk.strip().splitlines()[0]}")


def main() -> None:
    for title, demo in [
        ("Chunk size", chunk_sizes),
        ("Overlap", overlap_importance),
        ("Markdown headers", markdown_headers),
        ("Python code", code_aware),
    ]:
        print(f"\n=== {title} ===")
        demo()


if __name__ == "__main__":
    main()
