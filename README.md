# Hybrid Search & RAG Patterns

[![CI](https://github.com/AbenezerYBekele/Hybrid-Search-and-RAG-Patterns/actions/workflows/ci.yml/badge.svg)](https://github.com/AbenezerYBekele/Hybrid-Search-and-RAG-Patterns/actions/workflows/ci.yml)

A small, tested Python library for **hybrid retrieval**: BM25 keyword search plus dense
vector search, merged with **Reciprocal Rank Fusion (RRF)**. It comes with a labelled
benchmark that measures whether hybrid search actually helps, a RAG pipeline built on
top of it, and cost controls for LLM calls.

**Stack:** Python 3.11+ · LangChain · rank-bm25 · sentence-transformers · Chroma · Groq · pytest · ruff · GitHub Actions

---

## Why hybrid search?

Dense embeddings capture meaning ("wifi doesn't reach the bedroom" ≈ "weak signal far
from the router") but can blur exact identifiers such as `ERR_DHCP_EXHAUSTED`,
`RT-4410X` or `wan.mtu`. BM25 matches those exactly but has no notion of meaning.
Hybrid search runs both and fuses the two ranked lists with RRF:

$$\text{RRF}(d) = \sum_{r \in R} \frac{w_r}{k + \text{rank}_r(d)}$$

RRF uses only each document's *rank* in each list, so it never has to reconcile BM25
scores with cosine distances. `k` (default 60) flattens the gap between ranks.

## Benchmark

`data/` holds an original 32-document product knowledge base and 40 labelled queries in
three categories: **identifier** (exact codes and config keys), **paraphrase** (natural
language with little word overlap) and **mixed**. `scripts/evaluate_retrieval.py` reports
Recall@k and MRR@k for each retriever.

Results with `all-MiniLM-L6-v2` embeddings, k = 5:

| Retriever | Recall@5 | MRR@5 | Recall@5 (identifier) | Recall@5 (mixed) | Recall@5 (paraphrase) |
|---|---|---|---|---|---|
| BM25 only | 0.812 | 0.685 | 1.000 | 1.000 | 0.583 |
| Vector only | **1.000** | **0.930** | 1.000 | 1.000 | 1.000 |
| Hybrid (BM25 weight 0.3) | 0.975 | 0.869 | 1.000 | 1.000 | 0.944 |
| Hybrid (BM25 weight 0.5) | 0.975 | 0.856 | 1.000 | 1.000 | 0.944 |
| Hybrid (BM25 weight 0.7) | 0.963 | 0.825 | 1.000 | 1.000 | 0.917 |

**What this shows:**

- **On this corpus, hybrid search does not beat vector search.** With only 32 documents,
  each identifier is distinctive enough that the embedding model already finds all of
  them (identifier Recall@5 = 1.0), so BM25 has nothing to add. On paraphrases, BM25
  results push some good vector hits down.
- **The benchmark caught a real problem.** The first version of the tokenizer kept
  stopwords, so BM25 "matched" documents that shared only words like *my* or *the* with
  the query. Removing stopwords raised hybrid Recall@3 from 0.900 to 0.950 (BM25
  weight 0.5).
- **Where hybrid should help:** larger corpora with many near-identical identifiers
  (dozens of error codes or product variants with similar descriptions). Extending the
  dataset that way is the next step. Fix the queries *before* looking at results, so the
  benchmark isn't tuned to a desired outcome.

The numbers above were produced with Chroma's ONNX export of `all-MiniLM-L6-v2`. The
sentence-transformers runtime used by default may differ slightly, so re-run the
benchmark to reproduce them:

```bash
uv run python scripts/evaluate_retrieval.py --k 5 --weights 0.3 0.5 0.7
```

## Project layout

```
src/hybrid_rag/
  fusion.py        Reciprocal Rank Fusion (pure function, deduplicates by document ID)
  bm25.py          BM25 index with an identifier-aware tokenizer
  retriever.py     HybridRetriever: BM25 + any LangChain vector store, fused with RRF
  evaluation.py    Recall@k, MRR, per-category results, dataset loaders
  cost.py          Model routing, normalized query cache, token budgets
  models.py        Embedding and Groq chat factories (per-request model fallback)
data/              Benchmark corpus and labelled queries (JSONL)
scripts/           evaluate_retrieval.py
examples/          Ten runnable walkthroughs, from chunking to RAG
tests/             80 pytest tests, 100% coverage; offline, no API keys needed
```

## Design decisions

- **Hand-written BM25 tokenizer.** The default whitespace tokenizer treats
  `E_CONN_REFUSED.` (trailing period) and `E_CONN_REFUSED` as different words. This
  tokenizer keeps identifiers such as `wan.mtu`, `SKU-7742X` and `192.168.1.1` whole,
  indexes their parts too (so `sku 7742x` still matches), and drops stopwords.
- **Candidates filtered by term overlap, not score.** Okapi BM25's IDF is exactly 0 for
  a term found in half the documents, so a `score > 0` filter silently drops real
  matches in small corpora. A unit test covers this case.
- **Stable document IDs.** Fusion deduplicates by ID, not by text, and re-adding an ID
  replaces that document in both indexes. Persistent stores no longer collect
  duplicates on every run.
- **`fetch_k` > `k`.** Each retriever returns 10 candidates before fusion, so a
  document ranked moderately by both can rise to the top.
- **Per-request model fallback.** `chat_model_with_fallbacks()` uses LangChain's
  `with_fallbacks`, so a rate limit or retired model on one request falls through to
  the next model, with no start-up probe call.
- **Light core.** The library needs only `langchain-core`, `rank-bm25` and
  `langchain-text-splitters`. Torch, Chroma and the LLM clients are in an optional
  `examples` extra, so CI installs in seconds.

## Getting started

Requires [uv](https://docs.astral.sh/uv/) and Python 3.11+.

```bash
git clone https://github.com/AbenezerYBekele/Hybrid-Search-and-RAG-Patterns.git
cd Hybrid-Search-and-RAG-Patterns
uv sync --extra examples --group dev
cp .env.example .env   # then add your GROQ_API_KEY (and optionally GOOGLE_API_KEY)
```

Using the library:

```python
from langchain_core.vectorstores import InMemoryVectorStore
from hybrid_rag import HybridRetriever
from hybrid_rag.evaluation import load_corpus
from hybrid_rag.models import load_embeddings

retriever = HybridRetriever(
    InMemoryVectorStore(load_embeddings()),
    load_corpus("data/corpus.jsonl"),
    bm25_weight=0.5,
    k=4,
)
for doc, score in retriever.search_with_scores("ERR_DHCP_EXHAUSTED"):
    print(f"{score:.4f}  {doc.id}  {doc.page_content[:60]}")
```

## Examples

Run any of them with `uv run python examples/<file>`. The ones marked 🔑 need `GROQ_API_KEY`.

| File | What it shows |
|---|---|
| `01_check_setup.py` | Package versions and LLM API connectivity (skips providers without keys) |
| `02_chat_messages.py` 🔑 | System and user messages with a chat model |
| `03_document_loaders.py` | Loading text and PDF files (`python examples/03_document_loaders.py file.pdf`) |
| `04_text_splitters.py` | Chunk size, overlap, Markdown-header and code-aware splitting |
| `05_embeddings.py` | Local embeddings and cosine similarity computed by hand |
| `06_chroma_basics.py` | A minimal in-memory Chroma collection |
| `07_vector_stores.py` | Persistent Chroma, distance scores, metadata filters |
| `08_hybrid_search.py` | BM25, vector and hybrid results side by side; adding documents at runtime |
| `09_rag_pipeline.py` 🔑 | RAG over the hybrid retriever with citations and model fallback |
| `10_cost_optimization.py` 🔑 | Complexity-based model routing, caching and token budgets |

Groq retires models from time to time. To pick others, set
`GROQ_MODELS="model-a,model-b"` (see the [current list](https://console.groq.com/docs/models)).

## Development

The tests never call a real model: a deterministic hashing embedding
(`tests/conftest.py`) stands in for sentence-transformers, LangChain's fake chat
models stand in for Groq, and the factories in `models.py` are tested against fake
modules. The suite runs in a few seconds and needs no keys or downloads.

| Test file | Covers |
|---|---|
| `test_fusion.py` | RRF formula, weights, deduplication, tie-breaking, validation |
| `test_bm25.py` | Identifier-aware tokenizer, stopwords, zero-IDF edge case |
| `test_retriever.py` | Hybrid search, metadata kept on update, ID replacement |
| `test_evaluation.py` | Recall@k, MRR, dataset consistency, end-to-end benchmark run |
| `test_cost.py` | Routing, cost from reported usage, caching, token budgets |
| `test_models.py` | Model list from env, per-request fallback, factory settings |
| `test_examples.py` | Every example script compiles and has a `main()` |

```bash
uv run pytest -q                  # 80 tests, no network or API key needed
uv run pytest --cov               # with line and branch coverage (CI fails below 95%)
uv run pytest tests/test_fusion.py -v   # one file, verbose
uv run ruff check .
uv run ruff format --check .
```

CI runs the linter, the format check and the tests with coverage on Python 3.11 and 3.13 for every push to `main` and every pull request.

## Limitations and next steps

- Extend the benchmark with near-duplicate identifiers and more documents. That is the
  regime where hybrid search is expected to pay off, and it isn't measured yet.
- Add a cross-encoder re-ranker after fusion and measure its effect.
- Replace the exact-match cache with a semantic cache (embedding similarity above a
  threshold).
- The BM25 index is rebuilt in full when documents are added, which is fine for
  thousands of documents. At larger scale, use a search engine with incremental
  indexing (OpenSearch, Elasticsearch, or a vector database's built-in sparse search).
