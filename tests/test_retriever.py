import pytest
from langchain_core.vectorstores import InMemoryVectorStore

from hybrid_rag.retriever import HybridRetriever
from tests.conftest import make_doc

DOCS = [
    make_doc(
        "sku", "Product SKU-7742X is our flagship router with gigabit speeds.", type="product"
    ),
    make_doc("err", "Error E_CONN_REFUSED means the server rejected the connection.", type="error"),
    make_doc("net", "For network connectivity problems check the ethernet cable.", type="howto"),
    make_doc("auth", "Authentication requires valid credentials and OAuth2.", type="auth"),
]


def build(embeddings, docs=DOCS, **kwargs) -> HybridRetriever:
    return HybridRetriever(InMemoryVectorStore(embeddings), docs, **kwargs)


def test_search_returns_k_fused_results(embeddings):
    retriever = build(embeddings, k=2)
    results = retriever.search("SKU-7742X router")
    assert len(results) == 2
    assert results[0].id == "sku"


def test_results_keep_metadata(embeddings):
    retriever = build(embeddings)
    assert retriever.search("E_CONN_REFUSED")[0].metadata["type"] == "error"


def test_added_documents_are_searchable_by_both_retrievers_and_keep_metadata(embeddings):
    retriever = build(embeddings)
    retriever.add_documents(
        [make_doc("new", "Firmware 4.2 fixes the ZX-900 fan bug.", type="news")]
    )

    assert len(retriever) == 5
    assert [d.id for d in retriever.bm25_search("ZX-900")] == ["new"]
    assert "new" in [d.id for d in retriever.vector_search("ZX-900 fan", k=2)]
    top = retriever.search("ZX-900")[0]
    assert (top.id, top.metadata["type"]) == ("new", "news")


def test_readding_same_id_replaces_document(embeddings):
    retriever = build(embeddings)
    retriever.add_documents([make_doc("err", "Error E_TIMEOUT means the request took too long.")])
    assert len(retriever) == 4
    assert retriever.bm25_search("rejected") == []
    assert [d.id for d in retriever.bm25_search("E_TIMEOUT")] == ["err"]


def test_documents_without_ids_get_one(embeddings):
    from langchain_core.documents import Document

    retriever = build(embeddings, docs=[Document(page_content="alpha beta")])
    assert retriever.search("alpha")[0].id


def test_bm25_weight_one_reproduces_bm25_order(embeddings):
    retriever = build(embeddings, bm25_weight=1.0, k=4)
    query = "router error connection"
    bm25_ids = [d.id for d in retriever.bm25_search(query, k=4)]
    assert [d.id for d in retriever.search(query)][: len(bm25_ids)] == bm25_ids


def test_empty_retriever_returns_nothing(embeddings):
    assert build(embeddings, docs=[]).search("anything") == []


@pytest.mark.parametrize(
    "kwargs", [{"bm25_weight": 1.5}, {"bm25_weight": -0.1}, {"k": 0}, {"k": 5, "fetch_k": 3}]
)
def test_invalid_settings_raise(embeddings, kwargs):
    with pytest.raises(ValueError):
        build(embeddings, **kwargs)
