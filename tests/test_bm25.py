from hybrid_rag.bm25 import BM25Index, tokenize
from tests.conftest import make_doc


def test_tokenize_keeps_identifiers_and_their_parts():
    assert tokenize("Error E_CONN_REFUSED.") == ["error", "e_conn_refused", "e", "conn", "refused"]
    assert "sku-7742x" in tokenize("Product SKU-7742X, flagship")
    assert "wan.mtu" in tokenize("set wan.mtu")
    assert "192.168.1.1" in tokenize("Open 192.168.1.1.")


def test_tokenize_empty_and_punctuation_only():
    assert tokenize("") == []
    assert tokenize("?!...") == []


def test_exact_identifier_ranks_first():
    index = BM25Index(
        [
            make_doc("1", "Router configuration guide for the admin panel."),
            make_doc("2", "Error code E_CONN_REFUSED means the server rejected the connection."),
            make_doc("3", "Check the ethernet cable and the router lights."),
        ]
    )
    assert [d.id for d in index.search("E_CONN_REFUSED", k=3)] == ["2"]


def test_identifier_matches_when_query_spells_it_differently():
    index = BM25Index([make_doc("1", "SKU-7742X supports gigabit."), make_doc("2", "Other text.")])
    assert [d.id for d in index.search("sku 7742x", k=2)] == ["1"]


def test_documents_without_matching_terms_are_not_returned():
    index = BM25Index([make_doc("1", "alpha beta"), make_doc("2", "gamma delta")])
    assert index.search("zeta", k=5) == []


def test_empty_index_and_empty_query():
    assert BM25Index([]).search("anything", k=3) == []
    assert BM25Index([make_doc("1", "alpha")]).search("   ", k=3) == []


def test_term_in_half_the_documents_still_matches():
    # Okapi IDF is log((N - n + 0.5) / (n + 0.5)) = 0 when n = N / 2.
    index = BM25Index([make_doc("1", "alpha"), make_doc("2", "beta")])
    assert [d.id for d in index.search("alpha", k=2)] == ["1"]


def test_stopwords_are_dropped_but_identifiers_are_kept():
    assert tokenize("my wifi doesn't reach the bedroom") == ["wifi", "reach", "bedroom"]
    assert tokenize("out-of-band") == ["out-of-band", "band"]
    assert tokenize("the", stopwords=frozenset()) == ["the"]


def test_query_sharing_only_stopwords_matches_nothing():
    index = BM25Index([make_doc("1", "Enable the VPN on your phone.")])
    assert index.search("my wifi is slow at the office", k=3) == []


def test_len_counts_documents():
    assert len(BM25Index([make_doc("1", "alpha"), make_doc("2", "beta")])) == 2
