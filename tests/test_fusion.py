import pytest
from langchain_core.documents import Document

from hybrid_rag.fusion import document_key, reciprocal_rank_fusion
from tests.conftest import make_doc

A, B, C, D = (make_doc(i, f"text {i}") for i in "abcd")


def ids(fused):
    return [doc.id for doc, _ in fused]


def test_single_list_keeps_order_and_uses_rrf_formula():
    fused = reciprocal_rank_fusion([[A, B, C]], rrf_k=60)
    assert ids(fused) == ["a", "b", "c"]
    assert fused[0][1] == pytest.approx(1 / 61)
    assert fused[2][1] == pytest.approx(1 / 63)


def test_document_found_by_both_lists_beats_one_found_by_a_single_list():
    # b is second in both lists; a and c are each first in only one.
    fused = reciprocal_rank_fusion([[A, B], [C, B]])
    assert ids(fused)[0] == "b"
    assert fused[0][1] == pytest.approx(2 / 62)


def test_weights_scale_each_list():
    fused = reciprocal_rank_fusion([[A], [B]], [0.2, 0.8])
    assert ids(fused) == ["b", "a"]
    assert {doc.id: score for doc, score in fused} == pytest.approx({"a": 0.2 / 61, "b": 0.8 / 61})


def test_zero_weight_list_does_not_change_ranking_of_other_list():
    fused = reciprocal_rank_fusion([[A, B], [B, A]], [1.0, 0.0])
    assert ids(fused) == ["a", "b"]


def test_k_truncates_results():
    assert ids(reciprocal_rank_fusion([[A, B, C, D]], k=2)) == ["a", "b"]


def test_ties_keep_first_seen_order():
    assert ids(reciprocal_rank_fusion([[A], [B]])) == ["a", "b"]


def test_duplicate_within_one_list_is_counted_once():
    fused = reciprocal_rank_fusion([[A, A, B]])
    assert ids(fused) == ["a", "b"]
    assert fused[0][1] == pytest.approx(1 / 61)


def test_empty_inputs():
    assert reciprocal_rank_fusion([]) == []
    assert reciprocal_rank_fusion([[], []]) == []


@pytest.mark.parametrize(
    "kwargs",
    [
        {"weights": [1.0]},
        {"weights": [1.0, -1.0]},
        {"rrf_k": -1},
        {"k": -1},
    ],
)
def test_invalid_arguments_raise(kwargs):
    with pytest.raises(ValueError):
        reciprocal_rank_fusion([[A], [B]], **kwargs)


def test_document_key_prefers_id_then_metadata_then_text():
    assert document_key(Document(page_content="t", id="x", metadata={"id": "y"})) == "x"
    assert document_key(Document(page_content="t", metadata={"id": 7})) == "7"
    assert document_key(Document(page_content="t")) == "t"
