from rag.metrics import hit_at_k, is_relevant, precision_at_k, reciprocal_rank
from rag.retrieval import rrf, tokenize


def test_tokenize_lowercases_and_keeps_acronyms():
    assert tokenize("AODV, DSR & TORA!") == ["aodv", "dsr", "tora"]


def test_rrf_rewards_chunks_found_by_both_searches():
    fused = rrf([["a", "b", "c"], ["c", "a", "d"]])
    assert fused[0] == "a" and fused[1] == "c"


def test_metrics():
    assert reciprocal_rank([False, True, False]) == 0.5
    assert reciprocal_rank([False, False]) == 0.0
    assert hit_at_k([False, False, True], 2) == 0.0
    assert hit_at_k([False, False, True], 3) == 1.0
    assert precision_at_k([True, False, True], 2) == 0.5


def test_is_relevant_needs_matching_source_and_page():
    rel = [{"source": "a.pdf", "pages": [2, 3]}]
    assert is_relevant("a.pdf", 3, rel)
    assert not is_relevant("a.pdf", 4, rel)
    assert not is_relevant("b.pdf", 3, rel)
