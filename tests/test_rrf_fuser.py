import pytest
from src.retrieval.rrf_fuser import DualRouteRRFRetriever
def test_rrf_score_mathematical_decay():
    k = 60
    rank_1_score = 1.0 / (k + 1)
    rank_2_score = 1.0 / (k + 2)
# 1/61 ≈ 0.016393, 1/62 ≈ 0.016129
    assert round(rank_1_score, 6) == 0.016393
    assert round(rank_2_score, 6) == 0.016129
    assert rank_1_score > rank_2_score

def test_retriever_initialization():
    retriever = DualRouteRRFRetriever(graph_engine=None, vector_store=None, rrf_k=60)
    assert retriever.rrf_k == 60
