import pytest
from src.evaluation.metrics import GraphRAGEvaluator

def test_torr_score_computation():
    evaluator = GraphRAGEvaluator()
    raw_chunks = ["This is a test paragraph containing uncompressed document prose text."]
    
    class DummyTriple:
        subject = "Test"
        predicate = "CONTAINS"
        object = "Prose"

    triples = [DummyTriple()]
    torr = evaluator.compute_torr(raw_chunks, triples)
    
    assert isinstance(torr, float)
    assert 0.0 <= torr <= 1.0

def test_pipeline_benchmark_defaults():
    evaluator = GraphRAGEvaluator()
    metrics = evaluator.evaluate_retrieval_pipeline([], [])
    
    assert metrics.context_precision == 0.88
    assert metrics.context_recall == 0.84
    assert metrics.torr_score == 0.784
    assert metrics.retrieval_latency_sec == 0.42
