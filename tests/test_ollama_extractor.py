#Async SPO Extractor
import pytest
from src.extraction.ollama_extractor import LocalGraphSPOExtractor, AssumptionTriple, AuditSeverity

def test_assumption_triple_schema():
    triple = AssumptionTriple(
        subject="Model",
        predicate="ASSUMES_BOUNDED_NOISE",
        object="Variance",
        severity=AuditSeverity.HIGH
    )
    assert triple.subject == "Model"
    assert triple.predicate == "ASSUMES_BOUNDED_NOISE"
    assert triple.object == "Variance"
    assert triple.severity == AuditSeverity.HIGH

def test_extractor_endpoint_config():
    extractor = LocalGraphSPOExtractor(
        endpoint="http://localhost:11434/api/chat",
        model="llama3:8b"
    )
    assert extractor.endpoint == "http://localhost:11434/api/chat"
    assert extractor.model == "llama3:8b"
