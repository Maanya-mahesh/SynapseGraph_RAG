#NetworkX Topology & Leiden Engine 
import pytest
import networkx as nx
from src.graph.topology import KnowledgeGraphTopologyEngine

def test_multigraph_construction():
    engine = KnowledgeGraphTopologyEngine(resolution_gamma=0.05)
    triples = [
        {"subject": "Model", "predicate": "ASSUMES_BOUNDED_NOISE", "object": "Variance"},
        {"subject": "Variance", "predicate": "CONSTRAINS", "object": "Convergence"}
    ]
    graph = engine.build_multigraph(triples)
    assert isinstance(graph, (nx.DiGraph, nx.MultiDiGraph))
    assert "Model" in graph.nodes
    assert "Variance" in graph.nodes
    assert "Convergence" in graph.nodes

def test_leiden_resolution_parameter():
    engine = KnowledgeGraphTopologyEngine(resolution_gamma=0.05)
    assert engine.resolution_gamma == 0.05
