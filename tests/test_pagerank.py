import pytest

from pageindex.graph import DocumentGraphBuilder
from pageindex.graph.pagerank import global_pagerank, personalized_pagerank


def simple_tree():
    return {
        "node_id": "root",
        "title": "Root",
        "nodes": [
            {
                "node_id": "a",
                "title": "Cash Flow",
                "summary": "Operating cash flow declined.",
                "start_index": 1,
                "end_index": 2,
                "text": "Cash flow decline was caused by inventory.",
            },
            {
                "node_id": "b",
                "title": "Working Capital",
                "summary": "Inventory and receivables increased.",
                "start_index": 3,
                "end_index": 4,
                "text": "Working capital changed.",
            },
            {"node_id": "dangling", "title": "Appendix"},
        ],
    }


def test_ppr_scores_sum_to_one():
    graph = DocumentGraphBuilder().build(simple_tree())
    scores = personalized_pagerank(graph, {"a": 1.0})
    assert sum(scores.values()) == pytest.approx(1.0, abs=1e-6)


def test_seed_neighborhood_scores_higher_than_unrelated_dangling():
    graph = DocumentGraphBuilder().build(simple_tree())
    scores = personalized_pagerank(graph, {"a": 1.0})
    assert scores["a"] > scores["dangling"]
    assert scores["b"] > scores["dangling"]


def test_dangling_node_does_not_error():
    graph = DocumentGraphBuilder(include_sibling=False, include_page_adjacency=False).build(
        {"node_id": "dangling", "title": "Only node"}
    )
    scores = personalized_pagerank(graph, {"dangling": 1.0})
    assert scores["dangling"] == pytest.approx(1.0)


def test_empty_personalization_falls_back_to_global_pagerank():
    graph = DocumentGraphBuilder().build(simple_tree())
    ppr_scores = personalized_pagerank(graph, {})
    global_scores = global_pagerank(graph)
    assert ppr_scores == pytest.approx(global_scores)


def test_unknown_seed_is_ignored():
    graph = DocumentGraphBuilder().build(simple_tree())
    scores = personalized_pagerank(graph, {"missing": 10.0, "a": 1.0})
    assert sum(scores.values()) == pytest.approx(1.0, abs=1e-6)
    assert "missing" not in scores
