from pageindex.graph import DocumentGraphBuilder, EvidenceAwareContextBuilder, RetrievalResult
from pageindex.graph.scoring import evidence_score, structural_score


def tree_with_duplicates():
    return {
        "node_id": "root",
        "title": "Annual Report",
        "summary": "Parent annual report summary.",
        "nodes": [
            {
                "node_id": "cash_flow",
                "title": "Operating Cash Flow",
                "summary": "Operating cash flow declined due to inventory.",
                "start_index": 55,
                "end_index": 58,
                "text": "Operating cash flow declined due to inventory and receivables.",
            },
            {
                "node_id": "duplicate",
                "title": "Duplicate Cash Flow",
                "summary": "Operating cash flow declined due to inventory.",
                "start_index": 55,
                "end_index": 58,
                "text": "Operating cash flow declined due to inventory and receivables.",
            },
            {
                "node_id": "line_node",
                "title": "Markdown Evidence",
                "summary": "Line based citation.",
                "line_num": 42,
                "text": "A markdown section with evidence.",
            },
        ],
    }


def make_result(graph, node_id, score):
    node = graph.get_node(node_id)
    return RetrievalResult(
        node_id=node_id,
        score=score,
        ppr_score=score / 2,
        seed_score=score / 3,
        structural_score=structural_score(node, graph),
        evidence_score=evidence_score(node),
        node=node,
    )


def test_context_contains_title_summary_and_citation():
    graph = DocumentGraphBuilder().build(tree_with_duplicates())
    builder = EvidenceAwareContextBuilder()
    bundle = builder.build(
        "cash flow decline",
        graph,
        [make_result(graph, "cash_flow", 1.0)],
        token_budget=500,
    )
    assert "Operating Cash Flow" in bundle.context_text
    assert "Summary:" in bundle.context_text
    assert "pages 55-58" in bundle.context_text
    assert bundle.citations[0]["start_index"] == 55
    assert bundle.citations[0]["end_index"] == 58


def test_token_budget_is_enforced():
    graph = DocumentGraphBuilder().build(tree_with_duplicates())
    builder = EvidenceAwareContextBuilder(max_chars_per_node=10000)
    bundle = builder.build(
        "cash flow decline",
        graph,
        [make_result(graph, "cash_flow", 1.0), make_result(graph, "line_node", 0.9)],
        token_budget=20,
    )
    assert len(bundle.context_text) <= 90


def test_citations_include_line_info():
    graph = DocumentGraphBuilder().build(tree_with_duplicates())
    bundle = EvidenceAwareContextBuilder().build(
        "markdown evidence",
        graph,
        [make_result(graph, "line_node", 1.0)],
    )
    assert bundle.citations[0]["line_num"] == 42


def test_duplicate_text_nodes_are_not_repeated():
    graph = DocumentGraphBuilder().build(tree_with_duplicates())
    bundle = EvidenceAwareContextBuilder().build(
        "cash flow decline",
        graph,
        [make_result(graph, "cash_flow", 1.0), make_result(graph, "duplicate", 0.9)],
    )
    assert len(bundle.selected_nodes) == 1
