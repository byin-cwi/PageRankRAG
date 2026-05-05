from pageindex.graph import DocumentGraphBuilder


def mock_tree():
    return {
        "node_id": "root",
        "title": "Annual Report",
        "summary": "Company annual report covering business, risk, financials, and cash flow.",
        "start_index": 1,
        "end_index": 100,
        "nodes": [
            {
                "node_id": "business",
                "title": "Business Overview",
                "summary": "Overview of products and markets.",
                "start_index": 5,
                "end_index": 15,
                "nodes": [
                    {
                        "title": "Products",
                        "summary": "Description of product lines.",
                        "start_index": 6,
                        "end_index": 9,
                        "text": "The company sells cloud software and analytics products.",
                    }
                ],
            },
            {
                "node_id": "financials",
                "title": "Management Discussion and Financial Results",
                "summary": "Discussion of revenue, expenses, margins, operating income and cash flow.",
                "start_index": 40,
                "end_index": 80,
                "children": [
                    {
                        "node_id": "cash_flow",
                        "title": "Operating Cash Flow",
                        "summary": "Operating cash flow declined due to higher inventory and accounts receivable.",
                        "start_index": 55,
                        "end_index": 58,
                        "text": "Net cash provided by operating activities decreased primarily due to working capital changes.",
                    },
                    {
                        "node_id": "working_capital",
                        "title": "Working Capital",
                        "summary": "Working capital increased because of inventory build and delayed customer payments.",
                        "start_index": 59,
                        "end_index": 62,
                        "text": "The increase in working capital reflected inventory purchases and slower collections.",
                    },
                ],
            },
        ],
    }


def test_builds_nodes_and_parent_child_edges():
    graph = DocumentGraphBuilder().build(mock_tree())
    assert "root" in graph.nodes
    assert "cash_flow" in graph.nodes
    edge_types = {(edge.source, edge.target, edge.edge_type) for edge in graph.edges}
    assert ("root", "business", "parent_child") in edge_types
    assert ("business", "root", "child_parent") in edge_types


def test_builds_sibling_edges():
    graph = DocumentGraphBuilder().build(mock_tree())
    edge_types = {(edge.source, edge.target, edge.edge_type) for edge in graph.edges}
    assert ("cash_flow", "working_capital", "sibling") in edge_types
    assert ("working_capital", "cash_flow", "sibling") in edge_types


def test_missing_node_id_is_stable():
    builder = DocumentGraphBuilder()
    first = builder.build(mock_tree())
    second = builder.build(mock_tree())
    first_auto = sorted(node_id for node_id in first.nodes if node_id.startswith("auto_"))
    second_auto = sorted(node_id for node_id in second.nodes if node_id.startswith("auto_"))
    assert first_auto
    assert first_auto == second_auto


def test_supports_children_and_nodes_fields():
    graph = DocumentGraphBuilder().build(mock_tree())
    assert graph.get_node("products") is None
    assert graph.get_node("working_capital") is not None
    assert any(node.title == "Products" for node in graph.nodes.values())


def test_empty_tree_does_not_crash():
    graph = DocumentGraphBuilder().build({})
    assert graph.nodes == {}
    assert graph.edges == []
