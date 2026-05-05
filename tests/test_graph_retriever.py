from pageindex.graph import ContextBundle, GraphRetriever, retrieve_with_ppr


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
                        "node_id": "products",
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
                "nodes": [
                    {
                        "node_id": "cash_flow",
                        "title": "Operating Cash Flow",
                        "summary": "Operating cash flow declined due to higher inventory and accounts receivable.",
                        "start_index": 55,
                        "end_index": 58,
                        "text": "Net cash provided by operating activities decreased primarily due to working capital changes, including higher inventory and accounts receivable.",
                    },
                    {
                        "node_id": "working_capital",
                        "title": "Working Capital",
                        "summary": "Working capital increased because of inventory build and delayed customer payments.",
                        "start_index": 59,
                        "end_index": 62,
                        "text": "The increase in working capital reflected inventory purchases and slower collections from customers.",
                    },
                ],
            },
        ],
    }


def test_retriever_returns_context_bundle_without_llm():
    retriever = GraphRetriever(mock_tree(), retrieve_top_k=3)
    bundle = retriever.retrieve("What caused the decline in operating cash flow?", top_k=3)
    assert isinstance(bundle, ContextBundle)
    assert bundle.selected_nodes
    assert "cash_flow" in [result.node_id for result in bundle.selected_nodes]
    assert "Operating Cash Flow" in bundle.context_text


def test_top_k_and_debug_fields():
    bundle = retrieve_with_ppr(
        mock_tree(),
        "What caused the decline in operating cash flow?",
        top_k=2,
    )
    assert len(bundle.selected_nodes) <= 2
    assert "seeds" in bundle.debug
    assert "ppr_top_nodes" in bundle.debug
    assert "graph_stats" in bundle.debug
    assert bundle.debug["graph_stats"]["num_nodes"] >= 5


def test_working_capital_is_promoted_by_graph_relations():
    bundle = retrieve_with_ppr(
        mock_tree(),
        "What caused the decline in operating cash flow?",
        top_k=4,
    )
    node_ids = [result.node_id for result in bundle.selected_nodes]
    assert "cash_flow" in node_ids
    assert "working_capital" in node_ids
