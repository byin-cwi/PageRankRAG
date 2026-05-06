"""Compare PageIndex-style tree routing with PageIndex + PPR graph retrieval.

This example uses a small annual-report mock tree and does not call an LLM.
The baseline is a deterministic PageIndex-style single-path tree route that
illustrates the local-routing failure mode: it follows the strongest branch and
returns one leaf. The graph retriever then uses query-conditioned Personalized
PageRank to recover related supporting evidence from sibling/adjacent sections.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pageindex.graph import GraphRetriever


QUERY = "What caused the decline in operating cash flow?"

MOCK_TREE: dict[str, Any] = {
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
                    "text": (
                        "Net cash provided by operating activities decreased primarily due to "
                        "working capital changes, including higher inventory and accounts receivable."
                    ),
                },
                {
                    "node_id": "working_capital",
                    "title": "Working Capital",
                    "summary": "Working capital increased because of inventory build and delayed customer payments.",
                    "start_index": 59,
                    "end_index": 62,
                    "text": (
                        "The increase in working capital reflected inventory purchases and slower "
                        "collections from customers."
                    ),
                },
            ],
        },
    ],
}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Show the difference between PageIndex tree routing and PageIndex + PPR."
    )
    parser.add_argument("--query", default=QUERY)
    parser.add_argument("--top_k", type=int, default=4)
    args = parser.parse_args()

    routed_path = pageindex_style_single_path_route(MOCK_TREE, args.query)
    routed_leaf = routed_path[-1]

    print("Query")
    print(args.query)

    print("\nPageIndex-style single-path tree route")
    print(" -> ".join(node["node_id"] for node in routed_path))
    print(f"Selected evidence node: {routed_leaf['node_id']} | title={routed_leaf.get('title')}")
    print("Missed supporting evidence: working_capital")

    retriever = GraphRetriever(MOCK_TREE, retrieve_top_k=args.top_k)
    bundle = retriever.retrieve(args.query, top_k=args.top_k, token_budget=900)

    print("\nPageRankRAG graph retrieval")
    for index, result in enumerate(bundle.selected_nodes, start=1):
        print(
            f"{index}. {result.node_id:<16} final={result.score:.4f} "
            f"ppr={result.ppr_score:.4f} seed={result.seed_score:.4f} "
            f"pages={_page_range(result.node.start_index, result.node.end_index)} "
            f"title={result.node.title}"
        )

    print("\nWhy the result differs")
    print("- cash_flow is the strongest lexical seed for the query.")
    print("- PPR propagates relevance through parent-child, sibling, and page-adjacency edges.")
    print("- working_capital receives graph relevance even though it is not the top lexical seed.")
    print("- The final context contains both direct and supporting evidence with citations.")

    print("\nCitations")
    for citation in bundle.citations:
        print(
            f"- {citation['node_id']}: {citation['title']} "
            f"pages={_page_range(citation.get('start_index'), citation.get('end_index'))} "
            f"score={citation['score']:.4f}"
        )

    print("\nContext preview")
    print(bundle.context_text[:1600])


def pageindex_style_single_path_route(tree: dict[str, Any], query: str) -> list[dict[str, Any]]:
    """Deterministic single-path tree route used only to illustrate local routing."""
    path = [tree]
    current = tree
    while current.get("nodes") or current.get("children"):
        children = list(current.get("nodes") or []) + list(current.get("children") or [])
        current = max(children, key=lambda node: _lexical_overlap(query, node))
        path.append(current)
    return path


def _lexical_overlap(query: str, node: dict[str, Any]) -> float:
    query_terms = set(_tokens(query))
    node_text = " ".join(
        str(node.get(field) or "") for field in ("title", "summary", "text", "content")
    )
    node_terms = _tokens(node_text)
    if not query_terms or not node_terms:
        return 0.0
    title_bonus = 2.0 * len(query_terms.intersection(_tokens(str(node.get("title") or ""))))
    return title_bonus + len(query_terms.intersection(node_terms))


def _tokens(text: str) -> list[str]:
    stopwords = {"a", "an", "and", "are", "by", "for", "in", "of", "the", "to", "what"}
    return [token for token in re.findall(r"[A-Za-z0-9]+", text.lower()) if token not in stopwords]


def _page_range(start_index: int | None, end_index: int | None) -> str:
    if start_index is None and end_index is None:
        return "n/a"
    if start_index == end_index or end_index is None:
        return str(start_index)
    return f"{start_index}-{end_index}"


if __name__ == "__main__":
    main()
