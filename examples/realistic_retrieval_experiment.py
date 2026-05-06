"""Realistic retrieval experiment for PageIndex vs PageIndex + PPR.

This demo uses existing PageIndex tree JSON files from examples/documents/results.
It does not call an LLM or any external API.

The PageIndex baseline here is a deterministic single-route tree-search proxy:
it follows the highest lexical-overlap child at each level. This is useful for
demonstrating the local-routing failure mode. For a production benchmark, replace
`pageindex_style_tree_route` with the original LLM-guided PageIndex tree search.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pageindex.graph import GraphRetriever


RESULTS_DIR = ROOT / "examples" / "documents" / "results"


@dataclass(frozen=True)
class RetrievalCase:
    case_id: str
    tree_file: str
    query: str
    gold_node_ids: tuple[str, ...]


CASES: tuple[RetrievalCase, ...] = (
    RetrievalCase(
        case_id="disney_free_cash_flow",
        tree_file="q1-fy25-earnings_structure.json",
        query="How did cash from operations and capital expenditures affect free cash flow?",
        gold_node_ids=("0028", "0029", "0033", "0038"),
    ),
    RetrievalCase(
        case_id="reg_bi_obligations",
        tree_file="Regulation Best Interest_proposed rule_structure.json",
        query="What obligations must broker-dealers satisfy under Regulation Best Interest?",
        gold_node_ids=("0018", "0019", "0020", "0021", "0022"),
    ),
    RetrievalCase(
        case_id="reg_bi_conflicts",
        tree_file="Regulation Best Interest_proposed rule_structure.json",
        query="How must broker-dealers handle material conflicts of interest and financial incentives?",
        gold_node_ids=("0021", "0042", "0045", "0060"),
    ),
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run a realistic retrieval comparison on existing PageIndex trees."
    )
    parser.add_argument("--top_k", type=int, default=5)
    parser.add_argument("--case", choices=[case.case_id for case in CASES], help="Run one case only.")
    parser.add_argument("--show_context", action="store_true", help="Print PPR context preview.")
    args = parser.parse_args()

    cases = [case for case in CASES if args.case in (None, case.case_id)]
    all_rows: list[dict[str, float | str]] = []

    for case in cases:
        tree = load_tree(RESULTS_DIR / case.tree_file)
        nodes_by_id = flatten_nodes(tree)

        baseline_ids = pageindex_style_tree_route(tree, case.query, top_k=args.top_k)
        ppr_bundle = GraphRetriever(tree, retrieve_top_k=args.top_k, seed_top_k=20).retrieve(
            case.query,
            top_k=args.top_k,
            return_context=False,
        )
        ppr_ids = [result.node_id for result in ppr_bundle.selected_nodes]

        print_case_header(case)
        print_results(
            label="PageIndex-style tree route",
            node_ids=baseline_ids,
            nodes_by_id=nodes_by_id,
            gold_node_ids=case.gold_node_ids,
            top_k=args.top_k,
        )
        print_results(
            label="PageRankRAG PPR graph retrieval",
            node_ids=ppr_ids,
            nodes_by_id=nodes_by_id,
            gold_node_ids=case.gold_node_ids,
            top_k=args.top_k,
            scores={result.node_id: result.score for result in ppr_bundle.selected_nodes},
            ppr_scores={result.node_id: result.ppr_score for result in ppr_bundle.selected_nodes},
            seed_scores={result.node_id: result.seed_score for result in ppr_bundle.selected_nodes},
        )

        baseline_metrics = metrics_at_k(baseline_ids, case.gold_node_ids, args.top_k)
        ppr_metrics = metrics_at_k(ppr_ids, case.gold_node_ids, args.top_k)
        all_rows.append({"case": case.case_id, "method": "tree_route", **baseline_metrics})
        all_rows.append({"case": case.case_id, "method": "ppr_graph", **ppr_metrics})

        if args.show_context:
            context_bundle = GraphRetriever(tree, retrieve_top_k=args.top_k, seed_top_k=20).retrieve(
                case.query,
                top_k=args.top_k,
                token_budget=1200,
            )
            print("\nPPR context preview")
            print(context_bundle.context_text[:1800])

    print_summary(all_rows)


def load_tree(path: Path) -> dict[str, Any] | list[dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as file:
        data = json.load(file)
    return data.get("structure", data) if isinstance(data, dict) else data


def flatten_nodes(tree: dict[str, Any] | list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    nodes: dict[str, dict[str, Any]] = {}

    def walk(value: Any) -> None:
        if isinstance(value, dict):
            node_id = value.get("node_id") or value.get("id")
            if node_id:
                nodes[str(node_id)] = value
            for child in list(value.get("nodes") or []) + list(value.get("children") or []):
                walk(child)
        elif isinstance(value, list):
            for item in value:
                walk(item)

    walk(tree)
    return nodes


def pageindex_style_tree_route(
    tree: dict[str, Any] | list[dict[str, Any]],
    query: str,
    top_k: int,
) -> list[str]:
    """Single-path tree route proxy for the PageIndex local-routing behavior."""
    root = {"node_id": "_synthetic_root", "nodes": tree} if isinstance(tree, list) else tree
    current = root
    route: list[str] = []
    while isinstance(current, dict):
        children = list(current.get("nodes") or []) + list(current.get("children") or [])
        if not children:
            break
        current = max(children, key=lambda node: lexical_overlap(query, node))
        node_id = current.get("node_id") or current.get("id")
        if node_id:
            route.append(str(node_id))
    return route[:top_k]


def lexical_overlap(query: str, node: dict[str, Any]) -> float:
    query_terms = set(tokens(query))
    if not query_terms:
        return 0.0
    title_terms = set(tokens(str(node.get("title") or "")))
    summary_terms = set(tokens(str(node.get("summary") or "")))
    text_terms = set(tokens(str(node.get("text") or node.get("content") or "")))
    return (
        3.0 * len(query_terms & title_terms)
        + 2.0 * len(query_terms & summary_terms)
        + 1.0 * len(query_terms & text_terms)
    )


def tokens(text: str) -> list[str]:
    stopwords = {
        "a",
        "an",
        "and",
        "are",
        "by",
        "for",
        "from",
        "how",
        "in",
        "must",
        "of",
        "the",
        "to",
        "under",
        "what",
        "with",
    }
    return [token for token in re.findall(r"[A-Za-z0-9]+", text.lower()) if token not in stopwords]


def print_case_header(case: RetrievalCase) -> None:
    print("\n" + "=" * 96)
    print(f"Case: {case.case_id}")
    print(f"Tree: {case.tree_file}")
    print(f"Query: {case.query}")
    print(f"Gold evidence nodes: {', '.join(case.gold_node_ids)}")


def print_results(
    label: str,
    node_ids: list[str],
    nodes_by_id: dict[str, dict[str, Any]],
    gold_node_ids: tuple[str, ...],
    top_k: int,
    scores: dict[str, float] | None = None,
    ppr_scores: dict[str, float] | None = None,
    seed_scores: dict[str, float] | None = None,
) -> None:
    scores = scores or {}
    ppr_scores = ppr_scores or {}
    seed_scores = seed_scores or {}
    metric = metrics_at_k(node_ids, gold_node_ids, top_k)
    print(f"\n{label}")
    print(
        f"Recall@{top_k}={metric['recall']:.3f} "
        f"Precision@{top_k}={metric['precision']:.3f} "
        f"MRR={metric['mrr']:.3f} nDCG@{top_k}={metric['ndcg']:.3f}"
    )
    for rank, node_id in enumerate(node_ids[:top_k], start=1):
        node = nodes_by_id.get(node_id, {})
        marker = "*" if node_id in gold_node_ids else " "
        score_part = ""
        if node_id in scores:
            score_part = (
                f" final={scores[node_id]:.4f}"
                f" ppr={ppr_scores.get(node_id, 0.0):.4f}"
                f" seed={seed_scores.get(node_id, 0.0):.4f}"
            )
        print(
            f"{marker} {rank:>2}. {node_id:<5} pages={page_range(node)}"
            f"{score_part} title={node.get('title', '')}"
        )


def metrics_at_k(
    node_ids: list[str],
    gold_node_ids: tuple[str, ...],
    top_k: int,
) -> dict[str, float]:
    ranked = node_ids[:top_k]
    gold = set(gold_node_ids)
    hits = [node_id for node_id in ranked if node_id in gold]
    recall = len(set(hits)) / len(gold) if gold else 0.0
    precision = len(hits) / top_k if top_k else 0.0
    mrr = 0.0
    for index, node_id in enumerate(ranked, start=1):
        if node_id in gold:
            mrr = 1.0 / index
            break
    dcg = sum(1.0 / math.log2(index + 1) for index, node_id in enumerate(ranked, start=1) if node_id in gold)
    ideal_hits = min(len(gold), top_k)
    idcg = sum(1.0 / math.log2(index + 1) for index in range(1, ideal_hits + 1))
    ndcg = dcg / idcg if idcg else 0.0
    return {"recall": recall, "precision": precision, "mrr": mrr, "ndcg": ndcg}


def page_range(node: dict[str, Any]) -> str:
    start = node.get("start_index")
    end = node.get("end_index")
    if start is None and end is None:
        return "n/a"
    if start == end or end is None:
        return str(start)
    return f"{start}-{end}"


def print_summary(rows: list[dict[str, float | str]]) -> None:
    print("\n" + "=" * 96)
    print("Aggregate metrics")
    methods = sorted({str(row["method"]) for row in rows})
    for method in methods:
        method_rows = [row for row in rows if row["method"] == method]
        print(
            f"{method:<12} "
            f"Recall={average(method_rows, 'recall'):.3f} "
            f"Precision={average(method_rows, 'precision'):.3f} "
            f"MRR={average(method_rows, 'mrr'):.3f} "
            f"nDCG={average(method_rows, 'ndcg'):.3f}"
        )


def average(rows: list[dict[str, float | str]], key: str) -> float:
    values = [float(row[key]) for row in rows]
    return sum(values) / len(values) if values else 0.0


if __name__ == "__main__":
    main()
