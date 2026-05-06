"""Compare PageIndex-style tree routing and PPR graph retrieval on expanded queries.

This script uses all query examples listed in the experiment discussion:
Disney free-cash-flow queries, Regulation Best Interest obligation queries,
Reg BI conflict/financial-incentive queries, and stress-test paraphrases.

It uses existing PageIndex tree JSON files and does not call an LLM or network API.
"""

from __future__ import annotations

import argparse
import csv
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

EXAMPLES_DIR = Path(__file__).resolve().parent
if str(EXAMPLES_DIR) not in sys.path:
    sys.path.insert(0, str(EXAMPLES_DIR))

from pageindex.graph import GraphRetriever
from realistic_retrieval_experiment import (
    RESULTS_DIR,
    flatten_nodes,
    load_tree,
    metrics_at_k,
    pageindex_style_tree_route,
)


@dataclass(frozen=True)
class ExpandedCase:
    group: str
    tree_file: str
    query: str
    gold_node_ids: tuple[str, ...]


DISNEY_GOLD = ("0028", "0029", "0033", "0038")
REG_OBLIGATION_GOLD = ("0018", "0019", "0020", "0021", "0022")
REG_CONFLICT_GOLD = ("0021", "0042", "0043", "0044", "0045", "0046", "0047", "0060")


CASES: tuple[ExpandedCase, ...] = (
    *[
        ExpandedCase("disney_free_cash_flow", "q1-fy25-earnings_structure.json", query, DISNEY_GOLD)
        for query in (
            "How did cash from operations and capital expenditures affect free cash flow?",
            "Why did free cash flow decrease despite higher cash provided by operations?",
            "What drove the change in free cash flow year over year?",
            "How did higher investments in parks, resorts, and other property affect free cash flow?",
            "What is the relationship between cash from operations, capital expenditures, and free cash flow?",
            "Which financial statement sections explain the change in Disney's free cash flow?",
            "How did operating cash flow compare with capital spending in Q1 fiscal 2025?",
            "What caused the difference between cash provided by operations and free cash flow?",
            "Where does the report reconcile operating cash flow to free cash flow?",
            "What evidence explains the $147 million decrease in free cash flow?",
        )
    ],
    *[
        ExpandedCase(
            "reg_bi_obligations",
            "Regulation Best Interest_proposed rule_structure.json",
            query,
            REG_OBLIGATION_GOLD,
        )
        for query in (
            "What obligations must broker-dealers satisfy under Regulation Best Interest?",
            "What are the main components of Regulation Best Interest?",
            "How do the disclosure, care, conflict, and recordkeeping obligations work together?",
            "Which sections define the broker-dealer obligations under Regulation Best Interest?",
            "What duties apply when a broker-dealer makes a recommendation to a retail customer?",
            "What does Regulation Best Interest require beyond disclosure alone?",
            "How does the proposed rule structure its best interest obligations?",
            "Which obligations are imposed on broker-dealers and associated persons?",
            "What evidence explains the components of the best interest obligation?",
            "Where does the proposal describe disclosure, care, conflicts, and record retention?",
        )
    ],
    *[
        ExpandedCase(
            "reg_bi_conflicts",
            "Regulation Best Interest_proposed rule_structure.json",
            query,
            REG_CONFLICT_GOLD,
        )
        for query in (
            "How must broker-dealers handle material conflicts of interest and financial incentives?",
            "What policies must broker-dealers maintain for conflicts caused by financial incentives?",
            "When must conflicts be disclosed, mitigated, or eliminated?",
            "How does Regulation Best Interest treat material conflicts associated with recommendations?",
            "What is required for conflicts arising from compensation or other financial incentives?",
            "Which sections explain conflict identification, disclosure, mitigation, and elimination?",
            "How are financial incentive conflicts different from other material conflicts?",
            "What evidence describes the written policies and procedures for conflicts of interest?",
            "What obligations apply to conflicts tied to a securities recommendation?",
            "Where does the rule discuss mitigating or eliminating financial incentive conflicts?",
        )
    ],
    *[
        ExpandedCase("stress_test_disney", "q1-fy25-earnings_structure.json", query, DISNEY_GOLD)
        for query in (
            "Why did Disney's free cash flow change?",
            "How do operating cash flow and capital expenditures together explain free cash flow?",
            "Which pages support the free cash flow reconciliation?",
            "What financial information explains Disney's cash generation and spending?",
            "Why did higher operating cash not translate into higher free cash flow?",
        )
    ],
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run expanded query comparison.")
    parser.add_argument("--top_k", type=int, default=5)
    parser.add_argument("--group", choices=sorted({case.group for case in CASES}))
    parser.add_argument("--csv_output", help="Optional CSV path for per-query metrics.")
    args = parser.parse_args()

    cases = [case for case in CASES if args.group in (None, case.group)]
    tree_cache: dict[str, Any] = {}
    rows: list[dict[str, Any]] = []

    print(f"Running {len(cases)} queries at top_k={args.top_k}")
    print("method, group, recall, precision, mrr, ndcg, hits, query")

    for index, case in enumerate(cases, start=1):
        tree = tree_cache.setdefault(case.tree_file, load_tree(RESULTS_DIR / case.tree_file))
        baseline_ids = pageindex_style_tree_route(tree, case.query, top_k=args.top_k)
        ppr_bundle = GraphRetriever(tree, retrieve_top_k=args.top_k, seed_top_k=20).retrieve(
            case.query,
            top_k=args.top_k,
            return_context=False,
        )
        ppr_ids = [result.node_id for result in ppr_bundle.selected_nodes]

        for method, node_ids in (
            ("tree_route", baseline_ids),
            ("ppr_graph", ppr_ids),
        ):
            metric = metrics_at_k(node_ids, case.gold_node_ids, args.top_k)
            hits = [node_id for node_id in node_ids[: args.top_k] if node_id in case.gold_node_ids]
            row = {
                "query_index": index,
                "group": case.group,
                "method": method,
                "recall": metric["recall"],
                "precision": metric["precision"],
                "mrr": metric["mrr"],
                "ndcg": metric["ndcg"],
                "hits": " ".join(hits),
                "top_nodes": " ".join(node_ids[: args.top_k]),
                "query": case.query,
            }
            rows.append(row)
            print(
                f"{method}, {case.group}, {metric['recall']:.3f}, {metric['precision']:.3f}, "
                f"{metric['mrr']:.3f}, {metric['ndcg']:.3f}, [{row['hits']}], {case.query}"
            )

    print_summary(rows)
    print_query_examples(rows, limit=5)

    if args.csv_output:
        write_csv(Path(args.csv_output), rows)
        print(f"\nWrote CSV: {args.csv_output}")


def print_summary(rows: list[dict[str, Any]]) -> None:
    print("\nAggregate by method")
    for method in sorted({row["method"] for row in rows}):
        method_rows = [row for row in rows if row["method"] == method]
        print_summary_line(method, method_rows)

    print("\nAggregate by group and method")
    for group in sorted({row["group"] for row in rows}):
        for method in ("tree_route", "ppr_graph"):
            group_rows = [row for row in rows if row["group"] == group and row["method"] == method]
            print_summary_line(f"{group}/{method}", group_rows)


def print_summary_line(label: str, rows: list[dict[str, Any]]) -> None:
    print(
        f"{label:<36} "
        f"n={len(rows):>2} "
        f"Recall={average(rows, 'recall'):.3f} "
        f"Precision={average(rows, 'precision'):.3f} "
        f"MRR={average(rows, 'mrr'):.3f} "
        f"nDCG={average(rows, 'ndcg'):.3f}"
    )


def print_query_examples(rows: list[dict[str, Any]], limit: int) -> None:
    ppr_rows = [row for row in rows if row["method"] == "ppr_graph"]
    improved = []
    by_key = {(row["query_index"], row["method"]): row for row in rows}
    for row in ppr_rows:
        baseline = by_key.get((row["query_index"], "tree_route"))
        if baseline and row["recall"] > baseline["recall"]:
            improved.append((row, baseline))

    print(f"\nExample queries where PPR improves Recall@k (showing {min(limit, len(improved))})")
    for ppr_row, baseline_row in improved[:limit]:
        print(
            f"- {ppr_row['query']}\n"
            f"  tree hits=[{baseline_row['hits']}] recall={baseline_row['recall']:.3f}; "
            f"ppr hits=[{ppr_row['hits']}] recall={ppr_row['recall']:.3f}"
        )


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def average(rows: list[dict[str, Any]], key: str) -> float:
    values = [float(row[key]) for row in rows]
    return sum(values) / len(values) if values else 0.0


if __name__ == "__main__":
    main()
