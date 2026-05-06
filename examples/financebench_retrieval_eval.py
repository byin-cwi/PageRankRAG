"""FinanceBench retrieval validation for PageIndex-style routing vs PPR graph retrieval.

This script evaluates retrieval only. It does not call an LLM and does not grade
final generated answers. FinanceBench provides gold evidence text, so this demo
constructs PageIndex-compatible evidence trees from the benchmark annotations:

doc -> evidence pages -> evidence snippets

The default mode is doc-scoped, which mirrors the common FinanceBench setup where
the question is evaluated against its associated filing/document. Metrics are
computed only over evidence leaf nodes, not parent page/doc nodes.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pageindex.graph import GraphRetriever


DEFAULT_DATA = ROOT / "data" / "financebench" / "financebench_merged.jsonl"


@dataclass(frozen=True)
class FinanceBenchCase:
    row: dict[str, Any]
    tree: dict[str, Any]
    gold_node_ids: tuple[str, ...]
    candidate_evidence_count: int


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate retrieval on FinanceBench gold evidence.")
    parser.add_argument("--financebench_jsonl", default=str(DEFAULT_DATA))
    parser.add_argument("--top_k", type=int, default=5)
    parser.add_argument(
        "--min_doc_evidence",
        type=int,
        default=4,
        help="Skip doc-scoped cases whose document has fewer evidence snippets.",
    )
    parser.add_argument("--limit", type=int, help="Optional number of cases to run.")
    parser.add_argument("--output_csv", default="examples/outputs/financebench_retrieval_eval_top5.csv")
    args = parser.parse_args()

    rows = load_jsonl(Path(args.financebench_jsonl))
    cases = build_doc_scoped_cases(rows, min_doc_evidence=args.min_doc_evidence)
    if args.limit:
        cases = cases[: args.limit]

    result_rows: list[dict[str, Any]] = []
    print(
        f"Running FinanceBench retrieval validation: cases={len(cases)} "
        f"top_k={args.top_k} min_doc_evidence={args.min_doc_evidence}"
    )
    print("method, recall, precision, mrr, ndcg, hits, financebench_id, doc_name, question")

    for case in cases:
        question = str(case.row.get("question") or "")
        tree_ids = pageindex_style_evidence_route(case.tree, question, top_k=args.top_k)
        ppr_ids = ppr_evidence_retrieval(case.tree, question, top_k=args.top_k)

        for method, node_ids in (("tree_route", tree_ids), ("ppr_graph", ppr_ids)):
            metrics = metrics_at_k(node_ids, case.gold_node_ids, args.top_k)
            hits = [node_id for node_id in node_ids[: args.top_k] if node_id in case.gold_node_ids]
            result = {
                "financebench_id": case.row.get("financebench_id"),
                "doc_name": case.row.get("doc_name"),
                "company": case.row.get("company"),
                "question_type": case.row.get("question_type"),
                "question_reasoning": case.row.get("question_reasoning"),
                "candidate_evidence_count": case.candidate_evidence_count,
                "method": method,
                "top_k": args.top_k,
                "recall": metrics["recall"],
                "precision": metrics["precision"],
                "mrr": metrics["mrr"],
                "ndcg": metrics["ndcg"],
                "hits": " ".join(hits),
                "top_nodes": " ".join(node_ids[: args.top_k]),
                "gold_nodes": " ".join(case.gold_node_ids),
                "question": question,
                "answer": case.row.get("answer"),
                "justification": case.row.get("justification"),
            }
            result_rows.append(result)
            print(
                f"{method}, {metrics['recall']:.3f}, {metrics['precision']:.3f}, "
                f"{metrics['mrr']:.3f}, {metrics['ndcg']:.3f}, [{result['hits']}], "
                f"{result['financebench_id']}, {result['doc_name']}, {question}"
            )

    print_summary(result_rows)
    write_csv(Path(args.output_csv), result_rows)
    print(f"\nWrote CSV: {args.output_csv}")


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def build_doc_scoped_cases(
    rows: list[dict[str, Any]],
    min_doc_evidence: int,
) -> list[FinanceBenchCase]:
    evidence_by_doc: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        doc_name = str(row.get("doc_name") or "")
        for evidence_index, evidence in enumerate(row.get("evidence") or []):
            node_id = evidence_node_id(row, evidence_index)
            evidence_by_doc[doc_name].append(
                {
                    "node_id": node_id,
                    "row": row,
                    "evidence": evidence,
                    "evidence_index": evidence_index,
                }
            )

    cases: list[FinanceBenchCase] = []
    for row in rows:
        doc_name = str(row.get("doc_name") or "")
        doc_evidence = evidence_by_doc.get(doc_name, [])
        if len(doc_evidence) < min_doc_evidence:
            continue
        tree = build_evidence_tree(row, doc_evidence)
        gold_node_ids = tuple(
            evidence_node_id(row, evidence_index)
            for evidence_index, _ in enumerate(row.get("evidence") or [])
        )
        if gold_node_ids:
            cases.append(
                FinanceBenchCase(
                    row=row,
                    tree=tree,
                    gold_node_ids=gold_node_ids,
                    candidate_evidence_count=len(doc_evidence),
                )
            )
    return cases


def build_evidence_tree(
    query_row: dict[str, Any],
    doc_evidence: list[dict[str, Any]],
) -> dict[str, Any]:
    pages: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for item in doc_evidence:
        evidence = item["evidence"]
        page = optional_int(evidence.get("evidence_page_num")) or 0
        pages[page].append(item)

    page_nodes: list[dict[str, Any]] = []
    for page in sorted(pages):
        evidence_nodes = [
            {
                "node_id": item["node_id"],
                "title": f"Evidence snippet {item['evidence_index'] + 1}",
                "summary": None,
                "text": str(item["evidence"].get("evidence_text") or ""),
                "start_index": page if page > 0 else None,
                "end_index": page if page > 0 else None,
                "node_type": "paragraph",
                "metadata": {
                    "source": "financebench_evidence",
                    "financebench_id": item["row"].get("financebench_id"),
                    "doc_name": item["row"].get("doc_name"),
                    "answer": item["row"].get("answer"),
                    "evidence_index": item["evidence_index"],
                },
            }
            for item in pages[page]
        ]
        page_summary = " ".join(node["text"][:300] for node in evidence_nodes[:3])
        page_nodes.append(
            {
                "node_id": f"page_{page}",
                "title": f"Evidence page {page}" if page > 0 else "Evidence page unknown",
                "summary": page_summary,
                "start_index": page if page > 0 else None,
                "end_index": page if page > 0 else None,
                "nodes": evidence_nodes,
            }
        )

    return {
        "node_id": f"doc_{safe_id(query_row.get('doc_name'))}",
        "title": str(query_row.get("doc_name") or ""),
        "summary": f"{query_row.get('company', '')} {query_row.get('doc_type', '')} {query_row.get('doc_period', '')}",
        "nodes": page_nodes,
    }


def pageindex_style_evidence_route(
    tree: dict[str, Any],
    query: str,
    top_k: int,
) -> list[str]:
    """Single-path tree routing proxy, filtered to evidence leaf nodes."""
    current = tree
    route: list[str] = []
    while isinstance(current, dict):
        children = list(current.get("nodes") or []) + list(current.get("children") or [])
        if not children:
            break
        current = max(children, key=lambda node: lexical_overlap(query, node))
        if is_evidence_node(current):
            route.append(str(current["node_id"]))
    return route[:top_k]


def ppr_evidence_retrieval(tree: dict[str, Any], query: str, top_k: int) -> list[str]:
    bundle = GraphRetriever(tree, retrieve_top_k=top_k * 6, seed_top_k=30).retrieve(
        query,
        top_k=top_k * 6,
        return_context=False,
    )
    evidence_ids: list[str] = []
    for result in bundle.selected_nodes:
        if result.node.metadata.get("source") == "financebench_evidence":
            evidence_ids.append(result.node_id)
        if len(evidence_ids) >= top_k:
            break
    return evidence_ids


def lexical_overlap(query: str, node: dict[str, Any]) -> float:
    query_terms = set(tokens(query))
    title_terms = set(tokens(str(node.get("title") or "")))
    summary_terms = set(tokens(str(node.get("summary") or "")))
    text_terms = set(tokens(str(node.get("text") or node.get("content") or "")))
    return (
        3.0 * len(query_terms & title_terms)
        + 2.0 * len(query_terms & summary_terms)
        + 1.0 * len(query_terms & text_terms)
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
    ideal_hits = min(len(gold), top_k)
    dcg = sum(
        1.0 / math.log2(index + 1)
        for index, node_id in enumerate(ranked, start=1)
        if node_id in gold
    )
    idcg = sum(1.0 / math.log2(index + 1) for index in range(1, ideal_hits + 1))
    ndcg = dcg / idcg if idcg else 0.0
    return {"recall": recall, "precision": precision, "mrr": mrr, "ndcg": ndcg}


def print_summary(rows: list[dict[str, Any]]) -> None:
    print("\nAggregate by method")
    for method in sorted({row["method"] for row in rows}):
        method_rows = [row for row in rows if row["method"] == method]
        print(
            f"{method:<12} n={len(method_rows):>3} "
            f"Recall={average(method_rows, 'recall'):.3f} "
            f"Precision={average(method_rows, 'precision'):.3f} "
            f"MRR={average(method_rows, 'mrr'):.3f} "
            f"nDCG={average(method_rows, 'ndcg'):.3f}"
        )

    print("\nAggregate by question_type and method")
    for question_type in sorted({str(row["question_type"]) for row in rows}):
        for method in ("tree_route", "ppr_graph"):
            subset = [
                row
                for row in rows
                if str(row["question_type"]) == question_type and row["method"] == method
            ]
            if subset:
                print(
                    f"{question_type}/{method:<12} n={len(subset):>3} "
                    f"Recall={average(subset, 'recall'):.3f} "
                    f"Precision={average(subset, 'precision'):.3f} "
                    f"MRR={average(subset, 'mrr'):.3f} "
                    f"nDCG={average(subset, 'ndcg'):.3f}"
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


def is_evidence_node(node: dict[str, Any]) -> bool:
    metadata = node.get("metadata")
    return isinstance(metadata, dict) and metadata.get("source") == "financebench_evidence"


def evidence_node_id(row: dict[str, Any], evidence_index: int) -> str:
    return f"ev_{safe_id(row.get('financebench_id'))}_{evidence_index}"


def evidence_title(row: dict[str, Any], evidence_index: int) -> str:
    question = str(row.get("question") or "")
    return f"Evidence {evidence_index + 1}: {question[:90]}"


def safe_id(value: object) -> str:
    return re.sub(r"[^A-Za-z0-9_]+", "_", str(value or "")).strip("_")


def optional_int(value: object) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def tokens(text: str) -> list[str]:
    stopwords = {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "by",
        "for",
        "from",
        "give",
        "how",
        "in",
        "is",
        "of",
        "on",
        "or",
        "question",
        "response",
        "shown",
        "the",
        "to",
        "what",
        "which",
        "with",
        "you",
    }
    return [token for token in re.findall(r"[A-Za-z0-9]+", text.lower()) if token not in stopwords]


if __name__ == "__main__":
    main()
