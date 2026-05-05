"""Run PageIndex graph retrieval with query-conditioned Personalized PageRank."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pageindex.graph import GraphRetriever


def main() -> None:
    parser = argparse.ArgumentParser(description="Run GraphRetriever on a PageIndex tree JSON file.")
    parser.add_argument("--tree_path", required=True, help="Path to an existing PageIndex tree JSON file.")
    parser.add_argument("--query", required=True, help="Retrieval query.")
    parser.add_argument("--top_k", type=int, default=8, help="Number of nodes to return.")
    parser.add_argument("--token_budget", type=int, default=6000, help="Approximate context token budget.")
    parser.add_argument("--damping", type=float, default=0.85, help="Personalized PageRank damping factor.")
    parser.add_argument("--seed_top_k", type=int, default=20, help="Number of lexical seed nodes.")
    parser.add_argument("--show_debug", action="store_true", help="Print debug metadata.")
    args = parser.parse_args()

    tree = _load_tree(args.tree_path)
    retriever = GraphRetriever(
        tree,
        damping=args.damping,
        seed_top_k=args.seed_top_k,
        retrieve_top_k=args.top_k,
    )
    bundle = retriever.retrieve(
        query=args.query,
        top_k=args.top_k,
        token_budget=args.token_budget,
    )

    print("Selected nodes")
    for index, result in enumerate(bundle.selected_nodes, start=1):
        print(
            f"{index}. {result.node_id} | final={result.score:.6f} "
            f"ppr={result.ppr_score:.6f} seed={result.seed_score:.6f} "
            f"title={result.node.title or ''}"
        )

    print("\nCitations")
    print(json.dumps(bundle.citations, ensure_ascii=False, indent=2))

    print("\nContext preview")
    preview = bundle.context_text[:4000]
    print(preview)
    if len(bundle.context_text) > len(preview):
        print("\n[context truncated for preview]")

    if args.show_debug:
        print("\nDebug")
        print(json.dumps(bundle.debug, ensure_ascii=False, indent=2))


def _load_tree(path: str) -> dict | list[dict]:
    with open(path, "r", encoding="utf-8") as file:
        data = json.load(file)
    if isinstance(data, dict) and "structure" in data:
        return data["structure"]
    return data


if __name__ == "__main__":
    main()
