"""Build a DocumentGraph from an existing PageIndex tree JSON file."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pageindex.graph import DocumentGraphBuilder


def main() -> None:
    parser = argparse.ArgumentParser(description="Build graph stats from a PageIndex tree JSON file.")
    parser.add_argument("--tree_path", required=True, help="Path to an existing PageIndex tree JSON file.")
    parser.add_argument("--output_path", help="Optional path to save graph JSON.")
    args = parser.parse_args()

    tree = _load_tree(args.tree_path)
    graph = DocumentGraphBuilder().build(tree)
    stats = graph.stats()
    print("Graph stats")
    print(json.dumps(stats, ensure_ascii=False, indent=2))

    if args.output_path:
        with open(args.output_path, "w", encoding="utf-8") as file:
            json.dump(graph.to_dict(), file, ensure_ascii=False, indent=2)
        print(f"Saved graph JSON to {args.output_path}")


def _load_tree(path: str) -> dict | list[dict]:
    with open(path, "r", encoding="utf-8") as file:
        data = json.load(file)
    if isinstance(data, dict) and "structure" in data:
        return data["structure"]
    return data


if __name__ == "__main__":
    main()
