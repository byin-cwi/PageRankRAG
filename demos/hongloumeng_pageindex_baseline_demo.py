#!/usr/bin/env python3
"""Offline PageIndex-style baseline for the HongLouMeng authorship demo."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hongloumeng.feature_extractor import extract_all_features
from hongloumeng.pageindex_baseline import (
    build_pageindex_tree,
    render_pageindex_baseline_markdown,
    run_pageindex_authorship_baseline,
)
from hongloumeng.parser import chapter_stats, load_text, split_chapters


def main() -> None:
    parser = argparse.ArgumentParser(description="PageIndex-style 《红楼梦》作者一致性章节检索 baseline")
    parser.add_argument("--input", default="红楼梦.txt")
    parser.add_argument("--output", default="outputs/hongloumeng_pageindex_baseline_report.md")
    parser.add_argument("--json_output", default="outputs/hongloumeng_pageindex_baseline_report.json")
    parser.add_argument("--tree_output", default="outputs/hongloumeng_pageindex_tree.json")
    parser.add_argument("--top_k", type=int, default=12)
    args = parser.parse_args()

    input_path = Path(args.input)
    if not input_path.exists() and args.input == "红楼梦.txt":
        input_path = ROOT / "红楼梦.txt"
    if not input_path.exists():
        raise FileNotFoundError("未找到 红楼梦.txt，请将文本文件放在项目根目录，或使用 --input 指定路径。")

    print(f"[PageIndex Baseline] Loaded {input_path}")
    chapters = split_chapters(load_text(str(input_path)))
    stats = chapter_stats(chapters)
    print(f"[Parser] Parsed {stats['chapter_count']} chapters: first_80={stats['first_80_count']}, last_40={stats['last_40_count']}")
    features = extract_all_features(chapters)
    tree = build_pageindex_tree(chapters, features)
    report = run_pageindex_authorship_baseline(chapters, features, top_k=args.top_k)

    ppr_path = ROOT / "outputs/hongloumeng_authorship_report.json"
    ppr_report = json.loads(ppr_path.read_text(encoding="utf-8")) if ppr_path.exists() else None

    output_path = ROOT / args.output if not Path(args.output).is_absolute() else Path(args.output)
    json_path = ROOT / args.json_output if not Path(args.json_output).is_absolute() else Path(args.json_output)
    tree_path = ROOT / args.tree_output if not Path(args.tree_output).is_absolute() else Path(args.tree_output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(render_pageindex_baseline_markdown(report, ppr_report), encoding="utf-8")
    json_path.write_text(json.dumps(report.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
    tree_path.write_text(json.dumps(tree, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"[Report] Markdown saved to {output_path}")
    print(f"[Report] JSON saved to {json_path}")
    print(f"[Tree] PageIndex-compatible tree saved to {tree_path}")
    print("\nSummary:")
    print(f"- Baseline avg score: {report.stats['avg_score']}/100")
    print(f"- Clusters covering both parts: {report.stats['clusters_with_both_parts']}/{report.stats['cluster_count']}")
    print("- Main finding: PageIndex-style tree retrieval locates chapters; PageRankRAG exposes evidence graph propagation.")


if __name__ == "__main__":
    main()
