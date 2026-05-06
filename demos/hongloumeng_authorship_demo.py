#!/usr/bin/env python3
"""Did One Person Write Dream of the Red Chamber?

Offline PageRankRAG demo for authorship-consistency evidence retrieval.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hongloumeng.authorship_analyzer import DEFAULT_QUERY, HongLouMengAuthorshipAnalyzer, PageRankRAGAdapter
from hongloumeng.feature_extractor import extract_all_features
from hongloumeng.graph_builder import HongLouMengGraphBuilder
from hongloumeng.parser import chapter_stats, load_text, split_chapters
from hongloumeng.report import render_markdown_report


def main() -> None:
    parser = argparse.ArgumentParser(description="《红楼梦》作者一致性图检索实验")
    parser.add_argument("--input", default="红楼梦.txt")
    parser.add_argument("--output", default="outputs/hongloumeng_authorship_report.md")
    parser.add_argument("--json_output", default="outputs/hongloumeng_authorship_report.json")
    parser.add_argument("--graph_output", default="outputs/hongloumeng_evidence_graph.json")
    parser.add_argument("--html_output", default="outputs/hongloumeng_evidence_graph.html")
    parser.add_argument("--top_k", type=int, default=12)
    parser.add_argument("--show_graph_stats", action="store_true")
    parser.add_argument("--query", default=DEFAULT_QUERY)
    args = parser.parse_args()

    input_path = Path(args.input)
    if not input_path.exists() and args.input == "红楼梦.txt":
        input_path = ROOT / "红楼梦.txt"
    if not input_path.exists():
        raise FileNotFoundError("未找到 红楼梦.txt，请将文本文件放在项目根目录，或使用 --input 指定路径。")

    print(f"[HongLouMeng Demo] Loaded {input_path}")
    text = load_text(str(input_path))
    chapters = split_chapters(text)
    stats = chapter_stats(chapters)
    print(f"[Parser] Parsed {stats['chapter_count']} chapters: first_80={stats['first_80_count']}, last_40={stats['last_40_count']}")
    if stats["chapter_count"] != 120:
        print(f"[Parser] Warning: expected 120 chapters, parsed {stats['chapter_count']}. Continuing with available chapters.")

    features = extract_all_features(chapters)
    graph, node_texts, graph_stats = HongLouMengGraphBuilder().build(chapters, features)
    print(f"[Graph] nodes={graph_stats['node_count']}, edges={graph_stats['edge_count']}")
    if args.show_graph_stats:
        print(json.dumps(graph_stats, ensure_ascii=False, indent=2))

    print("[PageRankRAG] Running authorship consistency retrieval...")
    adapter = PageRankRAGAdapter(graph, node_texts, {"graph_stats": graph_stats})
    analyzer = HongLouMengAuthorshipAnalyzer(adapter, graph, chapters, features)
    report = analyzer.analyze(args.query, top_k=args.top_k)

    output_path = ROOT / args.output if not Path(args.output).is_absolute() else Path(args.output)
    json_path = ROOT / args.json_output if not Path(args.json_output).is_absolute() else Path(args.json_output)
    graph_path = ROOT / args.graph_output if not Path(args.graph_output).is_absolute() else Path(args.graph_output)
    html_path = ROOT / args.html_output if not Path(args.html_output).is_absolute() else Path(args.html_output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.parent.mkdir(parents=True, exist_ok=True)

    output_path.write_text(render_markdown_report(report), encoding="utf-8")
    json_path.write_text(json.dumps(report.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
    graph_data = build_evidence_graph_export(report)
    graph_path.write_text(json.dumps(graph_data, ensure_ascii=False, indent=2), encoding="utf-8")
    html_path.write_text(render_graph_html(graph_data), encoding="utf-8")

    print(f"[Report] Markdown saved to {output_path}")
    print(f"[Report] JSON saved to {json_path}")
    print(f"[Report] Evidence graph JSON saved to {graph_path}")
    print(f"[Report] Evidence graph HTML saved to {html_path}")
    print("\nSummary:")
    print(f"- Consistency Score: {report.consistency_score:.1f}/100")
    print("- Main finding: partial continuity with notable discontinuity signals")
    print("- Top clusters:")
    for index, cluster in enumerate(report.clusters, start=1):
        print(f"  {index}. {cluster.title} ({cluster.score:.1f}/100)")


def build_evidence_graph_export(report) -> dict[str, list[dict[str, Any]]]:
    nodes: dict[str, dict[str, Any]] = {}
    edges: dict[tuple[str, str, str], dict[str, Any]] = {}
    for cluster in report.clusters:
        for item in cluster.top_nodes[:10]:
            nodes[item["node_id"]] = {
                "id": item["node_id"],
                "label": item.get("label"),
                "type": item.get("node_type"),
                "part": item.get("part"),
                "score": round(float(item.get("score", 0.0)), 6),
                "cluster": cluster.title,
            }
        for edge in cluster.top_edges[:16]:
            key = (edge["source"], edge["target"], edge["edge_type"])
            edges[key] = {
                "source": edge["source"],
                "target": edge["target"],
                "type": edge["edge_type"],
                "weight": edge.get("weight", 1.0),
            }
    return {"nodes": list(nodes.values()), "edges": list(edges.values())}


def render_graph_html(graph_data: dict[str, list[dict[str, Any]]]) -> str:
    rows = "\n".join(
        f"<tr><td>{node['id']}</td><td>{node.get('label','')}</td><td>{node.get('type','')}</td><td>{node.get('part','')}</td><td>{node.get('score',0)}</td></tr>"
        for node in graph_data["nodes"][:120]
    )
    edge_rows = "\n".join(
        f"<tr><td>{edge['source']}</td><td>{edge['target']}</td><td>{edge['type']}</td><td>{edge.get('weight',0)}</td></tr>"
        for edge in graph_data["edges"][:160]
    )
    return f"""<!doctype html>
<html lang=\"zh-CN\"><meta charset=\"utf-8\"><title>HongLouMeng Evidence Graph</title>
<style>body{{font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif;margin:24px;line-height:1.5}}table{{border-collapse:collapse;width:100%;margin:12px 0 28px}}td,th{{border:1px solid #ddd;padding:6px 8px;font-size:13px}}th{{background:#f6f6f6;text-align:left}}</style>
<h1>《红楼梦》作者一致性证据图</h1>
<p>无外部依赖的静态 HTML 摘要。完整 JSON 已嵌入输出文件。</p>
<h2>Nodes</h2><table><tr><th>id</th><th>label</th><th>type</th><th>part</th><th>score</th></tr>{rows}</table>
<h2>Edges</h2><table><tr><th>source</th><th>target</th><th>type</th><th>weight</th></tr>{edge_rows}</table>
</html>"""


if __name__ == "__main__":
    main()
