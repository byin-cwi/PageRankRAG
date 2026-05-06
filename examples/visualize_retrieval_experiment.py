"""Generate an SVG visualization for the realistic retrieval experiment."""

from __future__ import annotations

import argparse
import html
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pageindex.graph import GraphRetriever
from realistic_retrieval_experiment import (
    CASES,
    RESULTS_DIR,
    flatten_nodes,
    load_tree,
    metrics_at_k,
    pageindex_style_tree_route,
)


COLORS = {
    "tree_route": "#8A8F98",
    "ppr_graph": "#1F6FEB",
    "hit": "#16A34A",
    "miss": "#D0D7DE",
    "text": "#24292F",
    "muted": "#57606A",
    "panel": "#F6F8FA",
    "axis": "#D0D7DE",
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Create an SVG comparison of tree_route vs ppr_graph.")
    parser.add_argument("--top_k", type=int, default=5)
    parser.add_argument(
        "--output",
        default=str(ROOT / "examples" / "retrieval_experiment_comparison.svg"),
        help="Output SVG path.",
    )
    args = parser.parse_args()

    rows = collect_rows(args.top_k)
    svg = render_svg(rows, top_k=args.top_k)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(svg, encoding="utf-8")
    print(f"Wrote {output}")


def collect_rows(top_k: int) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for case in CASES:
        tree = load_tree(RESULTS_DIR / case.tree_file)
        nodes_by_id = flatten_nodes(tree)
        tree_ids = pageindex_style_tree_route(tree, case.query, top_k=top_k)
        ppr_bundle = GraphRetriever(tree, retrieve_top_k=top_k, seed_top_k=20).retrieve(
            case.query,
            top_k=top_k,
            return_context=False,
        )
        ppr_ids = [result.node_id for result in ppr_bundle.selected_nodes]
        for method, node_ids in (("tree_route", tree_ids), ("ppr_graph", ppr_ids)):
            rows.append(
                {
                    "case": case.case_id,
                    "query": case.query,
                    "method": method,
                    "node_ids": node_ids,
                    "gold_node_ids": case.gold_node_ids,
                    "metrics": metrics_at_k(node_ids, case.gold_node_ids, top_k),
                    "nodes_by_id": nodes_by_id,
                }
            )
    return rows


def render_svg(rows: list[dict[str, Any]], top_k: int) -> str:
    width = 1200
    height = 860
    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        "<style>",
        "text { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif; fill: #24292F; }",
        ".title { font-size: 26px; font-weight: 700; }",
        ".subtitle { font-size: 13px; fill: #57606A; }",
        ".section { font-size: 17px; font-weight: 700; }",
        ".label { font-size: 12px; fill: #57606A; }",
        ".small { font-size: 11px; fill: #57606A; }",
        ".metric { font-size: 12px; font-weight: 600; }",
        "</style>",
        '<rect width="1200" height="860" fill="#FFFFFF"/>',
        text(40, 42, "PageIndex Tree Route vs PageRankRAG PPR Graph Retrieval", "title"),
        text(40, 66, f"Real PageIndex trees, top_k={top_k}. Green cells are gold evidence nodes retrieved by each method.", "subtitle"),
    ]

    parts.extend(draw_aggregate_bars(rows, x=40, y=100, width=520, height=260))
    parts.extend(draw_case_recall(rows, x=620, y=100, width=520, height=260, top_k=top_k))
    parts.extend(draw_hit_grid(rows, x=40, y=410, width=1100, top_k=top_k))
    parts.extend(draw_legend(x=40, y=810))
    parts.append("</svg>")
    return "\n".join(parts)


def draw_aggregate_bars(rows: list[dict[str, Any]], x: int, y: int, width: int, height: int) -> list[str]:
    metrics = ("recall", "precision", "mrr", "ndcg")
    methods = ("tree_route", "ppr_graph")
    averages = {
        method: {
            metric: average(row["metrics"][metric] for row in rows if row["method"] == method)
            for metric in metrics
        }
        for method in methods
    }
    parts = panel(x, y, width, height, "Aggregate Retrieval Metrics")
    chart_x = x + 54
    chart_y = y + 52
    chart_h = 160
    group_w = 100
    bar_w = 28
    parts.extend(axis(chart_x, chart_y, chart_h, len(metrics) * group_w))
    for index, metric in enumerate(metrics):
        gx = chart_x + index * group_w + 16
        parts.append(text(gx, chart_y + chart_h + 28, metric.upper(), "label"))
        for offset, method in enumerate(methods):
            value = averages[method][metric]
            bar_h = value * chart_h
            bx = gx + offset * (bar_w + 8)
            by = chart_y + chart_h - bar_h
            parts.append(rect(bx, by, bar_w, bar_h, COLORS[method], rx=3))
            parts.append(text(bx - 1, by - 6, f"{value:.2f}", "small"))
    return parts


def draw_case_recall(rows: list[dict[str, Any]], x: int, y: int, width: int, height: int, top_k: int) -> list[str]:
    cases = list(dict.fromkeys(str(row["case"]) for row in rows))
    parts = panel(x, y, width, height, f"Recall@{top_k} By Query")
    chart_x = x + 54
    chart_y = y + 52
    chart_h = 160
    group_w = 145
    bar_w = 32
    parts.extend(axis(chart_x, chart_y, chart_h, len(cases) * group_w))
    for index, case in enumerate(cases):
        gx = chart_x + index * group_w + 18
        case_rows = [row for row in rows if row["case"] == case]
        for offset, method in enumerate(("tree_route", "ppr_graph")):
            row = next(item for item in case_rows if item["method"] == method)
            value = row["metrics"]["recall"]
            bar_h = value * chart_h
            bx = gx + offset * (bar_w + 10)
            by = chart_y + chart_h - bar_h
            parts.append(rect(bx, by, bar_w, bar_h, COLORS[method], rx=3))
            parts.append(text(bx - 1, by - 6, f"{value:.2f}", "small"))
        parts.append(text_wrap(case, gx - 4, chart_y + chart_h + 24, 110, "label"))
    return parts


def draw_hit_grid(rows: list[dict[str, Any]], x: int, y: int, width: int, top_k: int) -> list[str]:
    parts = panel(x, y, width, 370, "Gold Evidence Coverage")
    start_y = y + 52
    row_h = 88
    case_names = list(dict.fromkeys(str(row["case"]) for row in rows))
    for case_index, case in enumerate(case_names):
        cy = start_y + case_index * row_h
        case_rows = [row for row in rows if row["case"] == case]
        gold_ids = case_rows[0]["gold_node_ids"]
        nodes_by_id = case_rows[0]["nodes_by_id"]
        parts.append(text(x + 24, cy, case, "metric"))
        parts.append(text_wrap(case_rows[0]["query"], x + 24, cy + 18, 330, "small"))
        for method_index, method in enumerate(("tree_route", "ppr_graph")):
            row = next(item for item in case_rows if item["method"] == method)
            mx = x + 400 + method_index * 330
            parts.append(text(mx, cy, method, "metric"))
            retrieved = set(row["node_ids"][:top_k])
            for gold_index, gold_id in enumerate(gold_ids):
                cell_x = mx + gold_index * 44
                fill = COLORS["hit"] if gold_id in retrieved else COLORS["miss"]
                parts.append(rect(cell_x, cy + 18, 34, 24, fill, rx=4))
                parts.append(text(cell_x + 4, cy + 34, gold_id, "small", fill="#FFFFFF" if gold_id in retrieved else COLORS["muted"]))
            hit_titles = [
                node_title(nodes_by_id.get(gold_id, {}), gold_id)
                for gold_id in gold_ids
                if gold_id in retrieved
            ]
            label = "hits: " + (", ".join(hit_titles) if hit_titles else "none")
            parts.append(text_wrap(label, mx, cy + 56, 300, "small"))
    return parts


def draw_legend(x: int, y: int) -> list[str]:
    return [
        rect(x, y - 12, 16, 16, COLORS["tree_route"], rx=3),
        text(x + 24, y, "PageIndex-style tree_route", "label"),
        rect(x + 210, y - 12, 16, 16, COLORS["ppr_graph"], rx=3),
        text(x + 234, y, "PageRankRAG ppr_graph", "label"),
        rect(x + 420, y - 12, 16, 16, COLORS["hit"], rx=3),
        text(x + 444, y, "gold evidence retrieved", "label"),
        rect(x + 620, y - 12, 16, 16, COLORS["miss"], rx=3),
        text(x + 644, y, "gold evidence missed", "label"),
    ]


def panel(x: int, y: int, width: int, height: int, title: str) -> list[str]:
    return [
        rect(x, y, width, height, COLORS["panel"], rx=8),
        f'<rect x="{x}" y="{y}" width="{width}" height="{height}" fill="none" stroke="#D0D7DE" rx="8"/>',
        text(x + 20, y + 30, title, "section"),
    ]


def axis(x: int, y: int, chart_h: int, chart_w: int) -> list[str]:
    parts = [
        f'<line x1="{x}" y1="{y + chart_h}" x2="{x + chart_w}" y2="{y + chart_h}" stroke="{COLORS["axis"]}"/>',
        f'<line x1="{x}" y1="{y}" x2="{x}" y2="{y + chart_h}" stroke="{COLORS["axis"]}"/>',
    ]
    for value in (0.0, 0.5, 1.0):
        yy = y + chart_h - value * chart_h
        parts.append(f'<line x1="{x - 4}" y1="{yy}" x2="{x + chart_w}" y2="{yy}" stroke="#EAEFF8" stroke-width="1"/>')
        parts.append(text(x - 34, yy + 4, f"{value:.1f}", "small"))
    return parts


def rect(x: float, y: float, width: float, height: float, fill: str, rx: int = 0) -> str:
    return f'<rect x="{x:.2f}" y="{y:.2f}" width="{width:.2f}" height="{height:.2f}" fill="{fill}" rx="{rx}"/>'


def text(x: float, y: float, value: str, class_name: str, fill: str | None = None) -> str:
    fill_attr = f' fill="{fill}"' if fill else ""
    return f'<text x="{x:.2f}" y="{y:.2f}" class="{class_name}"{fill_attr}>{html.escape(value)}</text>'


def text_wrap(value: str, x: float, y: float, max_width: int, class_name: str) -> str:
    words = value.split()
    lines: list[str] = []
    current: list[str] = []
    max_chars = max(14, max_width // 7)
    for word in words:
        candidate = " ".join([*current, word])
        if len(candidate) > max_chars and current:
            lines.append(" ".join(current))
            current = [word]
        else:
            current.append(word)
    if current:
        lines.append(" ".join(current))
    return "\n".join(text(x, y + index * 14, line, class_name) for index, line in enumerate(lines[:3]))


def average(values: Any) -> float:
    values = list(values)
    return sum(values) / len(values) if values else 0.0


def node_title(node: dict[str, Any], node_id: str) -> str:
    title = str(node.get("title") or node_id)
    return title if len(title) <= 32 else title[:29] + "..."


if __name__ == "__main__":
    main()
