"""Generate an SVG comparing PageIndex-style tree routing vs PPR graph retrieval.

The visualization uses the real Disney Q1 FY25 PageIndex tree already included
in examples/documents/results. It has no external plotting dependencies.
"""

from __future__ import annotations

import argparse
import html
import json
import re
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pageindex.graph import DocumentGraphBuilder, GraphRetriever


QUERY = "How did cash from operations and capital expenditures affect free cash flow?"
TREE_PATH = ROOT / "examples" / "documents" / "results" / "q1-fy25-earnings_structure.json"
GOLD_NODE_IDS = {"0028", "0029", "0033", "0038"}
FOCUS_NODE_IDS = [
    "0021",
    "0028",
    "0029",
    "0030",
    "0033",
    "0035",
    "0037",
    "0038",
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate an SVG graph comparison.")
    parser.add_argument("--output", default="examples/outputs/ppr_vs_tree_route.svg")
    parser.add_argument("--top_k", type=int, default=5)
    args = parser.parse_args()

    tree = load_tree(TREE_PATH)
    graph = DocumentGraphBuilder().build(tree)
    nodes_by_id = graph.nodes

    tree_route = pageindex_style_tree_route(tree, QUERY, top_k=args.top_k)
    ppr_bundle = GraphRetriever(tree, retrieve_top_k=args.top_k, seed_top_k=20).retrieve(
        QUERY,
        top_k=args.top_k,
        return_context=False,
    )
    ppr_node_ids = [result.node_id for result in ppr_bundle.selected_nodes]
    scores = {result.node_id: result.score for result in ppr_bundle.selected_nodes}

    svg = render_svg(
        graph=graph,
        focus_node_ids=FOCUS_NODE_IDS,
        tree_route=set(tree_route),
        ppr_node_ids=set(ppr_node_ids),
        gold_node_ids=GOLD_NODE_IDS,
        scores=scores,
    )

    output_path = ROOT / args.output
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(svg, encoding="utf-8")
    print(f"Wrote {output_path}")
    print(f"Tree route nodes: {', '.join(tree_route)}")
    print(f"PPR top-{args.top_k}: {', '.join(ppr_node_ids)}")


def load_tree(path: Path) -> dict[str, Any] | list[dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as file:
        data = json.load(file)
    return data.get("structure", data) if isinstance(data, dict) else data


def pageindex_style_tree_route(
    tree: dict[str, Any] | list[dict[str, Any]],
    query: str,
    top_k: int,
) -> list[str]:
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
    title_terms = set(tokens(str(node.get("title") or "")))
    summary_terms = set(tokens(str(node.get("summary") or "")))
    text_terms = set(tokens(str(node.get("text") or node.get("content") or "")))
    return (
        3.0 * len(query_terms & title_terms)
        + 2.0 * len(query_terms & summary_terms)
        + 1.0 * len(query_terms & text_terms)
    )


def tokens(text: str) -> list[str]:
    stopwords = {"a", "an", "and", "are", "by", "for", "from", "how", "in", "of", "the", "to"}
    return [token for token in re.findall(r"[A-Za-z0-9]+", text.lower()) if token not in stopwords]


def render_svg(
    graph: Any,
    focus_node_ids: list[str],
    tree_route: set[str],
    ppr_node_ids: set[str],
    gold_node_ids: set[str],
    scores: dict[str, float],
) -> str:
    positions = {
        "0021": (80, 170),
        "0028": (320, 95),
        "0029": (320, 245),
        "0030": (560, 245),
        "0033": (560, 95),
        "0035": (800, 170),
        "0037": (1040, 95),
        "0038": (1040, 245),
    }
    width = 1220
    height = 520
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        "<style>",
        ".title{font:700 22px Arial,sans-serif;fill:#18202a}",
        ".subtitle{font:14px Arial,sans-serif;fill:#4b5563}",
        ".node-title{font:700 13px Arial,sans-serif;fill:#111827}",
        ".node-meta{font:12px Arial,sans-serif;fill:#374151}",
        ".legend{font:13px Arial,sans-serif;fill:#111827}",
        ".edge{stroke:#9ca3af;stroke-width:2;fill:none;marker-end:url(#arrow)}",
        ".tree-edge{stroke:#2563eb;stroke-width:4;fill:none;marker-end:url(#arrow-blue)}",
        "</style>",
        "<defs>",
        '<marker id="arrow" markerWidth="8" markerHeight="8" refX="7" refY="3" orient="auto"><path d="M0,0 L0,6 L8,3 z" fill="#9ca3af"/></marker>',
        '<marker id="arrow-blue" markerWidth="8" markerHeight="8" refX="7" refY="3" orient="auto"><path d="M0,0 L0,6 L8,3 z" fill="#2563eb"/></marker>',
        "</defs>",
        '<rect x="0" y="0" width="1220" height="520" fill="#f8fafc"/>',
        '<text x="40" y="42" class="title">PageIndex Tree Route vs PageRankRAG PPR Graph Retrieval</text>',
        f'<text x="40" y="68" class="subtitle">Query: {escape(QUERY)}</text>',
    ]

    parts.extend(render_legend())
    parts.extend(render_edges(graph, focus_node_ids, positions, tree_route))

    for node_id in focus_node_ids:
        node = graph.get_node(node_id)
        if not node:
            continue
        x, y = positions[node_id]
        parts.extend(
            render_node(
                node_id=node_id,
                title=node.title or "",
                page=page_range(node.start_index, node.end_index),
                score=scores.get(node_id),
                x=x,
                y=y,
                is_tree=node_id in tree_route,
                is_ppr=node_id in ppr_node_ids,
                is_gold=node_id in gold_node_ids,
            )
        )

    parts.append("</svg>")
    return "\n".join(parts)


def render_legend() -> list[str]:
    return [
        '<rect x="40" y="88" width="18" height="18" rx="3" fill="#dbeafe" stroke="#2563eb" stroke-width="3"/>',
        '<text x="66" y="102" class="legend">PageIndex-style tree route</text>',
        '<rect x="280" y="88" width="18" height="18" rx="3" fill="#dcfce7" stroke="#16a34a" stroke-width="3"/>',
        '<text x="306" y="102" class="legend">PPR top-k retrieval</text>',
        '<rect x="500" y="88" width="18" height="18" rx="3" fill="#fef3c7" stroke="#d97706" stroke-width="3"/>',
        '<text x="526" y="102" class="legend">Gold evidence node</text>',
        '<text x="740" y="102" class="legend">Blue arrows show the single tree route; gray arrows show graph relations used by PPR.</text>',
    ]


def render_edges(
    graph: Any,
    focus_node_ids: list[str],
    positions: dict[str, tuple[int, int]],
    tree_route: set[str],
) -> list[str]:
    focus = set(focus_node_ids)
    parts: list[str] = []
    seen: set[tuple[str, str, str]] = set()
    for edge in graph.edges:
        if edge.source not in focus or edge.target not in focus or edge.source == edge.target:
            continue
        key = (edge.source, edge.target, edge.edge_type)
        reverse_key = (edge.target, edge.source, edge.edge_type)
        if key in seen or reverse_key in seen:
            continue
        seen.add(key)
        x1, y1 = positions[edge.source]
        x2, y2 = positions[edge.target]
        cls = "tree-edge" if edge.source in tree_route and edge.target in tree_route else "edge"
        parts.append(
            f'<path class="{cls}" d="M{x1 + 86},{y1} C{(x1 + x2) / 2},{y1} {(x1 + x2) / 2},{y2} {x2 - 86},{y2}"/>'
        )
    return parts


def render_node(
    node_id: str,
    title: str,
    page: str,
    score: float | None,
    x: int,
    y: int,
    is_tree: bool,
    is_ppr: bool,
    is_gold: bool,
) -> list[str]:
    fill = "#ffffff"
    stroke = "#64748b"
    stroke_width = 2
    if is_gold:
        fill = "#fef3c7"
        stroke = "#d97706"
        stroke_width = 3
    if is_ppr:
        fill = "#dcfce7" if not is_gold else "#fde68a"
        stroke = "#16a34a"
        stroke_width = 4
    if is_tree:
        fill = "#dbeafe" if not is_ppr and not is_gold else fill
        stroke = "#2563eb" if not is_ppr else stroke
        stroke_width = 4
    badges = []
    if is_tree:
        badges.append("TREE")
    if is_ppr:
        badges.append("PPR")
    if is_gold:
        badges.append("GOLD")
    score_text = "" if score is None else f"final={score:.3f}"
    wrapped = wrap_title(title, max_chars=31)
    parts = [
        f'<rect x="{x - 92}" y="{y - 46}" width="184" height="92" rx="8" fill="{fill}" stroke="{stroke}" stroke-width="{stroke_width}"/>',
        f'<text x="{x - 80}" y="{y - 22}" class="node-title">{escape(node_id)} {escape(" ".join(badges))}</text>',
    ]
    for index, line in enumerate(wrapped[:2]):
        parts.append(f'<text x="{x - 80}" y="{y + index * 15 - 4}" class="node-meta">{escape(line)}</text>')
    parts.append(f'<text x="{x - 80}" y="{y + 31}" class="node-meta">pages={escape(page)} {escape(score_text)}</text>')
    return parts


def wrap_title(title: str, max_chars: int) -> list[str]:
    words = title.split()
    lines: list[str] = []
    current = ""
    for word in words:
        next_line = f"{current} {word}".strip()
        if len(next_line) > max_chars and current:
            lines.append(current)
            current = word
        else:
            current = next_line
    if current:
        lines.append(current)
    return lines or [""]


def page_range(start_index: int | None, end_index: int | None) -> str:
    if start_index is None and end_index is None:
        return "n/a"
    if start_index == end_index or end_index is None:
        return str(start_index)
    return f"{start_index}-{end_index}"


def escape(value: object) -> str:
    return html.escape(str(value), quote=True)


if __name__ == "__main__":
    main()
