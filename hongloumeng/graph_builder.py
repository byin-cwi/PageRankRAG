"""Build a PageRankRAG-compatible evidence graph for 红楼梦."""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from typing import Any

from pageindex.graph.schema import DocumentEdge, DocumentGraph, DocumentNode

from .feature_extractor import cooccurring_characters, top_feature_counts
from .schema import Chapter

FEATURE_TYPES = {
    "characters": "character",
    "themes": "theme",
    "motifs": "motif",
    "events": "event",
    "poems": "poem",
    "locations": "location",
}
EDGE_TYPES = {
    "characters": "appears_in",
    "themes": "theme_in_chapter",
    "motifs": "motif_in_chapter",
    "events": "event_in_chapter",
    "poems": "poem_in_chapter",
    "locations": "motif_in_chapter",
}


class HongLouMengGraphBuilder:
    def __init__(self, pagerank_rag: Any | None = None) -> None:
        self.pagerank_rag = pagerank_rag

    def build(self, chapters: list[Chapter], features_by_chapter: dict[int, dict[str, Any]]) -> tuple[DocumentGraph, dict[str, str], dict[str, Any]]:
        graph = DocumentGraph()
        node_texts: dict[str, str] = {}
        feature_occurrences: dict[str, dict[str, Any]] = defaultdict(lambda: {"chapter_counts": Counter(), "parts": Counter(), "excerpts": {}})

        for chapter in chapters:
            text = _chapter_node_text(chapter)
            node = DocumentNode(
                node_id=chapter.chapter_id,
                title=f"第{chapter.chapter_num}回 {chapter.title}",
                summary=f"《红楼梦》第{chapter.chapter_num}回，part={chapter.part}",
                text=text,
                node_type="chapter",
                start_index=chapter.chapter_num,
                end_index=chapter.chapter_num,
                depth=1,
                metadata={"chapter_num": chapter.chapter_num, "part": chapter.part, "title": chapter.title},
            )
            graph.add_node(node)
            node_texts[node.node_id] = text

        for chapter in chapters:
            features = features_by_chapter.get(chapter.chapter_num, {})
            for feature_key, node_type in FEATURE_TYPES.items():
                for label, count in features.get(feature_key, {}).items():
                    node_id = feature_node_id(node_type, label)
                    occurrence = feature_occurrences[node_id]
                    occurrence["label"] = label
                    occurrence["node_type"] = node_type
                    occurrence["chapter_counts"][chapter.chapter_num] += int(count)
                    occurrence["parts"][chapter.part] += int(count)
                    excerpt = features.get("short_excerpts", {}).get(label)
                    if excerpt:
                        occurrence["excerpts"].setdefault(chapter.chapter_num, excerpt)
                    if not graph.get_node(node_id):
                        graph.add_node(
                            DocumentNode(
                                node_id=node_id,
                                title=label,
                                summary=f"{node_type}: {label}",
                                text=label,
                                node_type=node_type,
                                depth=0,
                                metadata={"label": label, "feature_type": feature_key},
                            )
                        )
                        node_texts[node_id] = label
                    weight = _count_weight(count)
                    edge_type = EDGE_TYPES[feature_key]
                    graph.add_edge(DocumentEdge(node_id, chapter.chapter_id, edge_type, weight, {"count": count}))
                    graph.add_edge(DocumentEdge(chapter.chapter_id, node_id, edge_type, weight * 0.85, {"count": count, "reverse": True}))

            for left, right, count in cooccurring_characters(features):
                left_id = feature_node_id("character", left)
                right_id = feature_node_id("character", right)
                weight = min(0.8, 0.12 + math.log1p(count) / 4)
                graph.add_edge(DocumentEdge(left_id, right_id, "co_occurs_with", weight, {"chapter_num": chapter.chapter_num}))
                graph.add_edge(DocumentEdge(right_id, left_id, "co_occurs_with", weight, {"chapter_num": chapter.chapter_num}))

        for previous, current in zip(chapters, chapters[1:]):
            graph.add_edge(DocumentEdge(previous.chapter_id, current.chapter_id, "adjacent_chapter", 0.1))
            graph.add_edge(DocumentEdge(current.chapter_id, previous.chapter_id, "adjacent_chapter", 0.1))

        _add_semantic_edges(graph)
        for node_id, occurrence in feature_occurrences.items():
            node = graph.get_node(node_id)
            if not node:
                continue
            chapter_counts = dict(occurrence["chapter_counts"])
            top_chapters = sorted(chapter_counts.items(), key=lambda item: item[1], reverse=True)[:8]
            node.metadata.update(
                {
                    "label": occurrence.get("label"),
                    "chapter_counts": chapter_counts,
                    "parts": dict(occurrence["parts"]),
                    "top_chapters": top_chapters,
                    "short_excerpts_by_chapter": dict(occurrence["excerpts"]),
                }
            )
            node.text = _feature_node_text(node, top_chapters)
            node_texts[node_id] = node.text or node.title or node_id

        stats = graph_stats(graph, chapters, features_by_chapter)
        return graph, node_texts, stats


def feature_node_id(node_type: str, label: str) -> str:
    return f"{node_type}:{label}"


def graph_stats(graph: DocumentGraph, chapters: list[Chapter], features_by_chapter: dict[int, dict[str, Any]]) -> dict[str, Any]:
    node_type_counts = Counter(node.node_type for node in graph.nodes.values())
    edge_type_counts = Counter(edge.edge_type for edge in graph.edges)
    return {
        "node_count": len(graph.nodes),
        "edge_count": len(graph.edges),
        "node_type_counts": dict(node_type_counts),
        "edge_type_counts": dict(edge_type_counts),
        "first_80_chapter_count": sum(1 for chapter in chapters if chapter.part == "first_80"),
        "last_40_chapter_count": sum(1 for chapter in chapters if chapter.part == "last_40"),
        "top_characters_first_80": top_feature_counts(chapters, features_by_chapter, "characters", "first_80"),
        "top_characters_last_40": top_feature_counts(chapters, features_by_chapter, "characters", "last_40"),
        "top_motifs_first_80": top_feature_counts(chapters, features_by_chapter, "motifs", "first_80"),
        "top_motifs_last_40": top_feature_counts(chapters, features_by_chapter, "motifs", "last_40"),
        "top_themes_first_80": top_feature_counts(chapters, features_by_chapter, "themes", "first_80"),
        "top_themes_last_40": top_feature_counts(chapters, features_by_chapter, "themes", "last_40"),
    }


def _chapter_node_text(chapter: Chapter, max_chars: int = 900) -> str:
    text = " ".join(chapter.text.split())
    return f"第{chapter.chapter_num}回 {chapter.title}\npart: {chapter.part}\n{text[:max_chars]}"


def _feature_node_text(node: DocumentNode, top_chapters: list[tuple[int, int]]) -> str:
    chapter_text = "、".join(f"第{num}回({count})" for num, count in top_chapters[:6])
    return f"{node.node_type} {node.title}；高相关回目：{chapter_text}"


def _count_weight(count: int) -> float:
    return min(1.0, 0.1 + math.log1p(max(1, int(count))) / 3)


def _add_semantic_edges(graph: DocumentGraph) -> None:
    def connect(left_type: str, left: str, right_type: str, right: str, edge_type: str, weight: float = 0.85) -> None:
        left_id = feature_node_id(left_type, left)
        right_id = feature_node_id(right_type, right)
        if graph.get_node(left_id) and graph.get_node(right_id):
            graph.add_edge(DocumentEdge(left_id, right_id, edge_type, weight))
            graph.add_edge(DocumentEdge(right_id, left_id, edge_type, weight))

    connect("theme", "木石前盟", "theme", "金玉良缘", "contrast")
    connect("motif", "葬花", "event", "黛玉之死", "continuation")
    connect("event", "金陵十二钗", "event", "黛玉之死", "prophecy_link")
    connect("event", "太虚幻境", "event", "金陵十二钗", "prophecy_link")
    connect("event", "宝玉成婚", "event", "黛玉之死", "contrast")
    connect("event", "抄检大观园", "event", "贾府败落", "continuation")
    connect("event", "晴雯之死", "event", "贾府败落", "continuation")
    connect("character", "林黛玉", "motif", "泪", "continuation", 0.75)
    connect("character", "林黛玉", "motif", "葬花", "continuation", 0.75)
    connect("character", "贾宝玉", "motif", "玉", "continuation", 0.75)
    connect("character", "薛宝钗", "motif", "金锁", "continuation", 0.75)
    connect("character", "贾宝玉", "theme", "木石前盟", "continuation", 0.7)
    connect("character", "林黛玉", "theme", "木石前盟", "continuation", 0.7)
    connect("character", "贾宝玉", "theme", "金玉良缘", "contrast", 0.7)
    connect("character", "薛宝钗", "theme", "金玉良缘", "continuation", 0.7)
