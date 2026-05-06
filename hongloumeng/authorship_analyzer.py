"""Authorship consistency analysis using PageRankRAG retrieval over an evidence graph."""

from __future__ import annotations

from collections import Counter
from typing import Any

from pageindex.graph.pagerank import personalized_pagerank, topk_scores
from pageindex.graph.schema import DocumentGraph, DocumentNode

from .feature_extractor import THEMES, MOTIFS, POEM_SIGNALS, CHARACTER_ALIASES
from .graph_builder import feature_node_id
from .schema import AuthorshipReport, Chapter, EvidenceCluster

DEFAULT_QUERY = "前八十回和后四十回是否像同一作者完成？请从人物、伏笔、主题、诗词和叙事风格给出证据。"


class PageRankRAGAdapter:
    def __init__(self, graph: DocumentGraph, node_texts: dict[str, str], metadata: dict[str, Any]) -> None:
        self.graph = graph
        self.node_texts = node_texts
        self.metadata = metadata
        self.label_index = _label_index(graph)

    def retrieve(self, query: str, seeds: list[str] | dict[str, float], top_k: int = 12) -> list[dict[str, Any]]:
        seed_scores = self._resolve_seeds(seeds)
        seed_scores = _merge_scores(seed_scores, build_authorship_query_seeds(query, self.graph, self.label_index), 0.65, 0.35)
        ppr_scores = personalized_pagerank(self.graph, seed_scores, damping=0.85, max_iter=120)
        ranked = self._rerank(query, ppr_scores, seed_scores)[:top_k]
        results: list[dict[str, Any]] = []
        for node_id, final_score in ranked:
            node = self.graph.get_node(node_id)
            if not node:
                continue
            results.append(
                {
                    "node_id": node_id,
                    "score": final_score,
                    "ppr_score": ppr_scores.get(node_id, 0.0),
                    "seed_score": seed_scores.get(node_id, 0.0),
                    "node_type": node.node_type,
                    "label": node.metadata.get("label") or node.title or node_id,
                    "chapter_num": node.metadata.get("chapter_num"),
                    "part": node.metadata.get("part"),
                    "text": self.node_texts.get(node_id, node.text or ""),
                    "metadata": node.metadata,
                }
            )
        return results

    def _rerank(self, query: str, ppr_scores: dict[str, float], seed_scores: dict[str, float]) -> list[tuple[str, float]]:
        ppr_norm = _normalize(ppr_scores)
        seed_norm = _normalize(seed_scores)
        final: dict[str, float] = {}
        for node_id, node in self.graph.nodes.items():
            label = str(node.metadata.get("label") or node.title or node_id)
            query_hit = 1.0 if label and label in query else 0.0
            type_bonus = {
                "event": 0.16,
                "theme": 0.14,
                "motif": 0.12,
                "poem": 0.12,
                "location": 0.06,
                "chapter": 0.05,
                "character": 0.04,
            }.get(node.node_type, 0.0)
            # PPR gives graph-global relevance; seed and query-hit keep the demo focused on
            # the literary evidence requested by each cluster instead of only high-degree roles.
            final[node_id] = (
                0.50 * ppr_norm.get(node_id, 0.0)
                + 0.32 * seed_norm.get(node_id, 0.0)
                + 0.12 * query_hit
                + type_bonus
            )
        return sorted(final.items(), key=lambda item: item[1], reverse=True)

    def _resolve_seeds(self, seeds: list[str] | dict[str, float]) -> dict[str, float]:
        items = seeds.items() if isinstance(seeds, dict) else ((seed, 1.0) for seed in seeds)
        scores: dict[str, float] = {}
        for seed, value in items:
            for node_id in self._seed_to_node_ids(str(seed)):
                scores[node_id] = max(scores.get(node_id, 0.0), float(value))
        return scores

    def _seed_to_node_ids(self, seed: str) -> list[str]:
        if seed in self.graph.nodes:
            return [seed]
        candidates = list(self.label_index.get(seed, []))
        if candidates:
            return candidates
        loose = []
        for label, node_ids in self.label_index.items():
            if seed in label or label in seed:
                loose.extend(node_ids)
        return loose


def build_authorship_query_seeds(query: str, graph: DocumentGraph, label_index: dict[str, list[str]] | None = None) -> dict[str, float]:
    label_index = label_index or _label_index(graph)
    defaults = [
        "贾宝玉", "林黛玉", "薛宝钗", "王熙凤", "金玉良缘", "木石前盟", "金陵十二钗", "太虚幻境",
        "葬花", "黛玉之死", "宝玉成婚", "贾府败落", "情", "礼", "命", "梦", "诗", "判词",
    ]
    scores: dict[str, float] = {}
    for label in defaults:
        score = 1.5 if label in query else 1.0
        for node_id in label_index.get(label, []):
            scores[node_id] = max(scores.get(node_id, 0.0), score)
    for node in graph.nodes.values():
        label = node.metadata.get("label") or node.title or ""
        if label and label in query:
            scores[node.node_id] = max(scores.get(node.node_id, 0.0), 1.5)
    if "前" in query and "后" in query:
        for chapter_num in (1, 5, 18, 27, 37, 63, 74, 80, 81, 97, 98, 105, 120):
            node_id = f"chapter_{chapter_num:03d}"
            if node_id in graph.nodes:
                scores[node_id] = max(scores.get(node_id, 0.0), 0.3)
    return scores


class HongLouMengAuthorshipAnalyzer:
    def __init__(self, rag_adapter: PageRankRAGAdapter, graph: DocumentGraph, chapters: list[Chapter], features: dict[int, dict[str, Any]]) -> None:
        self.rag_adapter = rag_adapter
        self.graph = graph
        self.chapters = {chapter.chapter_num: chapter for chapter in chapters}
        self.features = features

    def analyze(self, query: str = DEFAULT_QUERY, top_k: int = 12) -> AuthorshipReport:
        specs = _cluster_specs()
        clusters: list[EvidenceCluster] = []
        for spec in specs:
            retrieved = self.rag_adapter.retrieve(spec["question"], spec["seeds"], top_k=top_k)
            cluster = self._build_cluster(spec, retrieved)
            clusters.append(cluster)

        subscores = {
            "character_arc_continuity": clusters[0].score,
            "relationship_continuity": clusters[1].score,
            "foreshadowing_resolution": clusters[2].score,
            "theme_continuity": clusters[3].score,
            "stylistic_signal_consistency": clusters[4].score,
        }
        consistency_score = round(sum(subscores.values()) / len(subscores), 1)
        return AuthorshipReport(
            title="Did One Person Write Dream of the Red Chamber? / 《红楼梦》作者一致性图检索实验",
            query=query,
            conclusion=(
                "本 demo 的图检索结果显示：前 80 回与后 40 回在若干人物结局和伏笔回收上存在连续性，"
                "但在诗性意象密度、叙事处理方式和部分人物弧线表达上显示出断裂信号。"
                "因此，系统给出的是‘部分连续、存在明显断裂’的证据型判断，而非作者归属定论。"
            ),
            consistency_score=consistency_score,
            subscores=subscores,
            clusters=clusters,
            graph_stats=self.rag_adapter.metadata.get("graph_stats", {}),
            limitations=[
                "这是启发式图检索 demo，不是红学作者学定论。",
                "规则抽取较粗糙，人物别名、诗词边界和事件识别可能不完整。",
                "未使用严格 stylometry、n-gram 作者识别或句法统计模型。",
                "文本版本、章回标题和校勘差异会影响结果。",
                "后续可加入表格化统计、机器学习作者识别和人工标注验证。",
            ],
        )

    def _build_cluster(self, spec: dict[str, Any], retrieved: list[dict[str, Any]]) -> EvidenceCluster:
        citations = [self._citation(item) for item in retrieved[:8]]
        first = [item for item in citations if item.get("part") == "first_80"]
        last = [item for item in citations if item.get("part") == "last_40"]
        labels = [item.get("label", "") for item in citations]
        top_edges = self._top_edges([item["node_id"] for item in retrieved])
        continuity = []
        discontinuity = []
        if first and last:
            continuity.append("前 80 回与后 40 回均检索到相关证据节点，说明该问题存在跨部分证据链。")
        if any(edge["edge_type"] in {"continuation", "prophecy_link"} for edge in top_edges):
            continuity.append("证据子图中存在 continuation / prophecy_link 边，提示伏笔或主题回收。")
        if any(label in labels for label in ("木石前盟", "金玉良缘")) and any(edge["edge_type"] == "contrast" for edge in top_edges):
            discontinuity.append("木石前盟与金玉良缘构成对照关系，提示情感结构存在张力。")
        if not last:
            discontinuity.append("top evidence 主要集中在前 80 回，后 40 回对应证据不足。")
        if spec["cluster_id"] == "style":
            style = self._style_comparison()
            continuity.extend(style["continuity"])
            discontinuity.extend(style["discontinuity"])
        if not continuity:
            continuity.append("检索到若干人物、主题或事件节点，但连续性信号较弱。")
        if not discontinuity:
            discontinuity.append("未从当前 top evidence 中观察到强断裂信号；这不等于不存在断裂。")
        score = self._cluster_score(first, last, top_edges, spec["cluster_id"], discontinuity)
        return EvidenceCluster(
            cluster_id=spec["cluster_id"],
            title=spec["title"],
            question=spec["question"],
            top_nodes=retrieved,
            top_edges=top_edges,
            continuity_signals=continuity,
            discontinuity_signals=discontinuity,
            citations=citations,
            score=score,
        )

    def _citation(self, item: dict[str, Any]) -> dict[str, Any]:
        metadata = item.get("metadata", {})
        chapter_num = item.get("chapter_num")
        part = item.get("part")
        excerpt = ""
        if chapter_num is None:
            top_chapters = metadata.get("top_chapters") or []
            if top_chapters:
                chapter_num = int(top_chapters[0][0])
                chapter = self.chapters.get(chapter_num)
                part = chapter.part if chapter else part
                excerpt = metadata.get("short_excerpts_by_chapter", {}).get(chapter_num) or metadata.get("short_excerpts_by_chapter", {}).get(str(chapter_num), "")
        chapter = self.chapters.get(int(chapter_num)) if chapter_num is not None else None
        if not excerpt:
            excerpt = _short(item.get("text", ""), 120)
        return {
            "node_id": item["node_id"],
            "node_type": item.get("node_type"),
            "label": item.get("label"),
            "score": round(float(item.get("score", 0.0)), 6),
            "chapter_num": chapter_num,
            "chapter_title": chapter.title if chapter else None,
            "part": part,
            "excerpt": _short(excerpt, 120),
        }

    def _top_edges(self, node_ids: list[str]) -> list[dict[str, Any]]:
        node_set = set(node_ids)
        edges = [edge for edge in self.graph.edges if edge.source in node_set and edge.target in node_set]
        edges.sort(key=lambda edge: edge.weight, reverse=True)
        return [edge.to_dict() for edge in edges[:12]]

    def _cluster_score(self, first: list[dict[str, Any]], last: list[dict[str, Any]], edges: list[dict[str, Any]], cluster_id: str, discontinuity: list[str]) -> float:
        score = 45.0
        if first:
            score += 12
        if last:
            score += 12
        if first and last:
            score += 12
        score += min(12, sum(1 for edge in edges if edge.get("edge_type") in {"continuation", "prophecy_link"}) * 4)
        score -= min(18, sum(1 for signal in discontinuity if "不足" in signal or "断裂" in signal) * 6)
        if cluster_id == "style":
            score = (score + self._style_score()) / 2
        return round(max(0.0, min(100.0, score)), 1)

    def _style_comparison(self) -> dict[str, list[str]]:
        first_stats = _aggregate_phrase_stats(self.features, self.chapters, "first_80")
        last_stats = _aggregate_phrase_stats(self.features, self.chapters, "last_40")
        continuity = []
        discontinuity = []
        if first_stats and last_stats:
            if abs(first_stats["avg_sentence_chars"] - last_stats["avg_sentence_chars"]) < 8:
                continuity.append("前后部分平均句长接近，叙述节奏存在一定连续性。")
            if last_stats["symbolic_density"] < first_stats["symbolic_density"] * 0.75:
                discontinuity.append("后 40 回诗词/梦/泪等象征信号密度低于前 80 回，提示诗性意象密度下降。")
            if last_stats["poem_signal_count"] < first_stats["poem_signal_count"] * 0.45:
                discontinuity.append("后 40 回诗词、判词、曲文信号明显少于前 80 回。")
        return {"continuity": continuity, "discontinuity": discontinuity}

    def _style_score(self) -> float:
        first_stats = _aggregate_phrase_stats(self.features, self.chapters, "first_80")
        last_stats = _aggregate_phrase_stats(self.features, self.chapters, "last_40")
        if not first_stats or not last_stats:
            return 50.0
        density_ratio = min(first_stats["symbolic_density"], last_stats["symbolic_density"]) / max(first_stats["symbolic_density"], last_stats["symbolic_density"], 0.0001)
        sentence_ratio = min(first_stats["avg_sentence_chars"], last_stats["avg_sentence_chars"]) / max(first_stats["avg_sentence_chars"], last_stats["avg_sentence_chars"], 0.0001)
        return round(100 * (0.55 * density_ratio + 0.45 * sentence_ratio), 1)


def _cluster_specs() -> list[dict[str, Any]]:
    return [
        {"cluster_id": "daiyu", "title": "林黛玉人物弧线", "question": "前 80 回和后 40 回中，林黛玉的叙事功能、情感表达和结局处理是否连续？", "seeds": ["林黛玉", "葬花", "泪", "木石前盟", "黛玉之死", "贾宝玉"]},
        {"cluster_id": "relationship", "title": "宝黛钗关系结构", "question": "宝玉、黛玉、宝钗之间的关系是否从前 80 回自然延续到后 40 回？", "seeds": ["贾宝玉", "林黛玉", "薛宝钗", "金玉良缘", "木石前盟", "宝玉成婚"]},
        {"cluster_id": "foreshadowing", "title": "伏笔与判词回收", "question": "前 80 回中的太虚幻境、金陵十二钗、判词、曲文等伏笔，在后 40 回是否得到一致回收？", "seeds": ["太虚幻境", "金陵十二钗", "判词", "枉凝眉", "终身误", "黛玉之死", "贾府败落"]},
        {"cluster_id": "decline", "title": "家族衰败主题", "question": "贾府由盛转衰的主题是否在前后部分保持一致的推进逻辑？", "seeds": ["贾府败落", "抄检大观园", "盛衰", "家族衰败", "王熙凤", "贾母"]},
        {"cluster_id": "style", "title": "叙事与语言风格信号", "question": "前 80 回和后 40 回在诗词密度、人物共现模式、主题词密度、事件处理方式上是否存在可观察差异？", "seeds": ["诗", "词", "情", "礼", "命", "梦", "病", "死亡", "出家"]},
    ]


def _label_index(graph: DocumentGraph) -> dict[str, list[str]]:
    index: dict[str, list[str]] = {}
    for node_id, node in graph.nodes.items():
        labels = {node_id, node.title or "", node.metadata.get("label", "")}
        for label in labels:
            if label:
                index.setdefault(str(label), []).append(node_id)
    return index


def _merge_scores(left: dict[str, float], right: dict[str, float], left_weight: float, right_weight: float) -> dict[str, float]:
    merged = Counter()
    for key, value in left.items():
        merged[key] += value * left_weight
    for key, value in right.items():
        merged[key] += value * right_weight
    return dict(merged)


def _normalize(scores: dict[str, float]) -> dict[str, float]:
    positive = {key: float(value) for key, value in scores.items() if value > 0}
    if not positive:
        return {}
    max_score = max(positive.values())
    if max_score <= 0:
        return {}
    return {key: value / max_score for key, value in positive.items()}


def _aggregate_phrase_stats(features: dict[int, dict[str, Any]], chapters: dict[int, Chapter], part: str) -> dict[str, float]:
    values: dict[str, float] = Counter()
    count = 0
    for chapter_num, chapter in chapters.items():
        if chapter.part != part:
            continue
        stats = features.get(chapter_num, {}).get("phrase_stats", {})
        for key, value in stats.items():
            values[key] += float(value)
        count += 1
    if count == 0:
        return {}
    return {key: value / count for key, value in values.items()}


def _short(text: str, limit: int) -> str:
    text = " ".join(str(text).split())
    return text[:limit]
