"""PageIndex-style chapter-tree baseline for the Hong Lou Meng authorship demo."""

from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import asdict, dataclass, field
from typing import Any

from .schema import Chapter

BASELINE_CLUSTERS = [
    {"cluster_id": "daiyu", "title": "林黛玉人物弧线", "question": "前 80 回和后 40 回中，林黛玉的叙事功能、情感表达和结局处理是否连续？", "seeds": ["林黛玉", "黛玉", "葬花", "泪", "木石前盟", "黛玉之死", "贾宝玉", "宝玉"]},
    {"cluster_id": "relationship", "title": "宝黛钗关系结构", "question": "宝玉、黛玉、宝钗之间的关系是否从前 80 回自然延续到后 40 回？", "seeds": ["贾宝玉", "宝玉", "林黛玉", "黛玉", "薛宝钗", "宝钗", "金玉良缘", "木石前盟", "宝玉成婚"]},
    {"cluster_id": "foreshadowing", "title": "伏笔与判词回收", "question": "前 80 回中的太虚幻境、金陵十二钗、判词、曲文等伏笔，在后 40 回是否得到一致回收？", "seeds": ["太虚幻境", "金陵十二钗", "判词", "曲", "枉凝眉", "终身误", "黛玉之死", "贾府败落"]},
    {"cluster_id": "decline", "title": "家族衰败主题", "question": "贾府由盛转衰的主题是否在前后部分保持一致的推进逻辑？", "seeds": ["贾府败落", "抄检大观园", "盛衰", "家族衰败", "王熙凤", "凤姐", "贾母"]},
    {"cluster_id": "style", "title": "叙事与语言风格信号", "question": "前 80 回和后 40 回在诗词密度、人物共现模式、主题词密度、事件处理方式上是否存在可观察差异？", "seeds": ["诗", "词", "情", "礼", "命", "梦", "病", "死亡", "出家"]},
]


@dataclass
class PageIndexBaselineCluster:
    cluster_id: str
    title: str
    question: str
    seeds: list[str]
    top_chapters: list[dict[str, Any]]
    continuity_signals: list[str]
    discontinuity_signals: list[str]
    score: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class PageIndexBaselineReport:
    title: str
    method: str
    conclusion: str
    clusters: list[PageIndexBaselineCluster]
    stats: dict[str, Any]
    limitations: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["clusters"] = [cluster.to_dict() for cluster in self.clusters]
        return data


def build_pageindex_tree(chapters: list[Chapter], features: dict[int, dict[str, Any]]) -> dict[str, Any]:
    """Build a PageIndex-compatible chapter tree for the novel.

    This is a deterministic offline stand-in for PageIndex tree structure: it
    keeps the same hierarchical retrieval surface without requiring LLM calls.
    """
    first_children = [_chapter_to_tree_node(chapter, features) for chapter in chapters if chapter.part == "first_80"]
    last_children = [_chapter_to_tree_node(chapter, features) for chapter in chapters if chapter.part == "last_40"]
    return {
        "node_id": "hongloumeng_root",
        "title": "红楼梦",
        "summary": "PageIndex-style chapter tree for Dream of the Red Chamber.",
        "nodes": [
            {"node_id": "part_first_80", "title": "前八十回", "summary": "前 80 回章回树。", "nodes": first_children},
            {"node_id": "part_last_40", "title": "后四十回", "summary": "后 40 回章回树。", "nodes": last_children},
        ],
    }


def run_pageindex_authorship_baseline(
    chapters: list[Chapter],
    features: dict[int, dict[str, Any]],
    top_k: int = 12,
) -> PageIndexBaselineReport:
    clusters = []
    for spec in BASELINE_CLUSTERS:
        top = simple_chapter_search_baseline(chapters, features, spec["question"], spec["seeds"], top_k=top_k)
        first = [item for item in top if item["part"] == "first_80"]
        last = [item for item in top if item["part"] == "last_40"]
        continuity = []
        discontinuity = []
        if first and last:
            continuity.append("PageIndex-style 章节检索在前 80 回和后 40 回都找到相关章回。")
        if first:
            continuity.append(f"前 80 回最高相关章回：第 {first[0]['chapter_num']} 回《{first[0]['title']}》。")
        if last:
            continuity.append(f"后 40 回最高相关章回：第 {last[0]['chapter_num']} 回《{last[0]['title']}》。")
        if not first or not last:
            discontinuity.append("章节级检索结果偏向单侧，说明 tree route 对跨部分证据链覆盖有限。")
        discontinuity.append("PageIndex-style baseline 只能返回章回，不能显式返回人物-事件-意象-伏笔的跨节点传播路径。")
        score = _baseline_score(first, last, top)
        clusters.append(
            PageIndexBaselineCluster(
                cluster_id=spec["cluster_id"],
                title=spec["title"],
                question=spec["question"],
                seeds=spec["seeds"],
                top_chapters=top,
                continuity_signals=continuity,
                discontinuity_signals=discontinuity,
                score=score,
            )
        )
    return PageIndexBaselineReport(
        title="PageIndex-style Baseline for 《红楼梦》作者一致性检测",
        method="PageIndex-compatible chapter tree + lexical tree route baseline",
        conclusion="PageIndex-style 检索能定位相关章回，适合按章节导航；但对作者一致性这类跨章节、多实体、多伏笔问题，它返回的是章节列表，而不是可传播的证据子图。",
        clusters=clusters,
        stats=_baseline_stats(clusters),
        limitations=[
            "这是离线 PageIndex-style baseline，不调用 LLM 生成真实 PageIndex 摘要。",
            "检索单位是章回，因此粒度粗于 PageRankRAG evidence graph。",
            "章回 lexical 匹配会偏向高频人物和表层词，无法显式建模伏笔传播。",
        ],
    )


def simple_chapter_search_baseline(
    chapters: list[Chapter],
    features: dict[int, dict[str, Any]],
    query: str,
    seeds: list[str],
    top_k: int = 12,
) -> list[dict[str, Any]]:
    query_terms = _dedupe_terms(seeds + _query_terms(query))
    scored = []
    for chapter in chapters:
        chapter_features = features.get(chapter.chapter_num, {})
        text = f"{chapter.title}\n{chapter.text}"
        score = 0.0
        matched_terms = []
        for term in query_terms:
            count = _feature_count(chapter_features, term) + text.count(term)
            if count <= 0:
                continue
            matched_terms.append(term)
            title_bonus = 3.0 if term in chapter.title else 0.0
            score += title_bonus + min(8.0, 1.0 + count ** 0.5)
        if score <= 0:
            continue
        excerpt = _best_excerpt(text, matched_terms)
        scored.append(
            {
                "chapter_id": chapter.chapter_id,
                "chapter_num": chapter.chapter_num,
                "title": chapter.title,
                "part": chapter.part,
                "score": round(score, 4),
                "matched_terms": matched_terms[:12],
                "excerpt": excerpt,
            }
        )
    scored.sort(key=lambda item: item["score"], reverse=True)
    return scored[:top_k]


def render_pageindex_baseline_markdown(report: PageIndexBaselineReport, ppr_report: dict[str, Any] | None = None) -> str:
    lines = [
        "# PageIndex Baseline: 《红楼梦》作者一致性章节检索",
        "",
        report.conclusion,
        "",
        "## Method",
        "",
        f"- {report.method}",
        "- Tree structure: root -> 前八十回 / 后四十回 -> chapter nodes.",
        "- Retrieval unit: chapter.",
        "- No network, no external API, no LLM.",
        "",
        "## Baseline Stats",
        "",
        f"- clusters: {report.stats.get('cluster_count')}",
        f"- average cluster score: {report.stats.get('avg_score')}",
        f"- clusters covering both parts: {report.stats.get('clusters_with_both_parts')}",
        "",
        "## PageIndex vs PageRankRAG",
        "",
        "PageIndex builds the document tree and retrieves relevant chapters. PageRankRAG turns that tree into an evidence graph and retrieves by relevance propagation.",
        "",
        "For this authorship-consistency task, PageIndex-style retrieval is useful for locating chapters, while PageRankRAG exposes cross-chapter evidence chains such as character -> motif -> event -> later chapter.",
        "",
    ]
    if ppr_report:
        lines.extend([
            f"- PageRankRAG consistency score: {ppr_report.get('consistency_score')}/100",
            f"- PageRankRAG graph nodes: {ppr_report.get('graph_stats', {}).get('node_count')}",
            f"- PageRankRAG graph edges: {ppr_report.get('graph_stats', {}).get('edge_count')}",
            "",
        ])
    lines.append("## Evidence Clusters")
    lines.append("")
    for cluster in report.clusters:
        lines.append(f"### {cluster.title}")
        lines.append("")
        lines.append(f"**Question:** {cluster.question}")
        lines.append("")
        lines.append(f"**Baseline score:** {cluster.score:.1f}/100")
        lines.append("")
        lines.append("**Top retrieved chapters:**")
        for item in cluster.top_chapters[:8]:
            lines.append(
                f"- 第 {item['chapter_num']} 回《{item['title']}》 | part={item['part']} | "
                f"score={item['score']} | terms={', '.join(item['matched_terms'][:6])} | {item['excerpt']}"
            )
        lines.append("")
        lines.append("**Continuity signals:**")
        for signal in cluster.continuity_signals:
            lines.append(f"- {signal}")
        lines.append("")
        lines.append("**Limitations / discontinuity signals:**")
        for signal in cluster.discontinuity_signals:
            lines.append(f"- {signal}")
        lines.append("")
    lines.append("## Limitations")
    lines.append("")
    for limitation in report.limitations:
        lines.append(f"- {limitation}")
    lines.append("")
    return "\n".join(lines)


def _chapter_to_tree_node(chapter: Chapter, features: dict[int, dict[str, Any]]) -> dict[str, Any]:
    chapter_features = features.get(chapter.chapter_num, {})
    summary_terms = []
    for key in ("characters", "events", "themes", "motifs", "poems"):
        summary_terms.extend(list(chapter_features.get(key, {}).keys())[:6])
    return {
        "node_id": chapter.chapter_id,
        "title": f"第{chapter.chapter_num}回 {chapter.title}",
        "summary": "、".join(_dedupe_terms(summary_terms)[:18]),
        "start_index": chapter.chapter_num,
        "end_index": chapter.chapter_num,
        "text": " ".join(chapter.text.split())[:900],
        "metadata": {"part": chapter.part, "chapter_num": chapter.chapter_num},
    }


def _baseline_score(first: list[dict[str, Any]], last: list[dict[str, Any]], top: list[dict[str, Any]]) -> float:
    score = 40.0
    if first:
        score += 18
    if last:
        score += 18
    if first and last:
        score += 14
    if top:
        balance = min(len(first), len(last)) / max(len(first), len(last), 1)
        score += 10 * balance
    return round(max(0.0, min(100.0, score)), 1)


def _baseline_stats(clusters: list[PageIndexBaselineCluster]) -> dict[str, Any]:
    return {
        "cluster_count": len(clusters),
        "avg_score": round(sum(cluster.score for cluster in clusters) / len(clusters), 2) if clusters else 0.0,
        "clusters_with_both_parts": sum(1 for cluster in clusters if {item["part"] for item in cluster.top_chapters} >= {"first_80", "last_40"}),
    }


def _feature_count(features: dict[str, Any], term: str) -> int:
    total = 0
    for key in ("characters", "themes", "motifs", "events", "poems", "locations"):
        total += int(features.get(key, {}).get(term, 0))
    return total


def _query_terms(query: str) -> list[str]:
    return re.findall(r"[\u4e00-\u9fff]{1,8}", query)


def _dedupe_terms(terms: list[str]) -> list[str]:
    seen = set()
    result = []
    for term in terms:
        term = str(term).strip()
        if term and term not in seen:
            seen.add(term)
            result.append(term)
    return result


def _best_excerpt(text: str, terms: list[str], limit: int = 120) -> str:
    positions = [text.find(term) for term in terms if text.find(term) >= 0]
    index = min(positions) if positions else 0
    start = max(0, index - 45)
    excerpt = " ".join(text[start : start + limit].split())
    return excerpt[:limit]
