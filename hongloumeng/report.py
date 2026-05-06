"""Report rendering for the Hong Lou Meng authorship demo."""

from __future__ import annotations

import json
from typing import Any

from .schema import AuthorshipReport


def render_markdown_report(report: AuthorshipReport) -> str:
    lines: list[str] = []
    lines.append("# Did One Person Write Dream of the Red Chamber?")
    lines.append("# 《红楼梦》作者一致性图检索实验")
    lines.append("")
    lines.append("## 1. Demo 结论")
    lines.append("")
    lines.append(report.conclusion)
    lines.append("")
    lines.append(f"**Authorship Consistency Score: {report.consistency_score:.1f}/100**")
    lines.append("")
    lines.append("> 这是图检索 demo，不是红学定论。分数是 heuristic demo score，用于展示证据组织能力。")
    lines.append("")
    lines.append("## 2. 方法简介")
    lines.append("")
    lines.append("- 将《红楼梦》按回目切分，并标记前 80 回与后 40 回。")
    lines.append("- 抽取人物、事件、主题、意象、诗词和伏笔信号，构建异构证据图。")
    lines.append("- 使用 PageRankRAG / Personalized PageRank 从 query seeds 扩散到相关章节和证据节点。")
    lines.append("- 对前 80 回和后 40 回证据进行对比，输出连续性与断裂性信号。")
    lines.append("")
    lines.append("## 3. Graph Stats")
    lines.append("")
    stats = report.graph_stats
    lines.append(f"- chapters: first_80={stats.get('first_80_chapter_count')}, last_40={stats.get('last_40_chapter_count')}")
    lines.append(f"- nodes: {stats.get('node_count')}")
    lines.append(f"- edges: {stats.get('edge_count')}")
    lines.append(f"- node_type_counts: `{json.dumps(stats.get('node_type_counts', {}), ensure_ascii=False)}`")
    lines.append(f"- edge_type_counts: `{json.dumps(stats.get('edge_type_counts', {}), ensure_ascii=False)}`")
    lines.append(f"- top characters first_80: {_format_pairs(stats.get('top_characters_first_80', []))}")
    lines.append(f"- top characters last_40: {_format_pairs(stats.get('top_characters_last_40', []))}")
    lines.append(f"- top motifs first_80: {_format_pairs(stats.get('top_motifs_first_80', []))}")
    lines.append(f"- top motifs last_40: {_format_pairs(stats.get('top_motifs_last_40', []))}")
    lines.append(f"- top themes first_80: {_format_pairs(stats.get('top_themes_first_80', []))}")
    lines.append(f"- top themes last_40: {_format_pairs(stats.get('top_themes_last_40', []))}")
    lines.append("")
    lines.append("## 4. Subscores")
    lines.append("")
    lines.append("| Dimension | Score | Interpretation |")
    lines.append("|---|---:|---|")
    for key, score in report.subscores.items():
        lines.append(f"| {key} | {score:.1f} | {_interpret(score)} |")
    lines.append("")
    lines.append("## 5. Evidence Clusters")
    lines.append("")
    for cluster in report.clusters:
        lines.append(f"### {cluster.title}")
        lines.append("")
        lines.append(f"**Question:** {cluster.question}")
        lines.append("")
        lines.append(f"**Cluster score:** {cluster.score:.1f}/100")
        lines.append("")
        lines.append("**Top retrieved evidence:**")
        for citation in cluster.citations[:8]:
            chapter = citation.get("chapter_num")
            title = citation.get("chapter_title") or "未知回目"
            lines.append(
                f"- 第 {chapter} 回《{title}》 | part: {citation.get('part')} | "
                f"{citation.get('node_type')} `{citation.get('label')}` | score={citation.get('score')} | "
                f"{citation.get('excerpt')}"
            )
        lines.append("")
        lines.append("**Continuity signals:**")
        for signal in cluster.continuity_signals:
            lines.append(f"- {signal}")
        lines.append("")
        lines.append("**Discontinuity signals:**")
        for signal in cluster.discontinuity_signals:
            lines.append(f"- {signal}")
        lines.append("")
    lines.append("## 6. PageRankRAG 相比普通章节检索的价值")
    lines.append("")
    lines.append("普通章节检索通常返回若干相关回目；PageRankRAG 返回的是人物、事件、主题、伏笔和章节组成的证据子图。对于作者一致性问题，孤立章节不足以说明问题，跨章节证据链更关键。")
    lines.append("")
    lines.append("在本 demo 中，PPR 可以从‘林黛玉 / 葬花 / 黛玉之死’扩散到人物节点、motif 节点、事件节点和相关章回，从而组织连续性与断裂性证据。")
    lines.append("")
    lines.append("## 7. Limitations")
    lines.append("")
    for limitation in report.limitations:
        lines.append(f"- {limitation}")
    lines.append("")
    return "\n".join(lines)


def _format_pairs(values: Any) -> str:
    return "、".join(f"{item[0]}({item[1]})" for item in values[:8]) if values else "N/A"


def _interpret(score: float) -> str:
    if score >= 75:
        return "strong continuity signal"
    if score >= 55:
        return "mixed but meaningful continuity"
    if score >= 35:
        return "weak or contested continuity"
    return "strong discontinuity or insufficient evidence"
