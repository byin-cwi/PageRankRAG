"""Graph retrieval extension for PageIndex."""

from __future__ import annotations

from .schema import ContextBundle, DocumentGraph, DocumentNode, RetrievalResult


class EvidenceAwareContextBuilder:
    def __init__(
        self,
        include_parent_summary: bool = True,
        include_sibling_context: bool = False,
        max_chars_per_node: int = 4000,
    ) -> None:
        self.include_parent_summary = include_parent_summary
        self.include_sibling_context = include_sibling_context
        self.max_chars_per_node = max_chars_per_node

    def build(
        self,
        query: str,
        graph: DocumentGraph,
        ranked_results: list[RetrievalResult],
        token_budget: int = 6000,
    ) -> ContextBundle:
        """Build a bounded, citation-aware context bundle from ranked nodes."""
        char_budget = max(0, int(token_budget * 4))
        ordered_results = sorted(
            ranked_results,
            key=lambda result: (
                result.score,
                result.evidence_score,
                result.ppr_score,
                result.seed_score,
            ),
            reverse=True,
        )
        selected: list[RetrievalResult] = []
        citations: list[dict[str, object]] = []
        sections: list[str] = []
        seen_texts: set[str] = set()
        used_chars = 0

        for result in ordered_results:
            if used_chars >= char_budget:
                break
            node = result.node
            section = self._format_node_context(graph, node, result)
            if not section:
                continue
            fingerprint = self._fingerprint(node)
            if fingerprint and fingerprint in seen_texts:
                continue
            remaining = char_budget - used_chars
            if remaining <= 0:
                break
            if remaining < 80:
                break
            if len(section) > remaining:
                section = section[: max(0, remaining - 20)].rstrip() + "\n[truncated]"
            if len(section) <= 0:
                continue
            sections.append(section)
            selected.append(result)
            citations.append(self._citation(result))
            used_chars += len(section)
            if fingerprint:
                seen_texts.add(fingerprint)

        return ContextBundle(
            query=query,
            selected_nodes=selected,
            context_text="\n\n---\n\n".join(sections),
            citations=citations,
            debug={
                "token_budget": token_budget,
                "char_budget": char_budget,
                "used_chars": used_chars,
                "input_ranked_nodes": len(ranked_results),
                "selected_context_nodes": len(selected),
            },
        )

    def _format_node_context(
        self,
        graph: DocumentGraph,
        node: DocumentNode,
        result: RetrievalResult,
    ) -> str:
        lines: list[str] = [
            f"[Node: {node.node_id}]",
            f"Title: {node.title or '(untitled)'}",
            f"Score: {result.score:.6f} | PPR: {result.ppr_score:.6f} | Seed: {result.seed_score:.6f}",
        ]
        location = self._location(node)
        if location:
            lines.append(f"Citation: {location}")

        if self.include_parent_summary and node.parent_id:
            parent = graph.get_node(node.parent_id)
            if parent and parent.summary:
                lines.append(f"Parent summary: {parent.summary}")

        if node.summary:
            lines.append(f"Summary: {node.summary}")
        if node.text:
            excerpt = node.text.strip()
            if len(excerpt) > self.max_chars_per_node:
                excerpt = excerpt[: self.max_chars_per_node].rstrip() + "..."
            lines.append(f"Text: {excerpt}")
        elif node.metadata.get("content"):
            lines.append(f"Text: {str(node.metadata['content'])[: self.max_chars_per_node]}")

        if self.include_sibling_context:
            sibling_titles = self._sibling_titles(graph, node)
            if sibling_titles:
                lines.append(f"Nearby sections: {', '.join(sibling_titles[:4])}")
        return "\n".join(lines)

    def _citation(self, result: RetrievalResult) -> dict[str, object]:
        node = result.node
        return {
            "node_id": node.node_id,
            "title": node.title,
            "start_index": node.start_index,
            "end_index": node.end_index,
            "line_num": node.line_num,
            "score": result.score,
            "ppr_score": result.ppr_score,
            "seed_score": result.seed_score,
        }

    def _location(self, node: DocumentNode) -> str | None:
        if node.start_index is not None and node.end_index is not None:
            if node.start_index == node.end_index:
                return f"page {node.start_index}"
            return f"pages {node.start_index}-{node.end_index}"
        if node.start_index is not None:
            return f"page {node.start_index}"
        if node.line_num is not None:
            return f"line {node.line_num}"
        return None

    def _fingerprint(self, node: DocumentNode) -> str:
        text = (node.text or node.summary or "").strip().lower()
        return " ".join(text.split())[:500]

    def _sibling_titles(self, graph: DocumentGraph, node: DocumentNode) -> list[str]:
        if not node.parent_id:
            return []
        titles: list[str] = []
        for candidate in graph.nodes.values():
            if candidate.parent_id == node.parent_id and candidate.node_id != node.node_id and candidate.title:
                titles.append(candidate.title)
        return titles
