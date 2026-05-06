"""Graph retrieval extension for PageIndex."""

from __future__ import annotations

import hashlib
from collections.abc import Iterable
from typing import Any

from .schema import DocumentEdge, DocumentGraph, DocumentNode, EdgeType, NodeType


DEFAULT_EDGE_WEIGHTS: dict[str, float] = {
    EdgeType.PARENT_CHILD.value: 0.30,
    EdgeType.CHILD_PARENT.value: 0.20,
    EdgeType.SIBLING.value: 0.15,
    EdgeType.PAGE_ADJACENCY.value: 0.10,
    EdgeType.SUMMARY_DETAIL.value: 0.25,
    EdgeType.REFERENCE.value: 0.40,
    EdgeType.ENTITY_COOCCURRENCE.value: 0.20,
    EdgeType.TABLE_TEXT.value: 0.35,
}


class DocumentGraphBuilder:
    def __init__(
        self,
        include_parent_child: bool = True,
        include_sibling: bool = True,
        include_page_adjacency: bool = True,
        include_summary_detail: bool = True,
        include_references: bool = False,
        include_entity_cooccurrence: bool = False,
        edge_weights: dict[str, float] | None = None,
    ) -> None:
        self.include_parent_child = include_parent_child
        self.include_sibling = include_sibling
        self.include_page_adjacency = include_page_adjacency
        self.include_summary_detail = include_summary_detail
        self.include_references = include_references
        self.include_entity_cooccurrence = include_entity_cooccurrence
        self.edge_weights = {**DEFAULT_EDGE_WEIGHTS, **(edge_weights or {})}

    def build(self, pageindex_tree: dict[str, Any] | list[dict[str, Any]]) -> DocumentGraph:
        """Build a heterogeneous document graph from a PageIndex tree.

        The builder accepts both a single root dict and a list of PageIndex root
        nodes. Missing node ids are replaced with stable ids based on path,
        title, location, and text snippets.
        """
        graph = DocumentGraph()
        if not pageindex_tree:
            return graph

        roots = pageindex_tree if isinstance(pageindex_tree, list) else [pageindex_tree]
        extracted: list[tuple[DocumentNode, list[str]]] = []
        for index, root in enumerate(roots):
            if isinstance(root, dict):
                self._extract_node(
                    raw_node=root,
                    graph=graph,
                    extracted=extracted,
                    depth=0,
                    parent_id=None,
                    path=(str(index),),
                )

        if self.include_page_adjacency:
            self._add_page_adjacency_edges(graph)
        if self.include_references:
            self._add_reference_edges(graph)
        if self.include_entity_cooccurrence:
            self._add_entity_cooccurrence_edges(graph)
        return graph

    def _extract_node(
        self,
        raw_node: dict[str, Any],
        graph: DocumentGraph,
        extracted: list[tuple[DocumentNode, list[str]]],
        depth: int,
        parent_id: str | None,
        path: tuple[str, ...],
    ) -> str:
        child_items = self._children(raw_node)
        node = self._to_document_node(raw_node, depth=depth, parent_id=parent_id, path=path)
        graph.add_node(node)
        extracted.append((node, list(raw_node.keys())))

        if self.include_parent_child and parent_id:
            graph.add_edge(
                DocumentEdge(
                    source=parent_id,
                    target=node.node_id,
                    edge_type=EdgeType.PARENT_CHILD.value,
                    weight=self._weight(EdgeType.PARENT_CHILD.value),
                )
            )
            graph.add_edge(
                DocumentEdge(
                    source=node.node_id,
                    target=parent_id,
                    edge_type=EdgeType.CHILD_PARENT.value,
                    weight=self._weight(EdgeType.CHILD_PARENT.value),
                )
            )

        if self.include_summary_detail and node.summary and node.text:
            graph.add_edge(
                DocumentEdge(
                    source=node.node_id,
                    target=node.node_id,
                    edge_type=EdgeType.SUMMARY_DETAIL.value,
                    weight=self._weight(EdgeType.SUMMARY_DETAIL.value),
                    metadata={"summary_length": len(node.summary), "text_length": len(node.text)},
                )
            )

        child_ids: list[str] = []
        for index, child in enumerate(child_items):
            if isinstance(child, dict):
                child_id = self._extract_node(
                    raw_node=child,
                    graph=graph,
                    extracted=extracted,
                    depth=depth + 1,
                    parent_id=node.node_id,
                    path=(*path, str(index)),
                )
                child_ids.append(child_id)

        if self.include_sibling:
            self._add_sibling_edges(graph, child_ids)
        return node.node_id

    def _to_document_node(
        self,
        raw_node: dict[str, Any],
        depth: int,
        parent_id: str | None,
        path: tuple[str, ...],
    ) -> DocumentNode:
        title = self._optional_str(raw_node.get("title"))
        summary = self._optional_str(raw_node.get("summary"))
        text = self._optional_str(raw_node.get("text") or raw_node.get("content"))
        start_index = self._optional_int(raw_node.get("start_index"))
        end_index = self._optional_int(raw_node.get("end_index"))
        line_num = self._optional_int(raw_node.get("line_num"))
        node_type = self._infer_node_type(raw_node, depth=depth, text=text)
        node_id = self._node_id(raw_node, path, title, start_index, end_index, line_num, text)
        metadata = {
            key: value
            for key, value in raw_node.items()
            if key
            not in {
                "node_id",
                "id",
                "title",
                "summary",
                "text",
                "content",
                "start_index",
                "end_index",
                "line_num",
                "nodes",
                "children",
            }
        }
        raw_metadata = metadata.pop("metadata", None)
        if isinstance(raw_metadata, dict):
            metadata.update(raw_metadata)
        elif raw_metadata is not None:
            metadata["raw_metadata"] = raw_metadata
        if "content" in raw_node and "text" not in raw_node:
            metadata["content_field_used_as_text"] = True

        return DocumentNode(
            node_id=node_id,
            title=title,
            summary=summary,
            text=text,
            node_type=node_type,
            start_index=start_index,
            end_index=end_index,
            line_num=line_num,
            depth=depth,
            parent_id=parent_id,
            metadata=metadata,
        )

    def _node_id(
        self,
        raw_node: dict[str, Any],
        path: tuple[str, ...],
        title: str | None,
        start_index: int | None,
        end_index: int | None,
        line_num: int | None,
        text: str | None,
    ) -> str:
        explicit = raw_node.get("node_id") or raw_node.get("id")
        if explicit is not None and str(explicit).strip():
            return str(explicit)
        basis = "|".join(
            [
                "/".join(path),
                title or "",
                str(start_index or ""),
                str(end_index or ""),
                str(line_num or ""),
                (text or "")[:160],
            ]
        )
        digest = hashlib.sha1(basis.encode("utf-8")).hexdigest()[:12]
        return f"auto_{digest}"

    def _children(self, raw_node: dict[str, Any]) -> list[dict[str, Any]]:
        children: list[dict[str, Any]] = []
        for key in ("nodes", "children"):
            value = raw_node.get(key)
            if isinstance(value, list):
                children.extend(child for child in value if isinstance(child, dict))
        return children

    def _add_sibling_edges(self, graph: DocumentGraph, child_ids: list[str]) -> None:
        for left, right in zip(child_ids, child_ids[1:]):
            weight = self._weight(EdgeType.SIBLING.value)
            graph.add_edge(DocumentEdge(left, right, EdgeType.SIBLING.value, weight))
            graph.add_edge(DocumentEdge(right, left, EdgeType.SIBLING.value, weight))

    def _add_page_adjacency_edges(self, graph: DocumentGraph) -> None:
        positioned = [
            node
            for node in graph.nodes.values()
            if node.start_index is not None or node.line_num is not None
        ]
        positioned.sort(key=lambda node: (node.start_index or node.line_num or 0, node.depth))
        for left, right in zip(positioned, positioned[1:]):
            if left.node_id == right.node_id:
                continue
            if not self._is_adjacent(left, right):
                continue
            weight = self._weight(EdgeType.PAGE_ADJACENCY.value)
            metadata = {"basis": "line_num" if left.line_num and right.line_num else "page_index"}
            graph.add_edge(DocumentEdge(left.node_id, right.node_id, EdgeType.PAGE_ADJACENCY.value, weight, metadata))
            graph.add_edge(DocumentEdge(right.node_id, left.node_id, EdgeType.PAGE_ADJACENCY.value, weight, metadata))

    def _is_adjacent(self, left: DocumentNode, right: DocumentNode) -> bool:
        if left.line_num is not None and right.line_num is not None:
            return abs(right.line_num - left.line_num) <= 5
        left_end = left.end_index if left.end_index is not None else left.start_index
        right_start = right.start_index if right.start_index is not None else right.end_index
        if left_end is None or right_start is None:
            return False
        return 0 <= right_start - left_end <= 2

    def _add_reference_edges(self, graph: DocumentGraph) -> None:
        # Extension hook: PageIndex trees do not expose references consistently.
        for node in graph.nodes.values():
            references = node.metadata.get("references")
            if not isinstance(references, Iterable) or isinstance(references, (str, bytes)):
                continue
            for target in references:
                target_id = str(target)
                if target_id in graph.nodes:
                    graph.add_edge(
                        DocumentEdge(
                            node.node_id,
                            target_id,
                            EdgeType.REFERENCE.value,
                            self._weight(EdgeType.REFERENCE.value),
                        )
                    )

    def _add_entity_cooccurrence_edges(self, graph: DocumentGraph) -> None:
        # Placeholder hook for downstream NLP/entity extraction without adding deps.
        return

    def _infer_node_type(self, raw_node: dict[str, Any], depth: int, text: str | None) -> str:
        explicit = raw_node.get("node_type") or raw_node.get("type")
        if explicit:
            return str(explicit)
        title = str(raw_node.get("title") or "").lower()
        if depth == 0:
            return NodeType.ROOT.value
        if "table" in title or raw_node.get("table"):
            return NodeType.TABLE.value
        if raw_node.get("line_num") is not None:
            return NodeType.SECTION.value
        if raw_node.get("start_index") is not None and raw_node.get("end_index") is not None:
            return NodeType.PAGE.value if raw_node.get("start_index") == raw_node.get("end_index") else NodeType.SECTION.value
        if text:
            return NodeType.PARAGRAPH.value
        return NodeType.UNKNOWN.value

    def _weight(self, edge_type: str) -> float:
        return float(self.edge_weights.get(edge_type, 1.0))

    def _optional_str(self, value: Any) -> str | None:
        if value is None:
            return None
        text = str(value).strip()
        return text or None

    def _optional_int(self, value: Any) -> int | None:
        if value is None or value == "":
            return None
        try:
            return int(value)
        except (TypeError, ValueError):
            return None
