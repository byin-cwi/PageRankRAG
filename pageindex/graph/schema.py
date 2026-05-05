"""Graph retrieval extension for PageIndex."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any


class NodeType(str, Enum):
    ROOT = "root"
    SECTION = "section"
    PAGE = "page"
    SUMMARY = "summary"
    TABLE = "table"
    PARAGRAPH = "paragraph"
    UNKNOWN = "unknown"


class EdgeType(str, Enum):
    PARENT_CHILD = "parent_child"
    CHILD_PARENT = "child_parent"
    SIBLING = "sibling"
    PAGE_ADJACENCY = "page_adjacency"
    SUMMARY_DETAIL = "summary_detail"
    REFERENCE = "reference"
    ENTITY_COOCCURRENCE = "entity_cooccurrence"
    TABLE_TEXT = "table_text"


@dataclass
class DocumentNode:
    node_id: str
    title: str | None = None
    summary: str | None = None
    text: str | None = None
    node_type: str = NodeType.UNKNOWN.value
    start_index: int | None = None
    end_index: int | None = None
    line_num: int | None = None
    depth: int = 0
    parent_id: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class DocumentEdge:
    source: str
    target: str
    edge_type: str
    weight: float = 1.0
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class RetrievalResult:
    node_id: str
    score: float
    ppr_score: float
    seed_score: float
    structural_score: float
    evidence_score: float
    node: DocumentNode
    reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["node"] = self.node.to_dict()
        return data


@dataclass
class ContextBundle:
    query: str
    selected_nodes: list[RetrievalResult]
    context_text: str
    citations: list[dict[str, Any]]
    debug: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "query": self.query,
            "selected_nodes": [result.to_dict() for result in self.selected_nodes],
            "context_text": self.context_text,
            "citations": self.citations,
            "debug": self.debug,
        }


class DocumentGraph:
    """Lightweight directed document graph used by graph retrieval."""

    def __init__(self) -> None:
        self.nodes: dict[str, DocumentNode] = {}
        self.edges: list[DocumentEdge] = []
        self._adjacency: dict[str, list[tuple[str, float, str]]] = {}

    def add_node(self, node: DocumentNode) -> None:
        self.nodes[node.node_id] = node
        self._adjacency.setdefault(node.node_id, [])

    def add_edge(self, edge: DocumentEdge) -> None:
        if edge.source not in self.nodes or edge.target not in self.nodes:
            return
        self.edges.append(edge)
        self._adjacency.setdefault(edge.source, []).append(
            (edge.target, float(edge.weight), edge.edge_type)
        )

    def get_node(self, node_id: str) -> DocumentNode | None:
        return self.nodes.get(node_id)

    def neighbors(self, node_id: str) -> list[tuple[str, float, str]]:
        return list(self._adjacency.get(node_id, []))

    def to_adjacency(self) -> dict[str, list[tuple[str, float]]]:
        return {
            node_id: [(target, weight) for target, weight, _ in neighbors]
            for node_id, neighbors in self._adjacency.items()
        }

    def to_networkx(self) -> Any:
        """Return a networkx.DiGraph when networkx is installed."""
        try:
            import networkx as nx
        except ImportError as exc:
            raise ImportError(
                "networkx is not installed. Install it to export DocumentGraph to networkx."
            ) from exc

        graph = nx.DiGraph()
        for node_id, node in self.nodes.items():
            graph.add_node(node_id, **node.to_dict())
        for edge in self.edges:
            graph.add_edge(
                edge.source,
                edge.target,
                weight=edge.weight,
                edge_type=edge.edge_type,
                **edge.metadata,
            )
        return graph

    def stats(self) -> dict[str, Any]:
        edge_type_counts: dict[str, int] = {}
        depth_distribution: dict[int, int] = {}
        for edge in self.edges:
            edge_type_counts[edge.edge_type] = edge_type_counts.get(edge.edge_type, 0) + 1
        for node in self.nodes.values():
            depth_distribution[node.depth] = depth_distribution.get(node.depth, 0) + 1
        return {
            "num_nodes": len(self.nodes),
            "num_edges": len(self.edges),
            "edge_type_counts": edge_type_counts,
            "depth_distribution": depth_distribution,
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "nodes": [node.to_dict() for node in self.nodes.values()],
            "edges": [edge.to_dict() for edge in self.edges],
            "stats": self.stats(),
        }
