"""Schema objects for the Hong Lou Meng authorship consistency demo."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class Chapter:
    chapter_id: str
    chapter_num: int
    title: str
    text: str
    part: str
    start_char: int | None = None
    end_char: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class EvidenceNode:
    node_id: str
    node_type: str
    label: str
    chapter_num: int | None = None
    part: str | None = None
    text_excerpt: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class EvidenceEdge:
    source: str
    target: str
    edge_type: str
    weight: float = 1.0
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class EvidenceCluster:
    cluster_id: str
    title: str
    question: str
    top_nodes: list[dict[str, Any]]
    top_edges: list[dict[str, Any]]
    continuity_signals: list[str]
    discontinuity_signals: list[str]
    citations: list[dict[str, Any]]
    score: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class AuthorshipReport:
    title: str
    query: str
    conclusion: str
    consistency_score: float
    subscores: dict[str, float]
    clusters: list[EvidenceCluster]
    graph_stats: dict[str, Any]
    limitations: list[str]

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["clusters"] = [cluster.to_dict() for cluster in self.clusters]
        return data
