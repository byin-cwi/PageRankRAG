"""Graph retrieval extension for PageIndex."""

from __future__ import annotations

from .schema import DocumentGraph


def graph_debug_summary(graph: DocumentGraph) -> dict[str, object]:
    """Return compact graph diagnostics for logging or examples."""
    return graph.stats()
