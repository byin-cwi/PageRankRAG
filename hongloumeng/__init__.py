"""Dream of the Red Chamber authorship consistency demo utilities."""

from .authorship_analyzer import HongLouMengAuthorshipAnalyzer, PageRankRAGAdapter
from .graph_builder import HongLouMengGraphBuilder
from .parser import chapter_stats, load_text, split_chapters
from .schema import AuthorshipReport, Chapter, EvidenceCluster, EvidenceEdge, EvidenceNode

__all__ = [
    "AuthorshipReport",
    "Chapter",
    "EvidenceCluster",
    "EvidenceEdge",
    "EvidenceNode",
    "HongLouMengAuthorshipAnalyzer",
    "HongLouMengGraphBuilder",
    "PageRankRAGAdapter",
    "chapter_stats",
    "load_text",
    "split_chapters",
]
