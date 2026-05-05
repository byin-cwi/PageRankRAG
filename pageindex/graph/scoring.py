"""Graph retrieval extension for PageIndex."""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any

from .schema import DocumentGraph, DocumentNode, NodeType

_LATIN_OR_NUMBER_RE = re.compile(r"[A-Za-z0-9]+")
_CJK_RE = re.compile(r"[\u4e00-\u9fff]")


def lexical_seed_scores(
    query: str,
    graph: DocumentGraph,
    fields: tuple[str, ...] = ("title", "summary", "text"),
    top_k: int = 20,
) -> dict[str, float]:
    """Return lexical seed scores without embeddings or external search services."""
    query_tokens = _tokenize(query)
    if not query_tokens or top_k <= 0:
        return {}
    document_frequency = _document_frequency(graph, fields)
    n_docs = max(1, len(graph.nodes))
    raw_scores: dict[str, float] = {}

    for node_id, node in graph.nodes.items():
        score = 0.0
        for field in fields:
            value = getattr(node, field, None)
            if not value:
                continue
            field_tokens = _tokenize(value)
            if not field_tokens:
                continue
            counts = Counter(field_tokens)
            field_weight = _field_weight(field)
            length_norm = 1.0 / math.sqrt(max(1, len(field_tokens)))
            for token in query_tokens:
                tf = counts.get(token, 0)
                if tf <= 0:
                    continue
                idf = math.log((1 + n_docs) / (1 + document_frequency.get(token, 0))) + 1.0
                score += field_weight * (1.0 + math.log(tf)) * idf * length_norm
        if score > 0:
            raw_scores[node_id] = score

    normalized = normalize_scores(raw_scores)
    return dict(sorted(((node_id, score) for node_id, score in normalized.items() if score > 0), key=lambda item: item[1], reverse=True)[:top_k])


def merge_seed_scores(
    *seed_score_dicts: dict[str, float],
    weights: list[float] | None = None,
) -> dict[str, float]:
    """Merge multiple seed score dictionaries into a normalized seed vector."""
    if not seed_score_dicts:
        return {}
    if weights is None:
        weights = [1.0] * len(seed_score_dicts)
    if len(weights) != len(seed_score_dicts):
        raise ValueError("weights length must match number of seed score dictionaries")
    merged: dict[str, float] = {}
    for score_dict, weight in zip(seed_score_dicts, weights):
        for node_id, score in (score_dict or {}).items():
            if score > 0:
                merged[node_id] = merged.get(node_id, 0.0) + float(weight) * float(score)
    return {node_id: score for node_id, score in normalize_scores(merged).items() if score > 0}


def seed_scores_from_pageindex_results(results: Any) -> dict[str, float]:
    """Best-effort adapter for common PageIndex/tree-search result shapes."""
    scores: dict[str, float] = {}

    def visit(value: Any, rank: int = 0) -> None:
        if isinstance(value, dict):
            node_id = value.get("node_id") or value.get("id")
            score = value.get("score") or value.get("relevance") or value.get("confidence")
            if node_id:
                scores[str(node_id)] = max(scores.get(str(node_id), 0.0), float(score or 1.0 / (rank + 1)))
            for key in ("nodes", "children", "results", "selected_nodes"):
                if isinstance(value.get(key), list):
                    for index, item in enumerate(value[key]):
                        visit(item, index)
        elif isinstance(value, list):
            for index, item in enumerate(value):
                visit(item, index)

    visit(results)
    return normalize_scores(scores)


def structural_score(node: DocumentNode, graph: DocumentGraph) -> float:
    """Score nodes by useful specificity and navigability."""
    if node.node_type == NodeType.ROOT.value:
        return 0.05
    depth_score = 1.0 - min(abs(node.depth - 2) / 4.0, 0.8)
    location_bonus = 0.12 if node.start_index is not None or node.line_num is not None else 0.0
    child_count = sum(1 for candidate in graph.nodes.values() if candidate.parent_id == node.node_id)
    size_penalty = 0.0
    text_length = len(node.text or "")
    if child_count > 8:
        size_penalty += 0.15
    if text_length > 12000:
        size_penalty += 0.20
    if not node.text and not node.summary:
        size_penalty += 0.15
    return _clamp(depth_score + location_bonus - size_penalty)


def evidence_score(node: DocumentNode) -> float:
    """Score nodes by density of answerable evidence."""
    text = " ".join(part for part in [node.title, node.summary, node.text] if part)
    if not text.strip():
        return 0.0
    score = 0.10
    if node.summary:
        score += 0.20
    if node.text:
        score += 0.25
    if node.start_index is not None or node.line_num is not None:
        score += 0.10
    if re.search(r"\d", text):
        score += 0.10
    if re.search(r"\b(because|due to|caused by|primarily|defined as|means|reflected|resulted)\b", text, re.I):
        score += 0.15
    if "|" in text or "\t" in text or re.search(r"\b(table|total|subtotal)\b", text, re.I):
        score += 0.10
    if len(text) > 250:
        score += 0.05
    return _clamp(score)


def normalize_scores(scores: dict[str, float]) -> dict[str, float]:
    """Min-max normalize scores into 0..1 while avoiding divide-by-zero."""
    positive = {key: float(value) for key, value in scores.items() if value > 0}
    if not positive:
        return {}
    min_score = min(positive.values())
    max_score = max(positive.values())
    if math.isclose(min_score, max_score):
        return {key: 1.0 for key in positive}
    return {
        key: _clamp((value - min_score) / (max_score - min_score))
        for key, value in positive.items()
    }


def _document_frequency(graph: DocumentGraph, fields: tuple[str, ...]) -> dict[str, int]:
    document_frequency: dict[str, int] = {}
    for node in graph.nodes.values():
        tokens: set[str] = set()
        for field in fields:
            tokens.update(_tokenize(getattr(node, field, None) or ""))
        for token in tokens:
            document_frequency[token] = document_frequency.get(token, 0) + 1
    return document_frequency


def _field_weight(field: str) -> float:
    return {"title": 3.0, "summary": 2.0, "text": 1.0}.get(field, 1.0)


def _tokenize(text: str) -> list[str]:
    lowered = text.lower()
    tokens = _LATIN_OR_NUMBER_RE.findall(lowered)
    cjk_chars = _CJK_RE.findall(lowered)
    tokens.extend(cjk_chars)
    tokens.extend("".join(cjk_chars[index : index + 2]) for index in range(max(0, len(cjk_chars) - 1)))
    return [token for token in tokens if token and token not in _STOPWORDS]


def _clamp(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


_STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "by",
    "for",
    "from",
    "in",
    "is",
    "of",
    "on",
    "or",
    "the",
    "to",
    "what",
    "which",
    "with",
}
