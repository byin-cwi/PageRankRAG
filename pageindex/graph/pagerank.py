"""Graph retrieval extension for PageIndex."""

from __future__ import annotations

from .schema import DocumentGraph


def normalize_personalization(
    graph: DocumentGraph,
    personalization: dict[str, float],
) -> dict[str, float]:
    """Normalize a seed vector over graph nodes.

    Seeds whose node ids are not present in the graph are ignored. If no valid
    positive seed remains, a uniform vector over all graph nodes is returned.
    """
    node_ids = set(graph.nodes)
    valid = {
        node_id: max(0.0, float(score))
        for node_id, score in (personalization or {}).items()
        if node_id in node_ids and score > 0
    }
    if not graph.nodes:
        return {}
    total = sum(valid.values())
    if total <= 0:
        uniform = 1.0 / len(graph.nodes)
        return {node_id: uniform for node_id in graph.nodes}
    return {node_id: score / total for node_id, score in valid.items()}


def personalized_pagerank(
    graph: DocumentGraph,
    personalization: dict[str, float],
    damping: float = 0.85,
    max_iter: int = 100,
    tol: float = 1e-6,
    normalize_edges: bool = True,
) -> dict[str, float]:
    """Compute weighted Personalized PageRank.

    The implementation does not require networkx. Empty personalization, or a
    personalization vector containing only unknown/non-positive seeds, falls
    back to uniform personalization, equivalent to weighted global PageRank.
    Dangling nodes redistribute their mass according to the personalization
    vector. Returned scores are normalized and sum to approximately 1.
    """
    if not graph.nodes:
        return {}

    damping = min(max(float(damping), 0.0), 1.0)
    personalization_vector = normalize_personalization(graph, personalization)
    node_ids = list(graph.nodes)
    n_nodes = len(node_ids)
    scores = {node_id: 1.0 / n_nodes for node_id in node_ids}
    transitions = _transition_probabilities(graph, normalize_edges=normalize_edges)

    for _ in range(max_iter):
        next_scores = {
            node_id: (1.0 - damping) * personalization_vector.get(node_id, 0.0)
            for node_id in node_ids
        }
        dangling_mass = 0.0
        for source in node_ids:
            outgoing = transitions.get(source, [])
            if not outgoing:
                dangling_mass += scores[source]
                continue
            for target, probability in outgoing:
                next_scores[target] += damping * scores[source] * probability

        if dangling_mass:
            for node_id in node_ids:
                next_scores[node_id] += (
                    damping * dangling_mass * personalization_vector.get(node_id, 0.0)
                )

        delta = sum(abs(next_scores[node_id] - scores[node_id]) for node_id in node_ids)
        scores = next_scores
        if delta < tol:
            break

    return _normalize_total(scores)


def global_pagerank(
    graph: DocumentGraph,
    damping: float = 0.85,
    max_iter: int = 100,
    tol: float = 1e-6,
    normalize_edges: bool = True,
) -> dict[str, float]:
    """Compute weighted global PageRank using uniform personalization."""
    return personalized_pagerank(
        graph=graph,
        personalization={},
        damping=damping,
        max_iter=max_iter,
        tol=tol,
        normalize_edges=normalize_edges,
    )


def topk_scores(scores: dict[str, float], k: int) -> list[tuple[str, float]]:
    if k <= 0:
        return []
    return sorted(scores.items(), key=lambda item: item[1], reverse=True)[:k]


def _transition_probabilities(
    graph: DocumentGraph,
    normalize_edges: bool = True,
) -> dict[str, list[tuple[str, float]]]:
    transitions: dict[str, list[tuple[str, float]]] = {}
    for node_id in graph.nodes:
        outgoing = graph.neighbors(node_id)
        if not outgoing:
            transitions[node_id] = []
            continue
        if not normalize_edges:
            transitions[node_id] = [(target, float(weight)) for target, weight, _ in outgoing]
            continue
        total_weight = sum(max(0.0, float(weight)) for _, weight, _ in outgoing)
        if total_weight <= 0:
            probability = 1.0 / len(outgoing)
            transitions[node_id] = [(target, probability) for target, _, _ in outgoing]
        else:
            transitions[node_id] = [
                (target, max(0.0, float(weight)) / total_weight)
                for target, weight, _ in outgoing
            ]
    return transitions


def _normalize_total(scores: dict[str, float]) -> dict[str, float]:
    total = sum(scores.values())
    if total <= 0:
        if not scores:
            return {}
        uniform = 1.0 / len(scores)
        return {node_id: uniform for node_id in scores}
    return {node_id: score / total for node_id, score in scores.items()}
