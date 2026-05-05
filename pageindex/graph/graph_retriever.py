"""Graph retrieval extension for PageIndex."""

from __future__ import annotations

from typing import Any

from .context_builder import EvidenceAwareContextBuilder
from .graph_builder import DocumentGraphBuilder
from .pagerank import personalized_pagerank, topk_scores
from .schema import ContextBundle, DocumentGraph, RetrievalResult
from .scoring import (
    evidence_score,
    lexical_seed_scores,
    merge_seed_scores,
    normalize_scores,
    structural_score,
)


DEFAULT_SCORING_WEIGHTS = {
    "ppr": 0.55,
    "seed": 0.25,
    "structural": 0.10,
    "evidence": 0.10,
}


class GraphRetriever:
    def __init__(
        self,
        pageindex_tree: dict[str, Any] | list[dict[str, Any]],
        graph_builder: DocumentGraphBuilder | None = None,
        damping: float = 0.85,
        seed_top_k: int = 20,
        retrieve_top_k: int = 10,
        use_lexical_seed: bool = True,
        edge_config: dict[str, Any] | None = None,
        scoring_weights: dict[str, float] | None = None,
    ) -> None:
        edge_config = edge_config or {}
        self.graph_builder = graph_builder or DocumentGraphBuilder(**edge_config)
        self.graph = self.graph_builder.build(pageindex_tree)
        self.damping = damping
        self.seed_top_k = seed_top_k
        self.retrieve_top_k = retrieve_top_k
        self.use_lexical_seed = use_lexical_seed
        self.scoring_weights = {**DEFAULT_SCORING_WEIGHTS, **(scoring_weights or {})}
        self.context_builder = EvidenceAwareContextBuilder()

    def retrieve(
        self,
        query: str,
        seed_scores: dict[str, float] | None = None,
        top_k: int | None = None,
        return_context: bool = True,
        token_budget: int = 6000,
    ) -> ContextBundle:
        """Run seed selection, PPR propagation, reranking, and context building."""
        top_k = top_k if top_k is not None else self.retrieve_top_k
        explicit_seed_scores = seed_scores or {}
        lexical_scores = (
            lexical_seed_scores(query, self.graph, top_k=self.seed_top_k)
            if self.use_lexical_seed
            else {}
        )
        merged_seeds = merge_seed_scores(explicit_seed_scores, lexical_scores, weights=[1.0, 1.0])
        ppr_scores = personalized_pagerank(
            graph=self.graph,
            personalization=merged_seeds,
            damping=self.damping,
        )
        ranked = self._rank_nodes(merged_seeds, ppr_scores, top_k=top_k)
        if return_context:
            bundle = self.context_builder.build(
                query=query,
                graph=self.graph,
                ranked_results=ranked,
                token_budget=token_budget,
            )
        else:
            bundle = ContextBundle(
                query=query,
                selected_nodes=ranked,
                context_text="",
                citations=[],
                debug={},
            )
        bundle.debug.update(
            {
                "seeds": sorted(merged_seeds.items(), key=lambda item: item[1], reverse=True),
                "lexical_seeds": sorted(lexical_scores.items(), key=lambda item: item[1], reverse=True),
                "ppr_top_nodes": topk_scores(ppr_scores, max(top_k, 1)),
                "final_top_nodes": [(result.node_id, result.score) for result in ranked],
                "graph_stats": self.graph.stats(),
                "scoring_weights": self.scoring_weights,
                "damping": self.damping,
            }
        )
        return bundle

    def _rank_nodes(
        self,
        seed_scores: dict[str, float],
        ppr_scores: dict[str, float],
        top_k: int,
    ) -> list[RetrievalResult]:
        ppr_normalized = normalize_scores(ppr_scores)
        seed_normalized = normalize_scores(seed_scores)
        structural_scores = {
            node_id: structural_score(node, self.graph)
            for node_id, node in self.graph.nodes.items()
        }
        evidence_scores = {
            node_id: evidence_score(node)
            for node_id, node in self.graph.nodes.items()
        }
        results: list[RetrievalResult] = []
        for node_id, node in self.graph.nodes.items():
            ppr = ppr_normalized.get(node_id, 0.0)
            seed = seed_normalized.get(node_id, 0.0)
            structural = structural_scores.get(node_id, 0.0)
            evidence = evidence_scores.get(node_id, 0.0)
            final_score = (
                self.scoring_weights["ppr"] * ppr
                + self.scoring_weights["seed"] * seed
                + self.scoring_weights["structural"] * structural
                + self.scoring_weights["evidence"] * evidence
            )
            results.append(
                RetrievalResult(
                    node_id=node_id,
                    score=final_score,
                    ppr_score=ppr_scores.get(node_id, 0.0),
                    seed_score=seed_scores.get(node_id, 0.0),
                    structural_score=structural,
                    evidence_score=evidence,
                    node=node,
                    reason=(
                        f"score={final_score:.4f}; ppr={ppr:.4f}; "
                        f"seed={seed:.4f}; structural={structural:.4f}; evidence={evidence:.4f}"
                    ),
                )
            )
        results.sort(key=lambda result: result.score, reverse=True)
        return results[: max(0, top_k)]


def retrieve_with_ppr(
    pageindex_tree: dict[str, Any] | list[dict[str, Any]],
    query: str,
    seed_scores: dict[str, float] | None = None,
    top_k: int = 10,
    token_budget: int = 6000,
    **kwargs: Any,
) -> ContextBundle:
    """Lightweight compatibility entry point for PageIndex + query-conditioned PPR."""
    retriever = GraphRetriever(
        pageindex_tree=pageindex_tree,
        retrieve_top_k=top_k,
        **kwargs,
    )
    return retriever.retrieve(
        query=query,
        seed_scores=seed_scores,
        top_k=top_k,
        token_budget=token_budget,
    )
