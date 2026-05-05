# Graph-based Retrieval with Personalized PageRank

This implementation is a graph retrieval extension for VectifyAI/PageIndex. It keeps the original PageIndex tree construction and retrieval APIs intact, then adds an optional PageIndex + query-conditioned Personalized PageRank retrieval path.

## Why This Extension Exists

PageIndex tree search is strong for structured long-document retrieval and explainability, but a tree router can make local mistakes. If a high-level branch is missed, later search steps may never inspect relevant cross-section evidence.

Personalized PageRank helps by turning the PageIndex tree into a heterogeneous document graph and propagating query relevance across parent-child, sibling, adjacency, and summary-detail relations. This can improve recall, evidence coverage, citation stability, and context construction for long-document RAG.

## Workflow

```text
PageIndex tree -> DocumentGraph -> seeds -> PPR -> rerank -> context
```

1. Build the normal PageIndex tree with the existing PDF or Markdown pipeline.
2. Convert the tree to `DocumentGraph`.
3. Select query seeds with lexical matching or user-provided seeds.
4. Run weighted Personalized PageRank.
5. Rerank nodes with PPR, seed, structural, and evidence scores.
6. Build citation-aware context for answer generation.

## Node And Edge Types

Node types include `root`, `section`, `page`, `summary`, `table`, `paragraph`, and `unknown`.

Edge types include `parent_child`, `child_parent`, `sibling`, `page_adjacency`, `summary_detail`, `reference`, `entity_cooccurrence`, and `table_text`.

Reference, entity cooccurrence, and table-text links are extension points in the initial implementation. They do not require additional services or external APIs.

## Usage

Build graph statistics from an existing tree JSON:

```bash
python examples/build_graph_from_pageindex.py \
  --tree_path ./examples/documents/results/2023-annual-report_structure.json
```

Run query-conditioned PPR retrieval:

```bash
python examples/rag_with_ppr.py \
  --tree_path ./output/pageindex_tree.json \
  --query "What are the main reasons for operating cash flow decline?" \
  --top_k 8 \
  --show_debug
```

Use from Python:

```python
from pageindex.graph import retrieve_with_ppr

bundle = retrieve_with_ppr(
    pageindex_tree,
    "What caused the decline in operating cash flow?",
    top_k=8,
)
print(bundle.context_text)
print(bundle.citations)
```

## Compatibility With PageIndex

The extension reads PageIndex tree output from `page_index.py` or `page_index_md.py`. It does not reparse PDFs, does not replace the original tree search, and does not change the original default behavior. Graph retrieval is only used when callers explicitly import `pageindex.graph` or call `retrieve_with_ppr`.

## Current Limits

- Initial seed selection is lexical, not LLM-based or embedding-based.
- Reference, entity, and table-text edges are lightweight extension hooks.
- PPR improvements should be validated on concrete benchmarks before production claims.
- The implementation avoids vector databases and external APIs by design.

## Future Work

- LLM-assisted seed selection.
- Cross-reference extraction.
- Table-text linking.
- Community detection over large document graphs.
- Evaluation on FinanceBench, MultiHop-RAG, and long-document QA benchmarks.
