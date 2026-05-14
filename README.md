# PageRankRAG

PageRankRAG is a graph-based retrieval extension for [VectifyAI/PageIndex](https://github.com/VectifyAI/PageIndex). It keeps the original PageIndex tree construction and tree-search workflow intact, then adds an optional GraphRAG layer:

```text
PDF / Markdown
-> PageIndex tree
-> DocumentGraph
-> query-conditioned seed nodes
-> Personalized PageRank
-> evidence-aware reranking
-> context bundle for QA
```

The goal is to reduce local routing failures in long-document RAG. A pure tree route can miss evidence when an early high-level branch is selected incorrectly. PageRankRAG converts the PageIndex tree into a heterogeneous document graph and propagates query relevance across parent-child, sibling, page-adjacent, and summary-detail edges.

This repository is an extension of the MIT-licensed PageIndex project, not a replacement. Existing PageIndex APIs, scripts, examples, and notebooks remain compatible.

**From Retrieval to Discovery.**

PageIndex builds the document tree. PageRankRAG turns it into an evidence graph and retrieves by relevance propagation.

PageIndex 为长文档 RAG 提供了层级文档索引，但基于树的检索可能受到局部路由错误和跨分支证据传播不足的限制。我们将 PageIndex 文档树扩展为异构文档证据图，并使用查询条件化 Personalized PageRank 在章节、页面、实体、主题、引用、事件和意象之间传播相关性，从而提升复杂长文档问答中的证据链检索能力。

PageIndex provides a hierarchical document index for long-document RAG, but tree-based retrieval may suffer from local routing errors and limited cross-branch evidence propagation. We extend the PageIndex tree into a heterogeneous document evidence graph and apply query-conditioned Personalized PageRank to propagate relevance across chapters, sections, entities, motifs, references, and events. This enables more robust evidence-chain retrieval for complex long-document QA.

## Highlight: FinanceBench Results

**PageRankRAG improves evidence retrieval coverage on FinanceBench.** See [experiment.md](experiment.md) for the full setup, result files, and interpretation.

Full 150-case FinanceBench retrieval evaluation, `top_k=5`:

| Method | Recall | Precision | MRR | nDCG |
|---|---:|---:|---:|---:|
| **`ppr_graph`** | **0.968** | **0.241** | **0.786** | **0.826** |
| `tree_route` | 0.602 | 0.139 | 0.693 | 0.623 |

Nontrivial 57-case subset, `top_k=5`:

| Method | Recall | Precision | MRR | nDCG |
|---|---:|---:|---:|---:|
| **`ppr_graph`** | **0.915** | **0.239** | **0.610** | **0.670** |
| `tree_route` | 0.357 | 0.084 | 0.421 | 0.371 |

GPT-backed QA on the full 150-case set with `gpt-4o-mini`:

| Method | AnswerAcc | OracleSupport | TokenF1 |
|---|---:|---:|---:|
| **`ppr_graph`** | 0.353 | **0.513** | 0.198 |
| `tree_route` | 0.353 | 0.453 | 0.198 |

Interpretation: PPR substantially improves evidence coverage and oracle support. Final answer accuracy remains limited by answer synthesis, numeric normalization, and table-aware reasoning.

## What This Adds

- `pageindex.graph`: graph retrieval extension layer.
- `DocumentGraphBuilder`: converts PageIndex-compatible trees into document graphs.
- `personalized_pagerank`: pure-Python Personalized PageRank with no mandatory NetworkX dependency.
- `GraphRetriever`: seed selection, PPR propagation, reranking, and context construction.
- `EvidenceAwareContextBuilder`: context bundle with citations and debug metadata.
- FinanceBench retrieval and QA experiments comparing `tree_route` vs `ppr_graph`.
- Runnable demos and visualizations for the difference between tree routing and PPR graph retrieval.

## Installation

```bash
pip install -r requirements.txt
```

The graph retrieval layer does not require an LLM, vector database, or external API. The original PageIndex tree construction may require LLM credentials depending on which PageIndex workflow you run.

Optional GPT-backed FinanceBench QA uses the OpenAI Responses API:

```bash
export OPENAI_API_KEY="..."
```

Do not commit API keys to this repository.

## Quick Start

```python
from pageindex.graph import GraphRetriever

pageindex_tree = {
    "node_id": "root",
    "title": "Annual Report",
    "nodes": [
        {
            "node_id": "financials",
            "title": "Financial Results",
            "nodes": [
                {
                    "node_id": "cash_flow",
                    "title": "Operating Cash Flow",
                    "summary": "Cash flow declined due to working capital changes.",
                    "text": "Operating cash flow decreased because inventory and accounts receivable increased.",
                },
                {
                    "node_id": "working_capital",
                    "title": "Working Capital",
                    "text": "Working capital increased because of inventory purchases and slower customer collections.",
                },
            ],
        }
    ],
}

retriever = GraphRetriever(pageindex_tree, retrieve_top_k=5)
bundle = retriever.retrieve("What caused the decline in operating cash flow?")

print(bundle.context_text)
print(bundle.citations)
print(bundle.debug["graph_stats"])
```

A convenience function is also available:

```python
from pageindex.graph_retrieve import retrieve_with_ppr

bundle = retrieve_with_ppr(pageindex_tree, "What caused the decline in operating cash flow?")
```

## Core Modules

- `pageindex/graph/schema.py`: nodes, edges, retrieval results, context bundles.
- `pageindex/graph/graph_builder.py`: PageIndex tree to `DocumentGraph`.
- `pageindex/graph/pagerank.py`: pure-Python Personalized PageRank.
- `pageindex/graph/scoring.py`: lexical seeds, structural score, evidence score.
- `pageindex/graph/graph_retriever.py`: end-to-end graph retrieval.
- `pageindex/graph/context_builder.py`: citation-aware context construction.

## Examples

Build a graph from an existing PageIndex tree JSON:

```bash
python examples/build_graph_from_pageindex.py \
  --tree_path ./output/pageindex_tree.json \
  --save_graph ./output/document_graph.json
```

Run PPR retrieval over an existing tree JSON:

```bash
python examples/rag_with_ppr.py \
  --tree_path ./output/pageindex_tree.json \
  --query "What are the main reasons for operating cash flow decline?" \
  --top_k 8 \
  --show_debug
```

Compare tree route vs PPR on a synthetic long-document finance case:

```bash
python examples/expanded_query_comparison.py
python examples/realistic_retrieval_experiment.py
```

Generate graph visualizations:

```bash
python examples/visualize_ppr_vs_tree_route.py
python examples/visualize_retrieval_experiment.py
```

Reproduce the highlighted FinanceBench retrieval result:

```bash
python examples/financebench_retrieval_eval.py \
  --min_doc_evidence 1 \
  --top_k 5 \
  --output_csv examples/outputs/financebench_retrieval_eval_top5_all150.csv
```

## Demo: Did One Person Write Dream of the Red Chamber?

中文名：**《红楼梦》作者一致性图检索实验**

This demo uses PageRankRAG to analyze evidence for continuity and discontinuity between the first 80 chapters and the last 40 chapters of *Dream of the Red Chamber*. It builds a heterogeneous literary evidence graph with characters, events, themes, motifs, poems, prophecies, locations, and chapter nodes, then uses Personalized PageRank to retrieve cross-chapter evidence clusters.

The demo is an evidence-retrieval demonstration, not a definitive scholarly conclusion about the authorship of *Dream of the Red Chamber*.

Run PageRankRAG graph retrieval:

```bash
python demos/hongloumeng_authorship_demo.py \
  --input 红楼梦.txt \
  --output outputs/hongloumeng_authorship_report.md \
  --json_output outputs/hongloumeng_authorship_report.json \
  --top_k 12 \
  --show_graph_stats
```

Run the PageIndex-style baseline on the same authorship-consistency task:

```bash
python demos/hongloumeng_pageindex_baseline_demo.py \
  --input 红楼梦.txt \
  --output outputs/hongloumeng_pageindex_baseline_report.md \
  --json_output outputs/hongloumeng_pageindex_baseline_report.json \
  --tree_output outputs/hongloumeng_pageindex_tree.json \
  --top_k 12
```

Outputs include Markdown reports, JSON reports, a PageIndex-compatible chapter tree, and HTML/JSON evidence graph visualizations under `outputs/`.

The PageIndex-style baseline builds a chapter tree and retrieves relevant chapters. PageRankRAG extends that tree into an evidence graph and retrieves cross-chapter evidence paths such as character -> motif -> event -> later chapter.

The report contains five evidence clusters:

1. 林黛玉人物弧线
2. 宝黛钗关系结构
3. 伏笔与判词回收
4. 家族衰败主题
5. 叙事与语言风格信号

## Tests

```bash
python -m pytest -q
```

Current local verification:

```text
26 passed
```

## Relationship to PageIndex

PageRankRAG is built on top of PageIndex. It preserves the original tree-building logic and adds an optional graph retrieval path. Use the original PageIndex workflow to produce trees from PDFs or Markdown, then pass the generated tree to the graph retriever.

Original PageIndex project:

- Repository: [VectifyAI/PageIndex](https://github.com/VectifyAI/PageIndex)
- License: MIT

## Limitations

- Current seed selection is lexical, not embedding-based or LLM-assisted.
- FinanceBench experiments use annotation-derived PageIndex-compatible evidence trees, not full PDF-derived trees.
- Reference, entity co-occurrence, and table-text graph edges are extension points; initial implementation is intentionally lightweight.
- Metrics-generated FinanceBench questions need table-aware extraction, unit normalization, and calculator support.
- GPT QA results depend on prompt style, model choice, and evaluator tolerance.

## Future Work

- LLM-assisted seed selection.
- Cross-reference extraction.
- Table-text linking edges.
- Numeric-tolerant evaluation for units, percentages, and rounding.
- Structured answer generation with supporting node IDs and calculations.
- Full PDF-derived PageIndex tree evaluation on FinanceBench and MultiHop-RAG.

## License

This repository preserves the MIT License from the original PageIndex project. See [LICENSE](LICENSE).
