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

## Quick Start: PPR Retrieval From an Existing PageIndex Tree

```python
from pageindex.graph import GraphRetriever

pageindex_tree = {
    "node_id": "root",
    "title": "Annual Report",
    "summary": "Company annual report covering business, risk, financials, and cash flow.",
    "nodes": [
        {
            "node_id": "financials",
            "title": "Management Discussion and Financial Results",
            "summary": "Discussion of revenue, expenses, margins, operating income and cash flow.",
            "nodes": [
                {
                    "node_id": "cash_flow",
                    "title": "Operating Cash Flow",
                    "summary": "Operating cash flow declined due to higher inventory and accounts receivable.",
                    "start_index": 55,
                    "end_index": 58,
                    "text": "Net cash provided by operating activities decreased primarily due to working capital changes, including higher inventory and accounts receivable.",
                },
                {
                    "node_id": "working_capital",
                    "title": "Working Capital",
                    "summary": "Working capital increased because of inventory build and delayed customer payments.",
                    "start_index": 59,
                    "end_index": 62,
                    "text": "The increase in working capital reflected inventory purchases and slower collections from customers.",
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

```text
pageindex/graph/
  schema.py             # DocumentNode, DocumentEdge, RetrievalResult, ContextBundle
  graph_builder.py      # PageIndex tree -> DocumentGraph
  pagerank.py           # Personalized PageRank and helpers
  scoring.py            # lexical seeds, structural score, evidence score
  graph_retriever.py    # end-to-end graph retriever
  context_builder.py    # evidence-aware context construction
  debug.py              # graph stats and debug helpers
```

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

Outputs include:

- `outputs/hongloumeng_authorship_report.md`
- `outputs/hongloumeng_authorship_report.json`
- `outputs/hongloumeng_evidence_graph.json`
- `outputs/hongloumeng_evidence_graph.html`
- `outputs/hongloumeng_first80_last40_graph.html`
- `outputs/hongloumeng_pageindex_baseline_report.md`
- `outputs/hongloumeng_pageindex_baseline_report.json`
- `outputs/hongloumeng_pageindex_tree.json`

The PageIndex-style baseline builds a chapter tree and retrieves relevant chapters. PageRankRAG extends that tree into an evidence graph and retrieves cross-chapter evidence paths such as character -> motif -> event -> later chapter.

The report contains five evidence clusters:

1. 林黛玉人物弧线
2. 宝黛钗关系结构
3. 伏笔与判词回收
4. 家族衰败主题
5. 叙事与语言风格信号

## FinanceBench Experiments

The repository includes a local FinanceBench evaluation harness and result artifacts. See [experiment.md](experiment.md) for the complete report.

### Retrieval-Only Results

Full 150-case FinanceBench annotation-derived evaluation, `top_k=5`:

| Method | n | Recall | Precision | MRR | nDCG |
|---|---:|---:|---:|---:|---:|
| `ppr_graph` | 150 | 0.968 | 0.241 | 0.786 | 0.826 |
| `tree_route` | 150 | 0.602 | 0.139 | 0.693 | 0.623 |

Nontrivial 57-case subset, `top_k=5`:

| Method | n | Recall | Precision | MRR | nDCG |
|---|---:|---:|---:|---:|---:|
| `ppr_graph` | 57 | 0.915 | 0.239 | 0.610 | 0.670 |
| `tree_route` | 57 | 0.357 | 0.084 | 0.421 | 0.371 |

### GPT QA Results

Full 150-case FinanceBench evaluation with `gpt-4o-mini`:

| Method | n | AnswerAcc | OracleSupport | TokenF1 |
|---|---:|---:|---:|---:|
| `ppr_graph` | 150 | 0.353 | 0.513 | 0.198 |
| `tree_route` | 150 | 0.353 | 0.453 | 0.198 |

Interpretation: PPR improves evidence coverage, especially for domain-relevant and novel-generated questions. In this experiment, final answer accuracy is still tied because answer synthesis, numeric normalization, and table-aware reasoning remain bottlenecks.

## Reproduce FinanceBench Experiments

Retrieval-only full run:

```bash
python examples/financebench_retrieval_eval.py \
  --min_doc_evidence 1 \
  --top_k 5 \
  --output_csv examples/outputs/financebench_retrieval_eval_top5_all150.csv
```

Local no-API QA:

```bash
python examples/financebench_qa_eval.py \
  --generator extractive \
  --top_k 5 \
  --min_doc_evidence 1 \
  --output_csv examples/outputs/financebench_qa_eval_top5_all150.csv
```

OpenAI-backed QA:

```bash
export OPENAI_API_KEY="..."

python examples/financebench_qa_eval.py \
  --generator openai \
  --model gpt-4o-mini \
  --top_k 5 \
  --min_doc_evidence 1 \
  --openai_batch_size 10 \
  --max_context_chars 10000 \
  --output_csv examples/outputs/financebench_qa_eval_openai_top5_all150.csv \
  --api_sleep 1
```

## Tests

```bash
python -m pytest -q
```

Current local verification:

```text
17 passed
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
