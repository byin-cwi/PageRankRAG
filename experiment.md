# FinanceBench Retrieval and QA Experiment

This report summarizes the local experiments comparing the original PageIndex-style tree route baseline with the PageIndex + query-conditioned Personalized PageRank graph retriever implemented in this repository.

## Goal

PageIndex tree search is strong for structured long-document routing, but a wrong high-level route can miss relevant evidence in nearby sections or sibling pages. The graph extension converts the PageIndex-compatible tree into a heterogeneous document graph and propagates query relevance with Personalized PageRank (PPR). The expected benefit is improved evidence coverage and retrieval stability without replacing the original PageIndex API.

## Compared Methods

- `tree_route`: a deterministic PageIndex-style tree route baseline over the FinanceBench evidence tree.
- `ppr_graph`: graph retrieval using lexical seed selection, Personalized PageRank over document graph edges, reranking, and evidence-aware context construction.

Both methods use the same mock PageIndex-compatible trees derived from FinanceBench annotations. No vector database is used.

## Data

- Dataset: open FinanceBench JSONL from `PatronusAI/financebench`.
- Local file: `data/financebench/financebench_merged.jsonl`.
- Full evaluation size: 150 QA cases.
- Nontrivial subset: 57 cases with at least 4 evidence snippets in the document-scoped tree.

The current benchmark harness builds document-scoped evidence trees from FinanceBench annotations rather than parsing the original PDFs into full PageIndex trees. This makes the comparison reproducible and API-light, but it is not a full production PDF evaluation.

## Scripts

- `examples/financebench_retrieval_eval.py`: retrieval-only evaluation.
- `examples/financebench_qa_eval.py`: end-to-end QA evaluation with either local extractive answers or optional OpenAI Responses API answers.

The QA script supports:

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

The OpenAI mode batches multiple QA items per request to work with low RPM limits and retries on transient 429/5xx errors. API keys are read only from the process environment and are not written to disk.

## Metrics

Retrieval-only metrics:

- `Recall`: fraction of gold evidence leaf nodes recovered in top-k.
- `Precision`: fraction of retrieved top-k nodes that are gold evidence.
- `MRR`: reciprocal rank of the first gold evidence node.
- `nDCG`: ranking quality with gold evidence as relevance.

QA metrics:

- `AnswerAcc`: relaxed answer match against the FinanceBench gold answer.
- `OracleSupport`: whether the retrieved context contains the gold answer string or numeric value; this is a retrieval-to-QA upper-bound signal.
- `TokenF1`: token overlap between generated answer and gold answer.

## Retrieval-Only Results

Full 150-case evaluation, `top_k=5`:

| Method | n | Recall | Precision | MRR | nDCG |
|---|---:|---:|---:|---:|---:|
| `ppr_graph` | 150 | 0.968 | 0.241 | 0.786 | 0.826 |
| `tree_route` | 150 | 0.602 | 0.139 | 0.693 | 0.623 |

Nontrivial 57-case subset, `top_k=5`:

| Method | n | Recall | Precision | MRR | nDCG |
|---|---:|---:|---:|---:|---:|
| `ppr_graph` | 57 | 0.915 | 0.239 | 0.610 | 0.670 |
| `tree_route` | 57 | 0.357 | 0.084 | 0.421 | 0.371 |

Interpretation: PPR substantially improves evidence recovery. The largest gain is recall, which is the expected behavior when graph propagation rescues nearby or sibling evidence missed by a single tree route.

## Local Extractive QA Results

Full 150-case evaluation, local rule-based answerer:

| Method | n | AnswerAcc | OracleSupport | TokenF1 |
|---|---:|---:|---:|---:|
| `ppr_graph` | 150 | 0.093 | 0.513 | 0.010 |
| `tree_route` | 150 | 0.087 | 0.453 | 0.009 |

Interpretation: the local extractive answerer is intentionally weak, so final answer quality is low. The useful signal here is `OracleSupport`, where PPR keeps a clear retrieval advantage.

## GPT QA Results

Full 150-case evaluation, `gpt-4o-mini`, batched OpenAI Responses API:

| Method | n | AnswerAcc | OracleSupport | TokenF1 |
|---|---:|---:|---:|---:|
| `ppr_graph` | 150 | 0.353 | 0.513 | 0.198 |
| `tree_route` | 150 | 0.353 | 0.453 | 0.198 |

By question type:

| Question Type | Method | n | AnswerAcc | OracleSupport | TokenF1 |
|---|---|---:|---:|---:|---:|
| domain-relevant | `ppr_graph` | 50 | 0.320 | 0.720 | 0.270 |
| domain-relevant | `tree_route` | 50 | 0.320 | 0.620 | 0.270 |
| metrics-generated | `ppr_graph` | 50 | 0.220 | 0.140 | 0.000 |
| metrics-generated | `tree_route` | 50 | 0.220 | 0.140 | 0.000 |
| novel-generated | `ppr_graph` | 50 | 0.520 | 0.680 | 0.325 |
| novel-generated | `tree_route` | 50 | 0.520 | 0.600 | 0.325 |

Pairwise difference summary on 150 cases:

- PPR has higher `OracleSupport` on 10 cases.
- Tree route has higher `OracleSupport` on 1 case.
- `AnswerAcc` wins are tied under the current GPT answerer and evaluator.

Interpretation: PPR improves evidence coverage, especially for domain-relevant and novel-generated questions. The gain does not yet translate into higher GPT answer accuracy because the answerer and evaluator are now the bottleneck.

## Why Answer Accuracy Did Not Improve Yet

1. The GPT prompt is conservative and often answers that the retrieved context is insufficient, even when `OracleSupport` is positive.
2. The evaluator is strict for numeric formatting and rounding. For example, values like `101.6%` vs `101.5%`, `$1,615.9 million` vs `$1616.00`, or ratios expressed as percentages can be marked wrong.
3. Metrics-generated questions often require table-level extraction, unit normalization, and calculation. The current evidence-tree benchmark does not include full PDF table structure.
4. Batched GPT prompts reduce request count under low RPM limits, but they also encourage shorter answers and less detailed calculations.

## Main Finding

PageIndex + PPR improves retrieval quality and evidence coverage over PageIndex-style tree routing on FinanceBench-style long-document QA. The strongest evidence is retrieval-only recall/nDCG and GPT `OracleSupport`. Final answer accuracy remains tied because answer synthesis, numerical normalization, and table-aware reasoning are not yet strong enough to fully convert retrieval gains into answer gains.

## Output Artifacts

- Retrieval full 150: `examples/outputs/financebench_retrieval_eval_top5_all150.csv`
- Retrieval nontrivial 57: `examples/outputs/financebench_retrieval_eval_top5.csv`
- Local QA full 150: `examples/outputs/financebench_qa_eval_top5_all150.csv`
- GPT QA full 150: `examples/outputs/financebench_qa_eval_openai_top5_all150.csv`
- GPT QA smoke: `examples/outputs/financebench_qa_eval_openai_smoke.csv`
- Batched GPT QA smoke: `examples/outputs/financebench_qa_eval_openai_batch_smoke.csv`

## Reproducibility

Run tests:

```bash
python -m pytest -q
```

Run retrieval-only benchmark:

```bash
python examples/financebench_retrieval_eval.py \
  --min_doc_evidence 1 \
  --top_k 5 \
  --output_csv examples/outputs/financebench_retrieval_eval_top5_all150.csv
```

Run GPT QA benchmark:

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

## Next Steps

1. Add numeric-tolerant evaluation for percentages, currency units, millions/billions, and rounding.
2. Make GPT output structured JSON with `answer`, `supporting_node_ids`, `calculation`, and `confidence`.
3. Add a calculator step for metrics-generated questions.
4. Run the same comparison on full PDF-derived PageIndex trees instead of annotation-derived evidence trees.
5. Add table-text linking edges to the document graph.
6. Analyze the 10 PPR `OracleSupport` wins as qualitative case studies.
