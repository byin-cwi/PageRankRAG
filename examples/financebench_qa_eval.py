"""End-to-end FinanceBench QA evaluation with optional GPT answer generation.

This script runs:

retrieval -> context construction -> answer generation -> grading

By default the answerer is a small local extractive baseline so the script can
run without API keys. Pass `--generator openai` to use the OpenAI Responses API.
The reported `oracle_support` metric is the retrieval-to-QA upper bound: whether
the retrieved context contains the gold answer string or numeric value.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

EXAMPLES_DIR = Path(__file__).resolve().parent
if str(EXAMPLES_DIR) not in sys.path:
    sys.path.insert(0, str(EXAMPLES_DIR))

from financebench_retrieval_eval import (
    DEFAULT_DATA,
    build_doc_scoped_cases,
    load_jsonl,
    pageindex_style_evidence_route,
    ppr_evidence_retrieval,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run end-to-end FinanceBench QA with optional GPT answer generation.")
    parser.add_argument("--financebench_jsonl", default=str(DEFAULT_DATA))
    parser.add_argument("--top_k", type=int, default=5)
    parser.add_argument("--min_doc_evidence", type=int, default=4)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--output_csv", default="examples/outputs/financebench_qa_eval_top5.csv")
    parser.add_argument("--generator", choices=("extractive", "openai"), default="extractive")
    parser.add_argument("--model", default="gpt-4o-mini")
    parser.add_argument("--max_output_tokens", type=int, default=256)
    parser.add_argument("--api_sleep", type=float, default=0.0)
    parser.add_argument("--openai_batch_size", type=int, default=6)
    parser.add_argument("--max_context_chars", type=int, default=12000)
    args = parser.parse_args()

    if args.generator == "openai" and not os.environ.get("OPENAI_API_KEY"):
        raise RuntimeError("Set OPENAI_API_KEY before running with --generator openai.")

    rows = load_jsonl(Path(args.financebench_jsonl))
    cases = build_doc_scoped_cases(rows, min_doc_evidence=args.min_doc_evidence)
    if args.limit:
        cases = cases[: args.limit]

    print(
        f"Running FinanceBench QA: cases={len(cases)} top_k={args.top_k} "
        f"min_doc_evidence={args.min_doc_evidence} generator={args.generator}"
    )
    print("method, answer_match, oracle_support, token_f1, generated_answer, gold_answer, financebench_id")

    if args.generator == "openai" and args.openai_batch_size > 1:
        result_rows = run_openai_batched(cases, args)
    else:
        result_rows = run_rowwise(cases, args)

    print_summary(result_rows)
    write_csv(Path(args.output_csv), result_rows)
    print(f"\nWrote CSV: {args.output_csv}")


def run_rowwise(cases: list[Any], args: argparse.Namespace) -> list[dict[str, Any]]:
    result_rows: list[dict[str, Any]] = []
    for case in cases:
        for task in tasks_for_case(case, args):
            generated_answer = generate_answer(task["question"], task["context"], args)
            if args.api_sleep > 0:
                time.sleep(args.api_sleep)
            row = make_result_row(task, generated_answer, args)
            result_rows.append(row)
            print_result_row(row)
    return result_rows


def run_openai_batched(cases: list[Any], args: argparse.Namespace) -> list[dict[str, Any]]:
    result_rows: list[dict[str, Any]] = []
    tasks: list[dict[str, Any]] = []
    for case in cases:
        tasks.extend(tasks_for_case(case, args))

    output_path = Path(args.output_csv)
    batch_size = max(1, args.openai_batch_size)
    for start in range(0, len(tasks), batch_size):
        batch = tasks[start : start + batch_size]
        answers = generate_openai_answers_batch(
            batch,
            model=args.model,
            max_output_tokens=max(512, min(4096, args.max_output_tokens * len(batch))),
        )
        for task in batch:
            generated_answer = answers.get(task["task_id"], "")
            row = make_result_row(task, generated_answer, args)
            result_rows.append(row)
            print_result_row(row)
        write_csv(output_path, result_rows)
        if args.api_sleep > 0:
            time.sleep(args.api_sleep)
    return result_rows


def tasks_for_case(case: Any, args: argparse.Namespace) -> list[dict[str, Any]]:
    question = str(case.row.get("question") or "")
    methods = {
        "tree_route": pageindex_style_evidence_route(case.tree, question, top_k=args.top_k),
        "ppr_graph": ppr_evidence_retrieval(case.tree, question, top_k=args.top_k),
    }
    tasks: list[dict[str, Any]] = []
    for method, node_ids in methods.items():
        context = context_for_nodes(case.tree, node_ids)[: args.max_context_chars]
        task_id = f"{case.row.get('financebench_id')}::{method}"
        tasks.append(
            {
                "task_id": task_id,
                "case": case,
                "method": method,
                "node_ids": node_ids,
                "question": question,
                "gold_answer": str(case.row.get("answer") or ""),
                "context": context,
            }
        )
    return tasks


def make_result_row(task: dict[str, Any], generated_answer: str, args: argparse.Namespace) -> dict[str, Any]:
    case = task["case"]
    gold_answer = task["gold_answer"]
    context = task["context"]
    answer_match = relaxed_answer_match(generated_answer, gold_answer)
    oracle_support = relaxed_answer_match(context, gold_answer)
    token_f1 = answer_token_f1(generated_answer, gold_answer)
    return {
        "financebench_id": case.row.get("financebench_id"),
        "doc_name": case.row.get("doc_name"),
        "company": case.row.get("company"),
        "question_type": case.row.get("question_type"),
        "question_reasoning": case.row.get("question_reasoning"),
        "method": task["method"],
        "top_k": args.top_k,
        "retrieved_nodes": " ".join(task["node_ids"]),
        "answer_match": int(answer_match),
        "oracle_support": int(oracle_support),
        "token_f1": token_f1,
        "generated_answer": generated_answer,
        "gold_answer": gold_answer,
        "question": task["question"],
    }


def print_result_row(row: dict[str, Any]) -> None:
    print(
        f"{row['method']}, {int(row['answer_match'])}, {int(row['oracle_support'])}, "
        f"{float(row['token_f1']):.3f}, {str(row['generated_answer'])[:100]!r}, "
        f"{str(row['gold_answer'])[:100]!r}, {row['financebench_id']}"
    )


def context_for_nodes(tree: dict[str, Any], node_ids: list[str]) -> str:
    nodes = flatten_nodes(tree)
    chunks: list[str] = []
    for node_id in node_ids:
        node = nodes.get(node_id)
        if not node:
            continue
        location = ""
        if node.get("start_index") is not None:
            location = f" page={node.get('start_index')}"
        chunks.append(
            f"[{node_id}{location}]\n"
            f"{node.get('title') or ''}\n"
            f"{node.get('summary') or ''}\n"
            f"{node.get('text') or node.get('content') or ''}"
        )
    return "\n\n---\n\n".join(chunks)


def flatten_nodes(tree: dict[str, Any]) -> dict[str, dict[str, Any]]:
    nodes: dict[str, dict[str, Any]] = {}

    def walk(value: Any) -> None:
        if isinstance(value, dict):
            node_id = value.get("node_id") or value.get("id")
            if node_id:
                nodes[str(node_id)] = value
            for child in list(value.get("nodes") or []) + list(value.get("children") or []):
                walk(child)
        elif isinstance(value, list):
            for item in value:
                walk(item)

    walk(tree)
    return nodes


def generate_extractive_answer(question: str, context: str) -> str:
    """Small no-LLM answerer for local pipeline validation."""
    if not context.strip():
        return "I could not find enough evidence in the retrieved context."

    if is_boolean_question(question):
        return boolean_answer(context)

    numeric = choose_numeric_answer(question, context)
    if numeric:
        return numeric

    sentence = choose_sentence_answer(question, context)
    return sentence[:500] if sentence else context[:500]


def generate_answer(question: str, context: str, args: argparse.Namespace) -> str:
    if args.generator == "openai":
        return generate_openai_answer(
            question=question,
            context=context,
            model=args.model,
            max_output_tokens=args.max_output_tokens,
        )
    return generate_extractive_answer(question, context)


def generate_openai_answer(
    question: str,
    context: str,
    model: str,
    max_output_tokens: int = 256,
) -> str:
    """Generate an answer from retrieved evidence using the OpenAI Responses API."""
    payload = {
        "model": model,
        "instructions": openai_single_instructions(),
        "input": (
            f"Question:\n{question}\n\n"
            f"Retrieved context:\n{context[:24000]}\n\n"
            "Answer:"
        ),
        "max_output_tokens": max_output_tokens,
    }
    return extract_openai_output_text(post_openai_response(payload))


def generate_openai_answers_batch(
    tasks: list[dict[str, Any]],
    model: str,
    max_output_tokens: int,
) -> dict[str, str]:
    """Answer several retrieved-context QA tasks in one API request to respect low RPM limits."""
    payload_tasks = [
        {
            "id": task["task_id"],
            "question": task["question"],
            "context": task["context"],
        }
        for task in tasks
    ]
    payload = {
        "model": model,
        "instructions": (
            openai_single_instructions()
            + " Return only a valid JSON array. Each item must have keys id and answer. "
            + "Use exactly the ids from the input. Do not include Markdown fences."
        ),
        "input": json.dumps(payload_tasks, ensure_ascii=False),
        "max_output_tokens": max_output_tokens,
    }
    text = extract_openai_output_text(post_openai_response(payload))
    parsed = parse_json_array(text)
    answers: dict[str, str] = {}
    for item in parsed:
        if isinstance(item, dict) and "id" in item and "answer" in item:
            answers[str(item["id"])] = str(item["answer"])
    return answers


def openai_single_instructions() -> str:
    return (
        "You are a precise financial QA assistant. Answer only from the provided context. "
        "If the context does not contain enough evidence, say that the retrieved context "
        "does not provide enough evidence. Keep the answer concise and include the key "
        "number or reason when available."
    )


def post_openai_response(
    payload: dict[str, Any],
    timeout: int = 90,
    max_retries: int = 6,
) -> dict[str, Any]:
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("Set OPENAI_API_KEY before running with --generator openai.")

    for attempt in range(max_retries):
        request = urllib.request.Request(
            "https://api.openai.com/v1/responses",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            if exc.code not in {429, 500, 502, 503, 504} or attempt == max_retries - 1:
                raise RuntimeError(f"OpenAI API request failed with HTTP {exc.code}: {detail}") from exc
            time.sleep(openai_retry_sleep(exc, attempt))
        except urllib.error.URLError as exc:
            if attempt == max_retries - 1:
                raise RuntimeError(f"OpenAI API request failed: {exc}") from exc
            time.sleep(2**attempt)

    raise RuntimeError("OpenAI API request failed after retries.")


def openai_retry_sleep(exc: urllib.error.HTTPError, attempt: int) -> float:
    retry_after = exc.headers.get("Retry-After")
    if retry_after:
        try:
            return float(retry_after)
        except ValueError:
            pass
    if exc.code == 429:
        return min(60.0, 20.0 * (attempt + 1))
    return float(2**attempt)


def parse_json_array(text: str) -> list[Any]:
    clean = text.strip()
    if clean.startswith("```"):
        clean = re.sub(r"^```(?:json)?\s*", "", clean)
        clean = re.sub(r"\s*```$", "", clean)
    try:
        value = json.loads(clean)
    except json.JSONDecodeError:
        start = clean.find("[")
        end = clean.rfind("]")
        if start == -1 or end == -1 or end <= start:
            raise
        value = json.loads(clean[start : end + 1])
    if not isinstance(value, list):
        raise ValueError("OpenAI batch answer response was not a JSON array.")
    return value


def extract_openai_output_text(data: dict[str, Any]) -> str:
    """Extract text from common Responses API response shapes."""
    if isinstance(data.get("output_text"), str):
        return data["output_text"].strip()

    pieces: list[str] = []

    def walk(value: Any) -> None:
        if isinstance(value, dict):
            if value.get("type") in {"output_text", "text"} and isinstance(value.get("text"), str):
                pieces.append(value["text"])
            for child in value.values():
                walk(child)
        elif isinstance(value, list):
            for item in value:
                walk(item)

    walk(data.get("output", data))
    return "\n".join(piece.strip() for piece in pieces if piece.strip()).strip()


def is_boolean_question(question: str) -> bool:
    first = re.findall(r"[A-Za-z]+", question.lower())
    return bool(first and first[0] in {"are", "did", "does", "has", "is", "was", "were"})


def boolean_answer(context: str) -> str:
    lowered = context.lower()
    negative_patterns = (
        " no ",
        " not ",
        "none",
        "without",
        "did not",
        "does not",
        "was not",
        "were not",
        "no material",
    )
    if any(pattern in f" {lowered} " for pattern in negative_patterns):
        return "No."
    return "Yes."


def choose_numeric_answer(question: str, context: str) -> str | None:
    number_pattern = re.compile(
        r"(?<![A-Za-z0-9])(?:\$\s*)?\(?-?\d[\d,]*(?:\.\d+)?\)?\s*(?:%|percent|million|billion|thousand)?",
        re.I,
    )
    candidates = []
    question_terms = set(content_tokens(question))
    for match in number_pattern.finditer(context):
        value = match.group(0).strip()
        if is_year_like(value):
            continue
        window = context[max(0, match.start() - 120) : min(len(context), match.end() + 120)]
        score = len(question_terms & set(content_tokens(window)))
        if "%" in question and "%" in value:
            score += 2
        if any(word in question.lower() for word in ("million", "billions", "billion", "usd", "$")) and (
            "$" in value or re.search(r"million|billion|thousand", value, re.I)
        ):
            score += 2
        candidates.append((score, -match.start(), value))
    if not candidates:
        return None
    candidates.sort(reverse=True)
    return clean_numeric_text(candidates[0][2])


def choose_sentence_answer(question: str, context: str) -> str:
    question_terms = set(content_tokens(question))
    sentences = re.split(r"(?<=[.!?])\s+|\n{2,}", context)
    scored: list[tuple[int, int, str]] = []
    for index, sentence in enumerate(sentences):
        clean = " ".join(sentence.split())
        if len(clean) < 20:
            continue
        score = len(question_terms & set(content_tokens(clean)))
        scored.append((score, -index, clean))
    if not scored:
        return " ".join(context.split())[:500]
    scored.sort(reverse=True)
    return scored[0][2]


def relaxed_answer_match(candidate: str, gold: str) -> bool:
    if not gold.strip():
        return False
    candidate_norm = normalize_text(candidate)
    gold_norm = normalize_text(gold)
    if gold_norm and gold_norm in candidate_norm:
        return True
    if candidate_norm and candidate_norm in gold_norm and len(candidate_norm) > 2:
        return True

    gold_numbers = normalized_numbers(gold)
    if gold_numbers:
        candidate_numbers = normalized_numbers(candidate)
        return bool(set(gold_numbers) & set(candidate_numbers))

    return answer_token_f1(candidate, gold) >= 0.75


def answer_token_f1(candidate: str, gold: str) -> float:
    candidate_tokens = content_tokens(candidate)
    gold_tokens = content_tokens(gold)
    if not candidate_tokens or not gold_tokens:
        return 0.0
    gold_counts: dict[str, int] = {}
    for token in gold_tokens:
        gold_counts[token] = gold_counts.get(token, 0) + 1
    overlap = 0
    for token in candidate_tokens:
        if gold_counts.get(token, 0) > 0:
            overlap += 1
            gold_counts[token] -= 1
    if overlap == 0:
        return 0.0
    precision = overlap / len(candidate_tokens)
    recall = overlap / len(gold_tokens)
    return 2 * precision * recall / (precision + recall)


def normalized_numbers(text: str) -> list[str]:
    values: list[str] = []
    for raw in re.findall(r"-?\d[\d,]*(?:\.\d+)?", text):
        cleaned = raw.replace(",", "")
        try:
            number = float(cleaned)
        except ValueError:
            continue
        values.append(f"{number:.4f}".rstrip("0").rstrip("."))
    return values


def normalize_text(text: str) -> str:
    return " ".join(content_tokens(text))


def content_tokens(text: str) -> list[str]:
    stopwords = {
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
        "was",
        "were",
        "with",
    }
    return [token for token in re.findall(r"[A-Za-z0-9.%-]+", text.lower()) if token not in stopwords]


def is_year_like(value: str) -> bool:
    cleaned = re.sub(r"[^0-9]", "", value)
    return len(cleaned) == 4 and 1900 <= int(cleaned) <= 2035


def clean_numeric_text(value: str) -> str:
    return " ".join(value.replace("(", "-").replace(")", "").split())


def print_summary(rows: list[dict[str, Any]]) -> None:
    print("\nAggregate by method")
    for method in sorted({row["method"] for row in rows}):
        subset = [row for row in rows if row["method"] == method]
        print_summary_line(method, subset)

    print("\nAggregate by question_type and method")
    for question_type in sorted({str(row["question_type"]) for row in rows}):
        for method in ("tree_route", "ppr_graph"):
            subset = [
                row
                for row in rows
                if str(row["question_type"]) == question_type and row["method"] == method
            ]
            if subset:
                print_summary_line(f"{question_type}/{method}", subset)


def print_summary_line(label: str, rows: list[dict[str, Any]]) -> None:
    print(
        f"{label:<34} n={len(rows):>3} "
        f"AnswerAcc={average(rows, 'answer_match'):.3f} "
        f"OracleSupport={average(rows, 'oracle_support'):.3f} "
        f"TokenF1={average(rows, 'token_f1'):.3f}"
    )


def average(rows: list[dict[str, Any]], key: str) -> float:
    values = [float(row[key]) for row in rows]
    return sum(values) / len(values) if values else 0.0


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
