"""Evaluate retrieval (Hit@5, MRR@5) and generation (faithfulness, correctness via LLM judge).

Usage:
    python evaluate.py                              # hybrid + reranker, full eval
    python evaluate.py --mode bm25 --no-reranker    # a baseline configuration
    python evaluate.py --retrieval-only             # Hit@5/MRR only: no LLM calls, free

Input  eval/questions.jsonl, one object per line:
    {"question": "...", "reference_answer": "...", "source": "file.pdf", "page": 12}
    ("page" is optional; without it any chunk from the right file counts as a hit.)
Output results/<config>.csv (per question) and a row appended to results/summary.csv.
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import re
import statistics
import time
from pathlib import Path
from typing import Any

from config import ROOT_DIR
from prompts import (
    CORRECTNESS_PROMPT,
    FAITHFULNESS_PROMPT,
    JUDGE_SYSTEM_PROMPT,
    format_context,
)
from rag import RAGPipeline, RetrievedChunk

logger = logging.getLogger("evaluate")


def load_questions(path: Path) -> list[dict[str, Any]]:
    """Read a JSONL file, skipping blank lines and lines starting with //."""
    items = []
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = line.strip()
        if not line or line.startswith("//"):
            continue
        item = json.loads(line)
        missing = {"question", "reference_answer", "source"} - item.keys()
        if missing:
            raise ValueError(f"{path}:{n} missing fields {missing}")
        items.append(item)
    return items


def is_relevant(chunk: RetrievedChunk, gold_source: str, gold_page: int | None) -> bool:
    """A chunk is relevant if it comes from the gold file (and gold page, when given)."""
    same_file = Path(chunk.source).name.lower() == Path(gold_source).name.lower()
    return same_file and (gold_page is None or chunk.page == int(gold_page))


def retrieval_metrics(
    chunks: list[RetrievedChunk], gold_source: str, gold_page: int | None, k: int = 5
) -> tuple[int, float]:
    """Return (hit@k, reciprocal rank@k).

    Hit@k asks "was the evidence in front of the LLM at all?"; MRR also rewards ranking it first.
    """
    for rank, chunk in enumerate(chunks[:k], start=1):
        if is_relevant(chunk, gold_source, gold_page):
            return 1, 1.0 / rank
    return 0, 0.0


def parse_score(text: str) -> tuple[int | None, str]:
    """Extract ``(score, reason)`` from a judge reply, tolerating extra prose around the JSON."""
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        try:
            data = json.loads(match.group(0))
            score = int(data.get("score"))
            if 1 <= score <= 5:
                return score, str(data.get("reason", ""))
        except (ValueError, TypeError):
            pass
    digit = re.search(r"\b([1-5])\b", text)
    return (int(digit.group(1)), text.strip()) if digit else (None, text.strip())


def judge(pipeline: RAGPipeline, prompt: str) -> tuple[int | None, str]:
    """Ask the judge model for a 1-5 score. Temperature 0 keeps grading repeatable."""
    reply = pipeline.chat(
        [{"role": "system", "content": JUDGE_SYSTEM_PROMPT}, {"role": "user", "content": prompt}],
        model=pipeline.cfg.judge_model,
        max_tokens=800,  # reasoning models spend tokens thinking before the JSON
    )
    return parse_score(reply)


def _mean(values: list[float]) -> float | None:
    return round(statistics.fmean(values), 3) if values else None


def _percentile(values: list[float], pct: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    return round(ordered[min(len(ordered) - 1, int(round(pct * (len(ordered) - 1))))], 1)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate the RAG pipeline.")
    parser.add_argument("--mode", choices=["bm25", "dense", "hybrid"], default="hybrid")
    parser.add_argument("--no-reranker", action="store_true", help="skip cross-encoder reranking")
    parser.add_argument("--retrieval-only", action="store_true", help="no generation or judging")
    parser.add_argument("--questions", type=Path, default=ROOT_DIR / "eval" / "questions.jsonl")
    parser.add_argument("--out-dir", type=Path, default=ROOT_DIR / "results")
    parser.add_argument("--limit", type=int, help="evaluate only the first N questions")
    parser.add_argument("--sleep", type=float, default=0.0, help="pause between questions (rate limits)")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    use_reranker = not args.no_reranker
    config_name = f"{args.mode}{'+rerank' if use_reranker else ''}"
    questions = load_questions(args.questions)[: args.limit]
    pipeline = RAGPipeline(load_reranker=use_reranker)
    k = pipeline.cfg.final_k

    rows: list[dict[str, Any]] = []
    for n, item in enumerate(questions, start=1):
        question, gold_page = item["question"], item.get("page")
        row: dict[str, Any] = {"question": question, "gold_source": item["source"], "gold_page": gold_page}

        if args.retrieval_only:
            t0 = time.perf_counter()
            sources, _ = pipeline.search(question, args.mode, use_reranker)
            row["latency_ms"] = round((time.perf_counter() - t0) * 1000, 1)
        else:
            resp = pipeline.answer(question, mode=args.mode, use_reranker=use_reranker)
            sources = resp.sources
            row["latency_ms"] = round(resp.timings_ms["total_ms"], 1)
            row["answer"] = resp.answer
            faith, faith_reason = judge(
                pipeline, FAITHFULNESS_PROMPT.format(context=format_context(sources), answer=resp.answer)
            )
            correct, correct_reason = judge(
                pipeline,
                CORRECTNESS_PROMPT.format(
                    question=question, reference=item["reference_answer"], answer=resp.answer
                ),
            )
            row.update(
                faithfulness=faith,
                faithfulness_reason=faith_reason,
                correctness=correct,
                correctness_reason=correct_reason,
            )

        hit, rr = retrieval_metrics(sources, item["source"], gold_page, k)
        row.update(hit_at_5=hit, reciprocal_rank=round(rr, 3))
        row["retrieved"] = " | ".join(f"{s.source}:p{s.page}" for s in sources)
        rows.append(row)
        logger.info("[%d/%d] hit=%d rr=%.2f %s", n, len(questions), hit, rr, question[:60])
        if args.sleep:
            time.sleep(args.sleep)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    per_question = args.out_dir / f"{config_name.replace('+', '_')}.csv"
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with per_question.open("w", newline="", encoding="utf-8-sig") as f:  # BOM: Excel shows Hindi
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    def scores(key: str) -> list[float]:
        return [r[key] for r in rows if r.get(key) is not None]

    latencies = scores("latency_ms")
    summary = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M"),
        "config": config_name,
        "n": len(rows),
        "hit_at_5": _mean(scores("hit_at_5")),
        "mrr_at_5": _mean(scores("reciprocal_rank")),
        "faithfulness": _mean(scores("faithfulness")),
        "correctness": _mean(scores("correctness")),
        "p50_latency_ms": _percentile(latencies, 0.5),
        "p95_latency_ms": _percentile(latencies, 0.95),
    }
    summary_path = args.out_dir / "summary.csv"
    write_header = not summary_path.exists()
    with summary_path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary))
        if write_header:
            writer.writeheader()
        writer.writerow(summary)

    fmt = lambda v: "–" if v is None else str(v)  # noqa: E731
    print(f"\nSaved {per_question} and {summary_path}\n")
    print("| Config | Hit@5 | MRR@5 | Faithfulness | Correctness | p50 latency (ms) |")
    print("|---|---|---|---|---|---|")
    print(
        f"| {config_name} | {fmt(summary['hit_at_5'])} | {fmt(summary['mrr_at_5'])} | "
        f"{fmt(summary['faithfulness'])} | {fmt(summary['correctness'])} | "
        f"{fmt(summary['p50_latency_ms'])} |"
    )


if __name__ == "__main__":
    main()
