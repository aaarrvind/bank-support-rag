"""Evaluate the RAG pipeline.

Two layers, so you can tell *where* a failure comes from:

1. Retrieval (free, no LLM): did the right article show up in the top-k?
   - hit@k : fraction of answerable questions where a relevant doc is in the top k
   - MRR   : mean reciprocal rank of the first relevant doc

2. Generation (uses Claude, costs a little): is the answer right and grounded?
   An LLM judge sees the question, the reference answer, the retrieved sources
   and the assistant's answer, and returns a structured verdict.
   - answer_accuracy     : answerable questions judged correct
   - hallucination_rate  : answers containing a claim not supported by the sources
   - abstention_accuracy : unanswerable questions where the bot correctly said "I don't know"
   - citation_validity   : answers whose citations all point at retrieved docs

Usage:
    python -m eval.run_eval                 # retrieval only
    python -m eval.run_eval --with-llm      # full eval
    python -m eval.run_eval --with-llm --limit 5
"""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

from pydantic import BaseModel, Field

from app.config import get_settings
from app.generator import Generator, format_sources
from app.store import VectorStore

EVAL_DIR = Path(__file__).resolve().parent
QUESTIONS = EVAL_DIR / "questions.jsonl"

JUDGE_PROMPT = """You are grading a bank customer-support assistant.

<question>{question}</question>
<answerable>{answerable}</answerable>
<reference_answer>{reference}</reference_answer>
{sources}
<assistant_answer>{answer}</assistant_answer>

Grade the assistant answer:
- correct: for answerable questions, does it convey the key facts of the reference answer without
  contradicting it? Minor extra detail is fine. For unanswerable questions, set correct = abstained.
- abstained: did the assistant say it doesn't have the information / refer the user to support
  instead of answering?
- unsupported_claims: list every factual claim in the assistant answer that is NOT supported by the
  sources above (use the sources, not the reference answer, for this check). Empty list if none.
- grounded: true if unsupported_claims is empty.
Be strict about numbers, fees, limits and time periods."""


class Verdict(BaseModel):
    reasoning: str = Field(description="One or two sentences explaining the grade.")
    correct: bool
    abstained: bool
    grounded: bool
    unsupported_claims: list[str]


def load_questions(limit: int | None = None) -> list[dict]:
    rows = [json.loads(line) for line in QUESTIONS.read_text().splitlines() if line.strip()]
    return rows[:limit] if limit else rows


def judge(client, model: str, q: dict, answer: str, sources_xml: str) -> Verdict:
    prompt = JUDGE_PROMPT.format(
        question=q["question"],
        answerable=q["answerable"],
        reference=q["expected_answer"] or "(none: the help centre does not cover this)",
        sources=sources_xml,
        answer=answer,
    )
    resp = client.beta.messages.parse(
        model=model,
        max_tokens=16000,
        messages=[{"role": "user", "content": prompt}],
        output_format=Verdict,
        output_config={"effort": "medium"},
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",
    )
    if resp.stop_reason == "refusal" or resp.parsed_output is None:
        raise RuntimeError(f"Judge returned no verdict for {q['id']} (stop_reason={resp.stop_reason})")
    return resp.parsed_output


def run(with_llm: bool, limit: int | None, k: int | None) -> dict:
    settings = get_settings()
    k = k or settings.top_k
    store = VectorStore(settings)
    if store.count() == 0:
        raise SystemExit("Index is empty. Run `python -m app.ingest --reset` first.")
    questions = load_questions(limit)
    gen = Generator(settings) if with_llm else None

    rows, by_cat = [], defaultdict(list)
    for q in questions:
        hits = store.search(q["question"], k)
        ranked_docs = [h.doc_id for h in hits]
        rank = next((i + 1 for i, d in enumerate(ranked_docs) if d in q["relevant_docs"]), None)
        row = {"id": q["id"], "category": q["category"], "answerable": q["answerable"],
               "question": q["question"], "retrieved": ranked_docs, "first_relevant_rank": rank}

        if gen:
            t0 = time.perf_counter()
            ans = gen.answer(q["question"], hits)
            row["latency_ms"] = int((time.perf_counter() - t0) * 1000)
            row["answer"] = ans.text
            row["citations"] = ans.citations
            row["tokens"] = {"in": ans.input_tokens, "out": ans.output_tokens}
            v = judge(gen.client, settings.judge_model, q, ans.text, format_sources(hits))
            row["verdict"] = v.model_dump()
            print(f"{q['id']:>4} correct={v.correct!s:5} grounded={v.grounded!s:5} "
                  f"abstained={v.abstained!s:5} rank={rank}")
        rows.append(row)
        by_cat[q["category"]].append(row)

    answerable = [r for r in rows if r["answerable"]]
    unanswerable = [r for r in rows if not r["answerable"]]
    summary = {
        "k": k,
        "n_questions": len(rows),
        "retrieval": {
            f"hit@{k}": _mean(r["first_relevant_rank"] is not None for r in answerable),
            "mrr": _mean(1 / r["first_relevant_rank"] if r["first_relevant_rank"] else 0
                         for r in answerable),
        },
    }
    if gen:
        answered = [r for r in rows if not r["verdict"]["abstained"]]
        summary["generation"] = {
            "answer_accuracy": _mean(r["verdict"]["correct"] for r in answerable),
            "hallucination_rate": _mean(not r["verdict"]["grounded"] for r in answered),
            "abstention_accuracy": _mean(r["verdict"]["abstained"] for r in unanswerable),
            "citation_rate": _mean(bool(r["citations"]) for r in answered),
            "avg_latency_ms": int(_mean(r["latency_ms"] for r in rows)),
            "avg_output_tokens": int(_mean(r["tokens"]["out"] for r in rows)),
        }
        summary["accuracy_by_category"] = {
            cat: _mean(r["verdict"]["correct"] for r in rs) for cat, rs in sorted(by_cat.items())
        }
    summary["settings"] = {
        "llm_model": settings.llm_model if gen else None,
        "judge_model": settings.judge_model if gen else None,
        "embedding": f"{settings.embedding_backend}:{settings.embedding_model}",
        "chunk_max_chars": settings.chunk_max_chars,
        "chunk_overlap": settings.chunk_overlap,
    }

    out = EVAL_DIR / "results" / f"{datetime.now():%Y%m%d-%H%M%S}.json"
    out.write_text(json.dumps({"summary": summary, "rows": rows}, indent=2, ensure_ascii=False))
    print(json.dumps(summary, indent=2))
    print(f"\nFull results: {out.relative_to(EVAL_DIR.parent)}")
    return summary


def _mean(values) -> float:
    values = list(values)
    return round(sum(values) / len(values), 3) if values else 0.0


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--with-llm", action="store_true", help="also generate + judge answers (uses Claude)")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--k", type=int, default=None)
    a = p.parse_args()
    run(a.with_llm, a.limit, a.k)
