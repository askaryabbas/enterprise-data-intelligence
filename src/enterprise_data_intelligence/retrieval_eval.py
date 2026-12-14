"""Retrieval evaluation: recall@k, MRR and refusal-threshold calibration.

Retrieval is measured separately from generation: if the right document is not
retrieved, no prompt can produce a grounded answer.
"""

import argparse
import json
import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from enterprise_data_intelligence.config import DATA_DIR
from enterprise_data_intelligence.llm import OllamaClient
from enterprise_data_intelligence.rag import (
    MIN_SCORE,
    Retriever,
    load_corpus,
)
from enterprise_data_intelligence.vector_store import open_index

EVAL_PATH = DATA_DIR / "eval" / "retrieval_questions.jsonl"
K = 3


@dataclass(frozen=True)
class Case:
    question: str
    doc_ids: list[int]  # every document that answers it; [] = unanswerable
    split: Literal["dev", "test"]

    @property
    def answerable(self) -> bool:
        return bool(self.doc_ids)


@dataclass(frozen=True)
class Result:
    case: Case
    ranked_ids: list[int]  # document ids, best first, duplicates removed
    top_score: float


def load_cases(path: Path = EVAL_PATH) -> list[Case]:
    lines = path.read_text().splitlines()
    return [Case(**json.loads(line)) for line in lines if line.strip()]


def reciprocal_rank(ranked_ids: list[int], relevant: list[int]) -> float:
    """1/position of the first relevant document; 0 when none was retrieved."""
    for position, doc_id in enumerate(ranked_ids, start=1):
        if doc_id in relevant:
            return 1 / position
    return 0.0


def retrieve(index: Retriever, cases: list[Case], k: int = K) -> list[Result]:
    results = []
    for case in cases:
        hits = index.search(case.question, k)
        ranked = list(dict.fromkeys(hit.chunk.doc_id for hit in hits))
        results.append(Result(case, ranked, hits[0].score if hits else 0.0))
    return results


def retrieval_metrics(results: list[Result], k: int = K) -> dict[str, float]:
    answerable = [r for r in results if r.case.answerable]
    if not answerable:
        raise ValueError("no answerable questions to score")
    ranks = [reciprocal_rank(r.ranked_ids, r.case.doc_ids) for r in answerable]
    return {
        "questions": len(answerable),
        "recall@1": sum(rr == 1.0 for rr in ranks) / len(ranks),
        f"recall@{k}": sum(rr > 0 for rr in ranks) / len(ranks),
        "mrr": statistics.mean(ranks),
    }


def threshold_outcomes(results: list[Result], threshold: float) -> dict[str, float]:
    """Answer when top_score >= threshold, refuse otherwise."""
    answerable = [r for r in results if r.case.answerable]
    unanswerable = [r for r in results if not r.case.answerable]
    if not answerable or not unanswerable:
        raise ValueError("need both answerable and unanswerable questions")
    answered = sum(r.top_score >= threshold for r in answerable) / len(answerable)
    refused = sum(r.top_score < threshold for r in unanswerable) / len(unanswerable)
    return {
        "threshold": threshold,
        "answer_rate": answered,  # answerable questions we did not wrongly refuse
        "refusal_rate": refused,  # unanswerable questions we correctly refused
        "balanced_accuracy": (answered + refused) / 2,
    }


def best_thresholds(
    results: list[Result], low: float = 0.4, high: float = 0.8
) -> list[float]:
    """Every grid threshold that reaches the best balanced accuracy."""
    grid = [round(low + step / 100, 2) for step in range(int((high - low) * 100) + 1)]
    scored = [(threshold_outcomes(results, t)["balanced_accuracy"], t) for t in grid]
    best = max(score for score, _ in scored)
    return [t for score, t in scored if score == best]


def calibrate(results: list[Result]) -> float:
    """Median of the tied best thresholds: the most margin on both sides."""
    return statistics.median_low(best_thresholds(results))


def report(results: list[Result], threshold: float) -> str:
    """Markdown report: metrics per split, thresholds, and every retrieval miss."""
    lines = [
        "| Split | Questions | Recall@1 | Recall@3 | MRR |",
        "|---|---|---|---|---|",
    ]
    for split in ("dev", "test"):
        m = retrieval_metrics([r for r in results if r.case.split == split])
        lines.append(
            f"| {split} | {m['questions']} | {m['recall@1']:.2f} | "
            f"{m[f'recall@{K}']:.2f} | {m['mrr']:.2f} |"
        )
    lines += [
        "",
        "| Threshold | Split | Answer rate | Refusal rate | Balanced accuracy |",
        "|---|---|---|---|---|",
    ]
    for label, t in (("current", MIN_SCORE), ("calibrated on dev", threshold)):
        for split in ("dev", "test"):
            o = threshold_outcomes([r for r in results if r.case.split == split], t)
            lines.append(
                f"| {t:.2f} ({label}) | {split} | {o['answer_rate']:.2f} | "
                f"{o['refusal_rate']:.2f} | {o['balanced_accuracy']:.2f} |"
            )
    tied = best_thresholds([r for r in results if r.case.split == "dev"])
    lines += ["", f"Best thresholds on dev: {tied[0]:.2f}-{tied[-1]:.2f}", ""]
    lines += [
        f"Errors at threshold {threshold:.2f} (top score, expected, retrieved):",
        "",
    ]
    for r in sorted(results, key=lambda r: r.top_score, reverse=True):
        answerable = r.case.answerable
        top = r.ranked_ids[0] if r.ranked_ids else None
        if answerable and top not in r.case.doc_ids:
            kind = "wrong top document"
        elif answerable and r.top_score < threshold:
            kind = "wrongly refused"
        elif not answerable and r.top_score >= threshold:
            kind = "wrongly answered"
        else:
            continue
        lines.append(
            f"- {kind}: {r.top_score:.3f} [{r.case.split}] {r.case.question} "
            f"(expected {r.case.doc_ids or 'refusal'}, got {r.ranked_ids})"
        )
    return "\n".join(lines)


def compare_modes(index, cases: list[Case]) -> str:
    """Retrieval metrics for each search mode on the same questions."""
    lines = [
        "| Mode | Split | Recall@1 | Recall@3 | MRR |",
        "|---|---|---|---|---|",
    ]
    for mode in ("vector", "keyword", "hybrid"):
        index.mode = mode
        results = retrieve(index, cases)
        for split in ("dev", "test"):
            m = retrieval_metrics([r for r in results if r.case.split == split])
            lines.append(
                f"| {mode} | {split} | {m['recall@1']:.2f} | "
                f"{m[f'recall@{K}']:.2f} | {m['mrr']:.2f} |"
            )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate retrieval quality")
    parser.add_argument("--backend", choices=["pgvector", "memory"], default="pgvector")
    parser.add_argument(
        "--compare", action="store_true", help="vector vs keyword vs hybrid (pgvector)"
    )
    args = parser.parse_args()
    if args.compare and args.backend != "pgvector":
        parser.error("--compare needs the pgvector backend")
    cases = load_cases()
    documents, chunks = load_corpus()
    with (
        OllamaClient() as client,
        open_index(client, chunks, args.backend) as index,
    ):
        if args.compare:
            print(compare_modes(index, cases))
            return
        results = retrieve(index, cases)
    threshold = calibrate([r for r in results if r.case.split == "dev"])
    mode = getattr(index, "mode", "vector")
    print(
        f"{len(cases)} questions, {len(documents)} documents, "
        f"backend={args.backend}, mode={mode}"
    )
    print(report(results, threshold))


if __name__ == "__main__":
    main()
