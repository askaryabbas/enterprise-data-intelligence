"""End-to-end answers on the 68 labelled retrieval questions (dev/test).

edi-eval has 15 hand-picked cases; tuning a prompt until they pass can overfit them.
This runs the full RAG pipeline on questions that were written for retrieval and never
used to choose a prompt: an answerable question passes when the answer is accepted and
cites a relevant document, an unanswerable one when it is refused."""

import argparse
import time
from collections import defaultdict
from dataclasses import dataclass

from enterprise_data_intelligence.llm import OllamaClient
from enterprise_data_intelligence.rag import RagAnswer, Retriever, answer, load_corpus
from enterprise_data_intelligence.retrieval_eval import Case, load_cases
from enterprise_data_intelligence.vector_store import open_index


@dataclass(frozen=True)
class Outcome:
    case: Case
    result: RagAnswer

    @property
    def ok(self) -> bool:
        if not self.case.answerable:
            return not self.result.sufficient
        cited = set(self.result.source_ids) & set(self.case.doc_ids)
        return self.result.sufficient and bool(cited)


def run(index: Retriever, cases: list[Case]) -> list[Outcome]:
    return [Outcome(case, answer(index, case.question)[0]) for case in cases]


def summarize(outcomes: list[Outcome]) -> dict[str, dict[str, tuple[int, int]]]:
    """{split: {"answered": (ok, total), "refused": (ok, total)}}."""
    counts: dict[str, dict[str, list[int]]] = defaultdict(
        lambda: {"answered": [0, 0], "refused": [0, 0]}
    )
    for outcome in outcomes:
        kind = "answered" if outcome.case.answerable else "refused"
        counts[outcome.case.split][kind][0] += outcome.ok
        counts[outcome.case.split][kind][1] += 1
    return {
        split: {kind: (ok, total) for kind, (ok, total) in kinds.items()}
        for split, kinds in sorted(counts.items())
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="End-to-end answers, 68 questions")
    parser.add_argument("--backend", choices=["pgvector", "memory"], default="pgvector")
    args = parser.parse_args()
    started = time.perf_counter()
    _, chunks = load_corpus()
    try:
        with (
            OllamaClient() as client,
            open_index(client, chunks, args.backend) as index,
        ):
            print(f"model={client.model}")
            outcomes = run(index, load_cases())
    except RuntimeError as error:
        print(f"error: {error}")
        return 1
    for split, kinds in summarize(outcomes).items():
        (a, na), (r, nr) = kinds["answered"], kinds["refused"]
        print(f"  {split}: answered {a}/{na} | refused {r}/{nr}")
    for outcome in outcomes:
        if not outcome.ok:
            print(f"  [FAIL] {outcome.case.split}: {outcome.case.question}")
            print(f"         {outcome.result.answer[:120]}")
    print(f"{time.perf_counter() - started:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
