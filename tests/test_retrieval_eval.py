from pathlib import Path

import pytest

from enterprise_data_intelligence.rag import Chunk, Hit
from enterprise_data_intelligence.retrieval_eval import (
    Case,
    Result,
    calibrate,
    load_cases,
    reciprocal_rank,
    retrieval_metrics,
    retrieve,
    threshold_outcomes,
)

QUESTIONS = Path(__file__).resolve().parents[1] / "data/eval/retrieval_questions.jsonl"


def result(doc_id, ranked, score, split="dev") -> Result:
    return Result(Case("q", [] if doc_id is None else [doc_id], split), ranked, score)


def test_reciprocal_rank() -> None:
    assert reciprocal_rank([7, 3, 9], [7]) == 1.0
    assert reciprocal_rank([7, 3, 9], [9]) == pytest.approx(1 / 3)
    assert reciprocal_rank([7, 3, 9], [5]) == 0.0
    assert reciprocal_rank([7, 3, 9], [9, 3]) == 0.5  # first relevant one counts


def test_retrieval_metrics_ignore_unanswerable_questions() -> None:
    results = [
        result(1, [1, 2], 0.9),  # rank 1
        result(2, [1, 2], 0.8),  # rank 2
        result(3, [1, 2], 0.7),  # missed
        result(None, [1], 0.5),  # unanswerable: not scored here
    ]
    metrics = retrieval_metrics(results, k=3)
    assert metrics["questions"] == 3
    assert metrics["recall@1"] == pytest.approx(1 / 3)
    assert metrics["recall@3"] == pytest.approx(2 / 3)
    assert metrics["mrr"] == pytest.approx((1 + 0.5 + 0) / 3)


def test_threshold_trades_answers_against_refusals() -> None:
    results = [result(1, [1], 0.9), result(1, [1], 0.65), result(None, [1], 0.6)]
    low = threshold_outcomes(results, 0.5)
    high = threshold_outcomes(results, 0.7)
    assert (low["answer_rate"], low["refusal_rate"]) == (1.0, 0.0)
    assert (high["answer_rate"], high["refusal_rate"]) == (0.5, 1.0)


def test_calibrate_picks_middle_of_the_separating_range() -> None:
    results = [result(1, [1], 0.70), result(1, [1], 0.75), result(None, [1], 0.50)]
    # every threshold in (0.50, 0.70] separates perfectly; the median is chosen
    assert calibrate(results) == 0.6


def test_retrieve_deduplicates_chunks_of_the_same_document() -> None:
    class FakeIndex:
        def search(self, query, k=3, departments=None):
            chunk = lambda doc_id: Chunk(doc_id, "t", "HR", "x")  # noqa: E731
            return [Hit(chunk(4), 0.9), Hit(chunk(4), 0.8), Hit(chunk(2), 0.7)]

    [r] = retrieve(FakeIndex(), [Case("q", [2], "dev")])
    assert (r.ranked_ids, r.top_score) == ([4, 2], 0.9)


def test_question_set_is_balanced_and_labelled() -> None:
    cases = load_cases(QUESTIONS)
    assert len(cases) == 68
    assert {c.split for c in cases} == {"dev", "test"}
    every_doc = {101, 102, 103, 104, 107, 108, 110, 201, 202, 203}
    for split in ("dev", "test"):
        part = [c for c in cases if c.split == split]
        assert any(not c.answerable for c in part)  # refusals are tested in both
        assert {i for c in part for i in c.doc_ids} == every_doc
