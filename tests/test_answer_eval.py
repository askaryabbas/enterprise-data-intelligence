from enterprise_data_intelligence.answer_eval import Outcome, summarize
from enterprise_data_intelligence.rag import INSUFFICIENT, RagAnswer
from enterprise_data_intelligence.retrieval_eval import Case

REFUSAL = RagAnswer(answer=INSUFFICIENT, source_ids=[], sufficient=False)


def answered(*ids: int) -> RagAnswer:
    return RagAnswer(answer="x", source_ids=list(ids), sufficient=True)


def test_answerable_needs_acceptance_and_a_relevant_citation() -> None:
    case = Case("q", [101, 201], "dev")
    assert Outcome(case, answered(201)).ok
    assert not Outcome(case, answered(102)).ok  # cited the wrong document
    assert not Outcome(case, REFUSAL).ok


def test_unanswerable_passes_only_when_refused() -> None:
    case = Case("q", [], "test")
    assert Outcome(case, REFUSAL).ok
    assert not Outcome(case, answered(101)).ok


def test_summary_counts_per_split_and_kind() -> None:
    outcomes = [
        Outcome(Case("a", [101], "dev"), answered(101)),
        Outcome(Case("b", [101], "dev"), REFUSAL),
        Outcome(Case("c", [], "dev"), REFUSAL),
        Outcome(Case("d", [], "test"), answered(1)),
    ]
    assert summarize(outcomes) == {
        "dev": {"answered": (1, 2), "refused": (1, 1)},
        "test": {"answered": (0, 0), "refused": (0, 1)},
    }
