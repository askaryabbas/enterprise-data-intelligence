import numpy as np
import pytest

from enterprise_data_intelligence.models import Document
from enterprise_data_intelligence.rag import (
    INSUFFICIENT,
    RagAnswer,
    VectorIndex,
    answer,
    chunk_documents,
    normalize,
)

DOCS = [
    Document(101, "Leave", "HR", "Employees receive 20 paid leave days annually."),
    Document(
        102, "Refund", "Finance", "Customers can request a refund within 30 days."
    ),
]


class FakeClient:
    """Deterministic stand-in for Ollama: keyword-based 2-d embeddings."""

    def __init__(self, reply: RagAnswer | None = None):
        self.reply = reply
        self.llm_calls = 0

    def embed(self, texts: list[str]) -> np.ndarray:
        return np.array(
            [[float("leave" in t.lower()), float("refund" in t.lower())] for t in texts]
        )

    def structured(self, messages, schema, **options):
        self.llm_calls += 1
        return self.reply


def test_normalize_guards_zero_vectors() -> None:
    result = normalize(np.array([[3.0, 4.0], [0.0, 0.0]]))
    assert np.allclose(result, [[0.6, 0.8], [0.0, 0.0]])


def test_chunks_keep_metadata_and_split_long_text() -> None:
    long_doc = Document(1, "T", "IT", " ".join(["word"] * 250))
    chunks = chunk_documents([long_doc], max_words=100)
    assert len(chunks) == 3 and all(c.doc_id == 1 for c in chunks)


def test_search_ranks_by_cosine() -> None:
    index = VectorIndex(FakeClient(), chunk_documents(DOCS))
    hits = index.search("refund question", k=2)
    assert [h.chunk.doc_id for h in hits] == [102, 101]
    assert hits[0].score == 1.0 and hits[1].score == 0.0


def test_no_evidence_refuses_without_calling_llm() -> None:
    client = FakeClient()
    result, _ = answer(VectorIndex(client, chunk_documents(DOCS)), "capital of France")
    assert result.answer == INSUFFICIENT and client.llm_calls == 0


def test_citations_outside_retrieved_sources_are_removed() -> None:
    reply = RagAnswer(answer="30 days", source_ids=[102, 999], sufficient=True)
    client = FakeClient(reply)
    result, _ = answer(VectorIndex(client, chunk_documents(DOCS)), "refund window")
    assert result.source_ids == [102] and "999" in result.answer


def test_sufficient_answer_without_valid_citation_becomes_refusal() -> None:
    for ids in ([], [999]):
        reply = RagAnswer(answer="30 days", source_ids=ids, sufficient=True)
        index = VectorIndex(FakeClient(reply), chunk_documents(DOCS))
        result, _ = answer(index, "refund window")
        assert result.sufficient is False and result.answer == INSUFFICIENT


@pytest.mark.parametrize(
    "call",
    [
        lambda: chunk_documents(DOCS, max_words=0),
        lambda: VectorIndex(FakeClient(), []),
        lambda: VectorIndex(FakeClient(), chunk_documents(DOCS)).search("q", k=0),
        lambda: VectorIndex(FakeClient(), chunk_documents(DOCS)).search("  "),
        lambda: answer(VectorIndex(FakeClient(), chunk_documents(DOCS)), "q", 3, 2.0),
    ],
)
def test_invalid_inputs_are_rejected(call) -> None:
    with pytest.raises(ValueError):
        call()
