import numpy as np

from ai_engineering.models import Document
from ai_engineering.rag import (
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
