"""Integration tests: need `docker compose up -d`; skipped when Postgres is down."""

import uuid

import numpy as np
import psycopg
import pytest

from enterprise_data_intelligence.rag import Chunk, VectorIndex
from enterprise_data_intelligence.vector_store import (
    DIMENSIONS,
    PgVectorIndex,
    connect,
    open_index,
)

WORDS = ["refund", "leave", "vpn", "expense"]


class KeywordEmbedder:
    """Fake embedding model: one dimension per keyword, so results are predictable."""

    def embed(self, texts: list[str]) -> np.ndarray:
        vectors = np.zeros((len(texts), DIMENSIONS))
        for row, text in enumerate(texts):
            for column, word in enumerate(WORDS):
                vectors[row, column] = text.lower().count(word)
        return vectors


@pytest.fixture
def conn():
    try:
        connection = connect()
    except psycopg.OperationalError:
        pytest.skip("Postgres not running; start it with `docker compose up -d`")
    schema = f"test_{uuid.uuid4().hex[:8]}"  # isolated from the real chunks table
    connection.execute(f"CREATE SCHEMA {schema}")
    connection.execute(f"SET search_path TO {schema}, public")
    connection.commit()
    yield connection
    connection.rollback()
    connection.execute(f"DROP SCHEMA {schema} CASCADE")
    connection.commit()
    connection.close()


def chunk(doc_id: int, text: str, department: str = "HR") -> Chunk:
    return Chunk(doc_id, f"Doc {doc_id}", department, text)


def test_search_ranks_by_cosine_similarity(conn) -> None:
    store = PgVectorIndex(KeywordEmbedder(), conn)
    store.sync([chunk(1, "refund rules"), chunk(2, "leave rules"), chunk(3, "vpn")])
    hits = store.search("How do I get a refund?", k=2)
    assert hits[0].chunk.doc_id == 1
    assert hits[0].score == pytest.approx(1.0)
    assert hits[1].score == pytest.approx(0.0)  # orthogonal vectors


def test_sync_is_idempotent_and_removes_stale_chunks(conn) -> None:
    store = PgVectorIndex(KeywordEmbedder(), conn)
    store.sync([chunk(1, "refund"), chunk(2, "leave")])
    store.sync([chunk(1, "refund"), chunk(2, "leave")])
    assert conn.execute("SELECT count(*) FROM chunks").fetchone()[0] == 2

    store.sync([chunk(1, "expense")])  # doc 2 deleted, doc 1 changed
    rows = conn.execute("SELECT doc_id, text FROM chunks").fetchall()
    assert rows == [(1, "expense")]


def test_wrong_embedding_size_is_rejected(conn) -> None:
    class Small(KeywordEmbedder):
        def embed(self, texts):
            return np.ones((len(texts), 3))

    with pytest.raises(ValueError, match="768"):
        PgVectorIndex(Small(), conn).sync([chunk(1, "refund")])


def test_department_filter_limits_results(conn) -> None:
    store = PgVectorIndex(KeywordEmbedder(), conn)
    store.sync([chunk(1, "refund", "Finance"), chunk(2, "refund leave", "HR")])
    hits = store.search("refund", k=5, departments={"HR"})
    assert [hit.chunk.doc_id for hit in hits] == [2]
    assert store.search("refund", k=5, departments=set()) == []  # no access, no data


def test_is_current_detects_changed_documents(conn) -> None:
    store = PgVectorIndex(KeywordEmbedder(), conn)
    chunks = [chunk(1, "refund"), chunk(2, "leave")]
    store.sync(chunks)
    assert store.is_current(chunks)
    assert not store.is_current([chunk(1, "refund"), chunk(2, "leave changed")])
    assert not store.is_current(chunks[:1])


def test_memory_backend_needs_no_database() -> None:
    with open_index(KeywordEmbedder(), [chunk(1, "vpn")], "memory") as index:
        assert isinstance(index, VectorIndex)
        assert index.search("vpn", k=1)[0].chunk.doc_id == 1


def test_sync_embeds_only_new_or_changed_chunks(conn) -> None:
    class Counting(KeywordEmbedder):
        calls: list[int] = []

        def embed(self, texts):
            self.calls.append(len(texts))
            return super().embed(texts)

    embedder = Counting()
    store = PgVectorIndex(embedder, conn)
    chunks = [chunk(1, "refund"), chunk(2, "leave"), chunk(3, "vpn")]
    assert store.sync(chunks) == (3, 3)
    assert store.sync(chunks) == (0, 3)  # nothing changed: no embedding calls
    assert store.sync([chunks[0], chunk(2, "leave updated"), chunks[2]]) == (1, 3)
    assert embedder.calls == [3, 1]


def test_section_and_page_round_trip_for_citations(conn) -> None:
    store = PgVectorIndex(KeywordEmbedder(), conn)
    pdf_chunk = Chunk(7, "Travel", "Finance", "refund limits", "4. Hotels", 2)
    store.sync([pdf_chunk, chunk(1, "leave")])
    [hit] = store.search("refund", k=1)
    assert hit.chunk == pdf_chunk
    assert hit.chunk.location() == "4. Hotels, p. 2"
