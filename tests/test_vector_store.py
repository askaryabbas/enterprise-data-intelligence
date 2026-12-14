"""Integration tests: need `docker compose up -d`; skipped when Postgres is down."""

import uuid
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import psycopg
import pytest
from psycopg_pool import ConnectionPool

from enterprise_data_intelligence.rag import Chunk, Hit, VectorIndex
from enterprise_data_intelligence.vector_store import (
    DATABASE_URL,
    DIMENSIONS,
    PgVectorIndex,
    configure,
    connect,
    open_index,
    reciprocal_rank_fusion,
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


def test_rrf_rewards_chunks_ranked_well_in_both_lists() -> None:
    a, b, c = chunk(1, "a"), chunk(2, "b"), chunk(3, "c")
    vector = [Hit(a, 0.9), Hit(b, 0.8)]
    keyword = [Hit(c, 0.1), Hit(b, 0.8)]
    fused = reciprocal_rank_fusion([vector, keyword])
    assert [h.chunk.doc_id for h in fused] == [2, 1, 3]  # b: 1/62 + 1/62 wins
    assert fused[0].score == 0.8  # cosine kept, so the refusal threshold still works


def test_invalid_search_mode_is_rejected(conn) -> None:
    with pytest.raises(ValueError, match="mode"):
        PgVectorIndex(KeywordEmbedder(), conn, mode="sql")


def test_keyword_search_matches_stemmed_words_within_scope(conn) -> None:
    store = PgVectorIndex(KeywordEmbedder(), conn, mode="keyword")
    store.sync(
        [
            chunk(1, "Premium economy seats are allowed", "Finance"),
            chunk(2, "Remote working days", "HR"),
            chunk(3, "USB storage devices are disabled", "IT"),
        ]
    )
    assert [h.chunk.doc_id for h in store.search("Can I work remotely?")] == [2]
    assert [h.chunk.doc_id for h in store.search("usb device")] == [3]
    assert store.search("usb device", departments={"HR"}) == []
    assert store.search("what is the") == []  # only stop words: no match, no error
    assert store.search("it's a 'quote' | & !") == []  # tsquery syntax is quoted


def test_hybrid_breaks_an_embedding_tie_with_an_exact_term(conn) -> None:
    store = PgVectorIndex(KeywordEmbedder(), conn, mode="hybrid")
    store.sync([chunk(1, "leave rules"), chunk(2, "leave form EX-42"), chunk(3, "vpn")])
    store.mode = "vector"
    tied = store.search("leave form EX-42", k=2)
    assert tied[0].score == pytest.approx(tied[1].score)  # embedding cannot tell
    store.mode = "hybrid"
    assert store.search("leave form EX-42", k=1)[0].chunk.doc_id == 2


def concurrent_searches(store: PgVectorIndex) -> set[int]:
    questions = ["refund please", "leave days", "vpn access"] * 20
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = pool.map(lambda q: store.search(q, k=1)[0].chunk.doc_id, questions)
    return set(zip(questions, results, strict=True))


def test_pool_serves_concurrent_searches(conn) -> None:
    schema = conn.execute("SELECT current_schema()").fetchone()[0]
    conn.commit()

    def setup(pooled):
        configure(pooled)
        pooled.execute(f"SET search_path TO {schema}, public")
        pooled.commit()

    with ConnectionPool(DATABASE_URL, min_size=2, max_size=4, configure=setup) as pool:
        store = PgVectorIndex(KeywordEmbedder(), pool)
        store.sync([chunk(1, "refund"), chunk(2, "leave"), chunk(3, "vpn")])
        expected = {("refund please", 1), ("leave days", 2), ("vpn access", 3)}
        assert concurrent_searches(store) == expected


def test_single_connection_is_shared_safely_under_a_lock(conn) -> None:
    store = PgVectorIndex(KeywordEmbedder(), conn)
    store.sync([chunk(1, "refund"), chunk(2, "leave"), chunk(3, "vpn")])
    expected = {("refund please", 1), ("leave days", 2), ("vpn access", 3)}
    assert concurrent_searches(store) == expected
