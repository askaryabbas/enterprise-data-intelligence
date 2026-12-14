"""Persistent vector store: document chunks and embeddings in PostgreSQL + pgvector."""

import hashlib
import os
import threading
from collections import Counter
from collections.abc import Collection, Generator, Iterator
from contextlib import contextmanager
from typing import Literal

import numpy as np
import psycopg
from pgvector.psycopg import register_vector
from psycopg_pool import ConnectionPool, PoolTimeout

from enterprise_data_intelligence.llm import OllamaClient
from enterprise_data_intelligence.rag import (
    DOC_PREFIX,
    QUERY_PREFIX,
    Chunk,
    Hit,
    Retriever,
    VectorIndex,
    load_corpus,
    normalize,
)

# Local-only development default; production reads EDI_DATABASE_URL from a secret store.
DATABASE_URL = os.getenv(
    "EDI_DATABASE_URL", "postgresql://edi:edi_local_dev@127.0.0.1:5433/edi"
)
DIMENSIONS = 768  # nomic-embed-text output size
SearchMode = Literal["vector", "keyword", "hybrid"]
SEARCH_MODE: SearchMode = os.getenv("EDI_SEARCH_MODE", "vector")  # type: ignore[assignment]
CANDIDATES = 20  # per list before fusion
POOL_SIZE = int(os.getenv("EDI_DB_POOL_SIZE", "5"))  # max concurrent DB connections
RRF_K = 60  # standard reciprocal-rank-fusion constant

SCHEMA = f"""
CREATE TABLE IF NOT EXISTS chunks (
    doc_id      integer NOT NULL,
    chunk_index integer NOT NULL,
    title       text    NOT NULL,
    department  text    NOT NULL,
    text        text    NOT NULL,
    embedding   vector({DIMENSIONS}) NOT NULL,
    PRIMARY KEY (doc_id, chunk_index)
);
CREATE INDEX IF NOT EXISTS chunks_embedding_hnsw
    ON chunks USING hnsw (embedding vector_cosine_ops);
ALTER TABLE chunks ADD COLUMN IF NOT EXISTS section text NOT NULL DEFAULT '';
ALTER TABLE chunks ADD COLUMN IF NOT EXISTS page integer;
ALTER TABLE chunks ADD COLUMN IF NOT EXISTS content_hash text NOT NULL DEFAULT '';
ALTER TABLE chunks ADD COLUMN IF NOT EXISTS search_text tsvector
    GENERATED ALWAYS AS (to_tsvector('english', text)) STORED;
CREATE INDEX IF NOT EXISTS chunks_search_text_gin ON chunks USING gin (search_text);
"""

UPSERT = """
INSERT INTO chunks
    (doc_id, chunk_index, title, department, text, section, page, content_hash,
     embedding)
VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
ON CONFLICT (doc_id, chunk_index) DO UPDATE
SET title = EXCLUDED.title, department = EXCLUDED.department, text = EXCLUDED.text,
    section = EXCLUDED.section, page = EXCLUDED.page,
    content_hash = EXCLUDED.content_hash, embedding = EXCLUDED.embedding
"""

COLUMNS = "doc_id, chunk_index, title, department, text, section, page"
IN_SCOPE = (
    "(%(departments)s::text[] IS NULL OR department = ANY(%(departments)s::text[]))"
)

SEARCH = f"""
SELECT {COLUMNS}, 1 - (embedding <=> %(q)s) AS score
FROM chunks
WHERE {IN_SCOPE}
ORDER BY embedding <=> %(q)s
LIMIT %(k)s
"""

# Any word of the question may match (OR of its stemmed, quoted lexemes); stop words
# are dropped by to_tsvector. Hits keep their cosine score so thresholds still apply.
KEYWORD_SEARCH = f"""
WITH q AS (
    SELECT array_to_string(ARRAY(
        SELECT quote_literal(lexeme)
        FROM unnest(tsvector_to_array(to_tsvector('english', %(text)s))) AS lexeme
    ), ' | ')::tsquery AS query
)
SELECT {COLUMNS}, 1 - (embedding <=> %(q)s) AS score
FROM chunks, q
WHERE search_text @@ q.query AND {IN_SCOPE}
ORDER BY ts_rank_cd(search_text, q.query) DESC, doc_id, chunk_index
LIMIT %(k)s
"""


class StaleIndexError(RuntimeError):
    """Stored chunks differ from the current documents."""


def configure(conn: psycopg.Connection) -> None:
    """Per-connection setup, for single connections and for each pooled one."""
    conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
    conn.execute("SET hnsw.iterative_scan = strict_order")  # keep k rows when filtering
    conn.commit()
    register_vector(conn)  # numpy arrays <-> vector columns


def connect(url: str = DATABASE_URL) -> psycopg.Connection:
    conn = psycopg.connect(url, connect_timeout=5)
    configure(conn)
    return conn


def open_pool(url: str = DATABASE_URL, max_size: int = POOL_SIZE) -> ConnectionPool:
    """Each request borrows its own connection; one shared connection would let
    concurrent requests interleave statements and commit each other's work."""
    pool = ConnectionPool(
        url,
        min_size=1,
        max_size=max_size,
        configure=configure,
        kwargs={"connect_timeout": 5},
        timeout=10,  # seconds to wait for a free connection before failing
        open=False,
    )
    try:
        pool.open(wait=True, timeout=10)
    except PoolTimeout:
        pool.close()  # stop its background reconnect attempts
        raise
    return pool


Row = tuple[int, int, str, str, str, str, int | None, str]


def content_hash(chunk: Chunk) -> str:
    """Changes whenever anything stored or embedded for the chunk changes."""
    fields = [chunk.title, chunk.department, chunk.text, chunk.section, chunk.page]
    return hashlib.sha256(repr(fields).encode()).hexdigest()


def chunk_rows(chunks: list[Chunk]) -> list[Row]:
    """(doc_id, chunk_index, title, department, text, section, page, hash)."""
    positions: Counter[int] = Counter()
    rows = []
    for chunk in chunks:
        rows.append(
            (
                chunk.doc_id,
                positions[chunk.doc_id],
                chunk.title,
                chunk.department,
                chunk.text,
                chunk.section,
                chunk.page,
                content_hash(chunk),
            )
        )
        positions[chunk.doc_id] += 1
    return rows


class PgVectorIndex:
    """Same search interface as rag.VectorIndex, but stored in Postgres. Accepts a
    connection pool (the API) or a single connection (CLI and tests, used under a
    lock so concurrent callers take turns)."""

    def __init__(
        self,
        client: OllamaClient,
        conn: psycopg.Connection | ConnectionPool,
        mode: SearchMode = SEARCH_MODE,
    ):
        if mode not in ("vector", "keyword", "hybrid"):
            raise ValueError(f"unknown search mode {mode!r}")
        self.client = client
        self.conn = conn
        self.mode = mode
        self._lock = threading.Lock()
        with self._connection() as c, c.transaction():
            c.execute(SCHEMA)

    @contextmanager
    def _connection(self) -> Iterator[psycopg.Connection]:
        if isinstance(self.conn, ConnectionPool):
            with self.conn.connection() as conn:  # returned to the pool afterwards
                yield conn
        else:
            with self._lock:
                yield self.conn

    def stored_hashes(self) -> dict[tuple[int, int], str]:
        with self._connection() as conn:
            rows = conn.execute(
                "SELECT doc_id, chunk_index, content_hash FROM chunks"
            ).fetchall()
            conn.commit()
        return {(doc_id, index): digest for doc_id, index, digest in rows}

    def sync(self, chunks: list[Chunk]) -> tuple[int, int]:
        """Embed only new or changed chunks, upsert them, and delete rows for chunks
        that no longer exist, in one transaction. Returns (embedded, total)."""
        if not chunks:
            raise ValueError("Cannot index an empty chunk list")
        rows = chunk_rows(chunks)
        stored = self.stored_hashes()
        changed = [
            (row, chunk)
            for row, chunk in zip(rows, chunks, strict=True)
            if stored.get((row[0], row[1])) != row[7]
        ]
        upserts = []
        if changed:
            texts = [DOC_PREFIX + chunk.text for _, chunk in changed]
            vectors = normalize(self.client.embed(texts))
            if vectors.shape != (len(changed), DIMENSIONS):
                raise ValueError(
                    f"expected {DIMENSIONS}-d embeddings, got {vectors.shape}"
                )
            upserts = [(*row, v) for (row, _), v in zip(changed, vectors, strict=True)]
        keys = [(row[0], row[1]) for row in rows]
        with (
            self._connection() as conn,
            conn.transaction(),  # all or nothing
            conn.cursor() as cursor,
        ):
            if upserts:
                cursor.executemany(UPSERT, upserts)
            cursor.execute(
                "DELETE FROM chunks WHERE (doc_id, chunk_index) "
                "NOT IN (SELECT * FROM unnest(%s::int[], %s::int[]))",
                ([key[0] for key in keys], [key[1] for key in keys]),
            )
        return len(upserts), len(rows)

    def is_current(self, chunks: list[Chunk]) -> bool:
        """True when the table holds exactly these chunks (no re-embedding needed)."""
        expected = {(row[0], row[1]): row[7] for row in chunk_rows(chunks)}
        return self.stored_hashes() == expected

    def search(
        self, query: str, k: int = 3, departments: Collection[str] | None = None
    ) -> list[Hit]:
        if not query.strip():
            raise ValueError("query must not be empty")
        if k < 1:
            raise ValueError("k must be >= 1")
        params = {
            "q": normalize(self.client.embed([QUERY_PREFIX + query])[0]),
            "text": query,
            "departments": list(departments) if departments is not None else None,
        }
        if self.mode == "vector":
            return self._run(SEARCH, params, k)
        if self.mode == "keyword":
            return self._run(KEYWORD_SEARCH, params, k)
        vector = self._run(SEARCH, params, CANDIDATES)
        keyword = self._run(KEYWORD_SEARCH, params, CANDIDATES)
        return reciprocal_rank_fusion([vector, keyword])[:k]

    def _run(self, sql: str, params: dict, k: int) -> list[Hit]:
        with self._connection() as conn:
            rows = conn.execute(sql, {**params, "k": k}).fetchall()
            conn.commit()  # end the read transaction
        return [
            Hit(Chunk(doc_id, title, department, text, section, page), float(score))
            for doc_id, _, title, department, text, section, page, score in rows
        ]


def reciprocal_rank_fusion(rankings: list[list[Hit]], k: int = RRF_K) -> list[Hit]:
    """Order chunks by the sum of 1 / (k + rank) over the lists they appear in.
    Ranks, not scores, are combined: cosine and ts_rank are on different scales."""
    fused: dict[Chunk, float] = {}
    hits: dict[Chunk, Hit] = {}
    for ranking in rankings:
        for rank, hit in enumerate(ranking, start=1):
            fused[hit.chunk] = fused.get(hit.chunk, 0.0) + 1 / (k + rank)
            hits[hit.chunk] = hit
    order = sorted(fused, key=lambda chunk: (-fused[chunk], -hits[chunk].score))
    return [hits[chunk] for chunk in order]


@contextmanager
def open_index(
    client: OllamaClient,
    chunks: list[Chunk],
    backend: Literal["pgvector", "memory"] = "pgvector",
) -> Generator[Retriever]:
    """pgvector reuses stored embeddings; memory re-embeds every run."""
    if backend == "memory":
        yield VectorIndex(client, chunks)
        return
    try:
        pool = open_pool()
    except (psycopg.OperationalError, PoolTimeout) as error:
        raise RuntimeError(
            "Postgres unreachable; run `docker compose up -d --wait` "
            "or use --backend memory"
        ) from error
    with pool:
        store = PgVectorIndex(client, pool)
        if not store.is_current(chunks):
            raise StaleIndexError(
                "pgvector index is out of date; run `uv run edi-index`"
            )
        yield store


def main() -> None:
    documents, chunks = load_corpus()
    questions = [
        "How long do customers have to request a refund?",
        "How many remote work days are allowed?",
        "What is the pet insurance policy?",
    ]
    try:
        conn = connect()
    except psycopg.OperationalError:
        raise SystemExit("Postgres unreachable; run `docker compose up -d --wait`")
    with OllamaClient() as client, conn:
        store = PgVectorIndex(client, conn)
        embedded, total = store.sync(chunks)
        print(
            f"synced {total} chunks into Postgres ({embedded} embedded, "
            f"{total - embedded} unchanged)"
        )
        memory = VectorIndex(client, chunks)
        for question in questions:
            pg_hit = store.search(question, k=1)[0]
            np_hit = memory.search(question, k=1)[0]
            same = pg_hit.chunk.doc_id == np_hit.chunk.doc_id and np.isclose(
                pg_hit.score, np_hit.score, atol=1e-4
            )
            print(
                f"{question}\n  pgvector: [{pg_hit.chunk.doc_id}] {pg_hit.score:.3f}"
                f" | numpy: [{np_hit.chunk.doc_id}] {np_hit.score:.3f}"
                f" | {'match' if same else 'DIFFERENT'}"
            )
        total = conn.execute("SELECT count(*) FROM chunks").fetchone()[0]
        print(f"rows in chunks table: {total}")


if __name__ == "__main__":
    main()
