"""Persistent vector store: document chunks and embeddings in PostgreSQL + pgvector."""

import os
from collections import Counter

import numpy as np
import psycopg
from pgvector.psycopg import register_vector

from ai_engineering.llm import OllamaClient
from ai_engineering.rag import (
    DOC_PREFIX,
    QUERY_PREFIX,
    Chunk,
    Hit,
    VectorIndex,
    chunk_documents,
    load_documents,
    normalize,
)

# Local-only development default; production reads EDI_DATABASE_URL from a secret store.
DATABASE_URL = os.getenv(
    "EDI_DATABASE_URL", "postgresql://edi:edi_local_dev@127.0.0.1:5433/edi"
)
DIMENSIONS = 768  # nomic-embed-text output size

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
"""

UPSERT = """
INSERT INTO chunks (doc_id, chunk_index, title, department, text, embedding)
VALUES (%s, %s, %s, %s, %s, %s)
ON CONFLICT (doc_id, chunk_index) DO UPDATE
SET title = EXCLUDED.title, department = EXCLUDED.department,
    text = EXCLUDED.text, embedding = EXCLUDED.embedding
"""

SEARCH = """
SELECT doc_id, title, department, text, 1 - (embedding <=> %(q)s) AS score
FROM chunks
ORDER BY embedding <=> %(q)s
LIMIT %(k)s
"""


def connect(url: str = DATABASE_URL) -> psycopg.Connection:
    conn = psycopg.connect(url, connect_timeout=5)
    conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
    conn.commit()
    register_vector(conn)  # numpy arrays <-> vector columns
    return conn


class PgVectorIndex:
    """Same search interface as rag.VectorIndex, but stored in Postgres."""

    def __init__(self, client: OllamaClient, conn: psycopg.Connection):
        self.client = client
        self.conn = conn
        with conn.transaction():
            conn.execute(SCHEMA)

    def sync(self, chunks: list[Chunk]) -> int:
        """Embed and upsert chunks; delete rows for chunks that no longer exist."""
        if not chunks:
            raise ValueError("Cannot index an empty chunk list")
        vectors = normalize(self.client.embed([DOC_PREFIX + c.text for c in chunks]))
        if vectors.shape != (len(chunks), DIMENSIONS):
            raise ValueError(f"expected {DIMENSIONS}-d embeddings, got {vectors.shape}")
        positions: Counter[int] = Counter()
        rows = []
        for chunk, vector in zip(chunks, vectors, strict=True):
            rows.append(
                (
                    chunk.doc_id,
                    positions[chunk.doc_id],
                    chunk.title,
                    chunk.department,
                    chunk.text,
                    vector,
                )
            )
            positions[chunk.doc_id] += 1
        keys = [(row[0], row[1]) for row in rows]
        with self.conn.transaction(), self.conn.cursor() as cursor:  # all or nothing
            cursor.executemany(UPSERT, rows)
            cursor.execute(
                "DELETE FROM chunks WHERE (doc_id, chunk_index) "
                "NOT IN (SELECT * FROM unnest(%s::int[], %s::int[]))",
                ([key[0] for key in keys], [key[1] for key in keys]),
            )
        return len(rows)

    def search(self, query: str, k: int = 3) -> list[Hit]:
        if not query.strip():
            raise ValueError("query must not be empty")
        if k < 1:
            raise ValueError("k must be >= 1")
        vector = normalize(self.client.embed([QUERY_PREFIX + query])[0])
        rows = self.conn.execute(SEARCH, {"q": vector, "k": k}).fetchall()
        self.conn.commit()  # end the read transaction
        return [
            Hit(Chunk(doc_id, title, department, text), float(score))
            for doc_id, title, department, text, score in rows
        ]


def main() -> None:
    documents = load_documents()
    chunks = chunk_documents(documents)
    questions = [
        "How long do customers have to request a refund?",
        "How many remote work days are allowed?",
        "What is the pet insurance policy?",
    ]
    with OllamaClient() as client, connect() as conn:
        store = PgVectorIndex(client, conn)
        print(f"synced {store.sync(chunks)} chunks into Postgres")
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
