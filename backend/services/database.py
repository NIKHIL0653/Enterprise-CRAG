"""Database pool management using asyncpg.

This module provides utilities to create, manage, and migrate a PostgreSQL
connection pool for the WorkspaceRAG backend. It uses pgvector and pg_trgm
extensions for hybrid (semantic + full-text) search.
"""

from __future__ import annotations

import json
from datetime import datetime
from typing import Any

import asyncpg

from backend.core.config import get_settings
from backend.core.logging import get_logger
from backend.models import DocumentChunk

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# SQL migration script
# ---------------------------------------------------------------------------

_MIGRATION_SQL = """
CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS pg_trgm;

CREATE TABLE IF NOT EXISTS documents (
    doc_id          TEXT PRIMARY KEY,
    title           TEXT        NOT NULL,
    source_url      TEXT        NOT NULL,
    mime_type       TEXT        NOT NULL,
    owner_email     TEXT        NOT NULL,
    allowed_emails  TEXT[]      NOT NULL DEFAULT '{}',
    allowed_domain  TEXT,
    last_modified   TIMESTAMPTZ NOT NULL,
    synced_at       TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS document_chunks (
    chunk_id        TEXT PRIMARY KEY,
    doc_id          TEXT        NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
    doc_title       TEXT        NOT NULL,
    source_url      TEXT        NOT NULL,
    section_header  TEXT,
    content         TEXT        NOT NULL,
    token_count     INT         NOT NULL,
    chunk_index     INT         NOT NULL,
    allowed_emails  TEXT[]      NOT NULL DEFAULT '{}',
    allowed_domain  TEXT,
    embedding       vector(768),
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at      TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_chunks_embedding
    ON document_chunks USING hnsw (embedding vector_cosine_ops);

CREATE INDEX IF NOT EXISTS idx_chunks_fts
    ON document_chunks USING gin(
        to_tsvector('english', coalesce(doc_title, '') || ' ' || coalesce(section_header, '') || ' ' || content)
    );

CREATE INDEX IF NOT EXISTS idx_chunks_doc_id
    ON document_chunks(doc_id);

CREATE INDEX IF NOT EXISTS idx_chunks_allowed_emails
    ON document_chunks USING gin(allowed_emails);

CREATE TABLE IF NOT EXISTS rag_query_cache (
    cache_id        TEXT PRIMARY KEY,
    query_text      TEXT NOT NULL,
    query_hash      TEXT NOT NULL,
    user_email      TEXT NOT NULL,
    embedding       vector(768) NOT NULL,
    answer          TEXT NOT NULL,
    citations       JSONB NOT NULL DEFAULT '[]',
    tokens_used     INT NOT NULL DEFAULT 0,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_query_cache_hash
    ON rag_query_cache(query_hash);

CREATE INDEX IF NOT EXISTS idx_query_cache_embedding
    ON rag_query_cache USING hnsw (embedding vector_cosine_ops);
"""


# ---------------------------------------------------------------------------
# Pool lifecycle helpers
# ---------------------------------------------------------------------------


async def _init_connection(conn: asyncpg.Connection) -> None:
    """Initialize connection with pgvector codec."""
    try:
        import pgvector.asyncpg
        await pgvector.asyncpg.register_vector(conn)
    except Exception as exc:
        logger.warning("pgvector_codec_register_failed", error=str(exc))


async def create_pool() -> asyncpg.Pool:
    """Create and return an asyncpg connection pool.

    Reads ``DATABASE_URL`` from application settings.

    Returns:
        asyncpg.Pool: A fully initialised connection pool ready for use.

    Raises:
        asyncpg.PostgresError: If the pool cannot be established.
    """
    settings = get_settings()
    log = logger.bind(min_size=5, max_size=20)

    # Ensure pgvector exists before pooled connections run register_vector() on a fresh DB.
    bootstrap = await asyncpg.connect(dsn=settings.DATABASE_URL)
    try:
        await bootstrap.execute("CREATE EXTENSION IF NOT EXISTS vector;")
    finally:
        await bootstrap.close()

    log.info("creating_asyncpg_pool")
    pool: asyncpg.Pool = await asyncpg.create_pool(
        dsn=settings.DATABASE_URL,
        min_size=5,
        max_size=20,
        init=_init_connection,
    )
    log.info("asyncpg_pool_created")
    return pool


async def close_pool(pool: asyncpg.Pool) -> None:
    """Gracefully close an asyncpg connection pool.

    Args:
        pool: The asyncpg pool to close.

    Raises:
        asyncpg.PostgresError: If the pool cannot be closed cleanly.
    """
    logger.info("closing_asyncpg_pool")
    await pool.close()
    logger.info("asyncpg_pool_closed")


async def run_migrations(pool: asyncpg.Pool) -> None:
    """Execute DDL migrations against the database.

    Creates all required extensions, tables, and indexes if they do not
    already exist. Uses an advisory lock to prevent race conditions during
    multi-process application startup.

    Args:
        pool: An open asyncpg connection pool.

    Raises:
        asyncpg.PostgresError: If any DDL statement fails.
    """
    logger.info("running_migrations")
    async with pool.acquire() as conn:
        # Advisory lock prevents parallel workers from colliding on extension creation
        await conn.execute("SELECT pg_advisory_lock(71423891);")
        try:
            await conn.execute(_MIGRATION_SQL)
            # Upgrade legacy ivfflat index (low recall on small corpora) to HNSW.
            idx_def = await conn.fetchval(
                "SELECT indexdef FROM pg_indexes WHERE tablename = 'document_chunks' AND indexname = 'idx_chunks_embedding';"
            )
            if idx_def and "ivfflat" in idx_def.lower():
                await conn.execute("DROP INDEX IF EXISTS idx_chunks_embedding;")
                await conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_chunks_embedding ON document_chunks USING hnsw (embedding vector_cosine_ops);"
                )
        finally:
            await conn.execute("SELECT pg_advisory_unlock(71423891);")
    logger.info("migrations_complete")


class PostgresVectorStore:
    """Async PostgreSQL + pgvector store matching EmbeddedVectorStore's interface."""

    def __init__(self, pool: asyncpg.Pool) -> None:
        self._pool = pool

    @staticmethod
    def _row_to_chunk(row: asyncpg.Record) -> DocumentChunk:
        raw_emb = row["embedding"]
        parsed_emb: list[float] | None = None
        if raw_emb is not None:
            if isinstance(raw_emb, str):
                parsed_emb = [float(x.strip()) for x in raw_emb.strip("[]").split(",") if x.strip()]
            else:
                parsed_emb = [float(x) for x in raw_emb]
        return DocumentChunk(
            chunk_id=row["chunk_id"], doc_id=row["doc_id"], doc_title=row["doc_title"],
            source_url=row["source_url"], section_header=row["section_header"],
            content=row["content"], token_count=row["token_count"], chunk_index=row["chunk_index"],
            allowed_emails=list(row["allowed_emails"] or []), allowed_domain=row["allowed_domain"],
            embedding=parsed_emb, created_at=row["created_at"], updated_at=row["updated_at"],
        )

    async def list_documents(self) -> list[dict[str, Any]]:
        async with self._pool.acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT d.doc_id, d.title, d.source_url, d.mime_type, d.synced_at, COUNT(c.chunk_id) AS chunk_count
                FROM documents d
                LEFT JOIN document_chunks c ON d.doc_id = c.doc_id
                GROUP BY d.doc_id, d.title, d.source_url, d.mime_type, d.synced_at
                ORDER BY d.title ASC;
                """
            )
        return [
            {
                "doc_id": r["doc_id"],
                "title": r["title"],
                "source_url": r["source_url"],
                "mime_type": r["mime_type"],
                "synced_at": r["synced_at"].isoformat() if r["synced_at"] else None,
                "chunk_count": r["chunk_count"],
            }
            for r in rows
        ]

    async def get_sync_status(self) -> dict[str, Any]:
        async with self._pool.acquire() as conn:
            doc_row = await conn.fetchrow(
                "SELECT COUNT(*) AS total_documents, MAX(synced_at) AS last_sync_at FROM documents;"
            )
            chunk_row = await conn.fetchrow("SELECT COUNT(*) AS total_chunks FROM document_chunks;")
        last_sync_at = doc_row["last_sync_at"]
        return {
            "last_sync_at": last_sync_at.isoformat() if last_sync_at else None,
            "total_documents": doc_row["total_documents"],
            "total_chunks": chunk_row["total_chunks"],
        }

    async def get_document_timestamps(self) -> dict[str, datetime]:
        async with self._pool.acquire() as conn:
            rows = await conn.fetch("SELECT doc_id, last_modified FROM documents;")
        return {r["doc_id"]: r["last_modified"] for r in rows if r["last_modified"] is not None}

    async def upsert_document_and_chunks(self, doc: Any) -> None:
        async with self._pool.acquire() as conn:
            async with conn.transaction():
                await conn.execute(
                    """
                    INSERT INTO documents (
                        doc_id, title, source_url, mime_type, owner_email,
                        allowed_emails, allowed_domain, last_modified, synced_at
                    ) VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9)
                    ON CONFLICT (doc_id) DO UPDATE SET
                        title          = EXCLUDED.title,
                        source_url     = EXCLUDED.source_url,
                        owner_email    = EXCLUDED.owner_email,
                        allowed_emails = EXCLUDED.allowed_emails,
                        allowed_domain = EXCLUDED.allowed_domain,
                        last_modified  = EXCLUDED.last_modified,
                        synced_at      = EXCLUDED.synced_at
                    """,
                    doc.doc_id, doc.title, doc.source_url, doc.mime_type, doc.owner_email,
                    doc.allowed_emails, doc.allowed_domain, doc.last_modified, doc.synced_at,
                )
                await conn.execute("DELETE FROM document_chunks WHERE doc_id = $1", doc.doc_id)
                chunk_rows = [
                    (
                        c.chunk_id, c.doc_id, c.doc_title, c.source_url, c.section_header,
                        c.content, c.token_count, c.chunk_index, c.allowed_emails, c.allowed_domain,
                        c.embedding, c.created_at, c.updated_at,
                    )
                    for c in doc.chunks
                ]
                await conn.executemany(
                    """
                    INSERT INTO document_chunks (
                        chunk_id, doc_id, doc_title, source_url,
                        section_header, content, token_count, chunk_index,
                        allowed_emails, allowed_domain, embedding,
                        created_at, updated_at
                    ) VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, $13)
                    """,
                    chunk_rows,
                )

    async def delete_stale_drive_documents(
        self, active_doc_ids: list[str], active_titles: set[str]
    ) -> int:
        deleted = 0
        async with self._pool.acquire() as conn:
            if active_doc_ids:
                res: str = await conn.execute(
                    "DELETE FROM documents WHERE doc_id != ALL($1::text[]) AND source_url NOT LIKE 'local://%'",
                    active_doc_ids,
                )
            else:
                res = await conn.execute("DELETE FROM documents WHERE source_url NOT LIKE 'local://%'")
            deleted = int(res.split()[-1]) if res else 0
            if active_titles:
                res_dup: str = await conn.execute(
                    "DELETE FROM documents WHERE source_url LIKE 'local://%' AND LOWER(TRIM(title)) = ANY($1::text[])",
                    list(active_titles),
                )
                deleted += int(res_dup.split()[-1]) if res_dup else 0
        return deleted

    async def dense_search(
        self,
        query_vector: list[float],
        top_k: int = 15,
        user_email: str | None = None,
        doc_ids: list[str] | None = None,
        filters: dict[str, Any] | None = None,
    ) -> list[DocumentChunk]:
        where_clauses = [
            "(c.allowed_emails @> ARRAY[$1]::text[] OR c.allowed_domain = '*' "
            "OR (c.allowed_domain IS NOT NULL AND c.allowed_domain <> '' "
            "AND split_part(lower($1), '@', 2) = lower(c.allowed_domain)))"
        ]
        params: list[Any] = [user_email, query_vector, top_k]
        if doc_ids:
            params.append(doc_ids)
            where_clauses.append(f"c.doc_id = ANY(${len(params)}::text[])")
        mime_type = filters.get("mime_type") if filters else None
        owner_email = filters.get("owner_email") if filters else None
        join_docs = ""
        if mime_type or owner_email:
            join_docs = "JOIN documents d ON d.doc_id = c.doc_id"
            if mime_type:
                params.append(mime_type)
                where_clauses.append(f"d.mime_type = ${len(params)}")
            if owner_email:
                params.append(owner_email)
                where_clauses.append(f"d.owner_email = ${len(params)}")
        sql = f"""
            SELECT c.chunk_id, c.doc_id, c.doc_title, c.source_url, c.section_header,
                   c.content, c.token_count, c.chunk_index, c.allowed_emails, c.allowed_domain,
                   c.embedding, c.created_at, c.updated_at
            FROM document_chunks c {join_docs}
            WHERE {" AND ".join(where_clauses)}
            ORDER BY c.embedding <=> $2 LIMIT $3
        """
        async with self._pool.acquire() as conn:
            rows = await conn.fetch(sql, *params)
        return [self._row_to_chunk(r) for r in rows]

    async def sparse_search(
        self,
        query: str,
        top_k: int = 15,
        user_email: str | None = None,
        doc_ids: list[str] | None = None,
        filters: dict[str, Any] | None = None,
    ) -> list[DocumentChunk]:
        ts_doc = "to_tsvector('english', coalesce(c.doc_title, '') || ' ' || coalesce(c.section_header, '') || ' ' || c.content)"
        ts_query = "nullif(replace(plainto_tsquery('english', $2)::text, ' & ', ' | '), '')::tsquery"
        where_clauses = [
            "(c.allowed_emails @> ARRAY[$1]::text[] OR c.allowed_domain = '*' "
            "OR (c.allowed_domain IS NOT NULL AND c.allowed_domain <> '' "
            "AND split_part(lower($1), '@', 2) = lower(c.allowed_domain)))",
            f"{ts_doc} @@ {ts_query}",
        ]
        params: list[Any] = [user_email, query, top_k]
        if doc_ids:
            params.append(doc_ids)
            where_clauses.append(f"c.doc_id = ANY(${len(params)}::text[])")
        mime_type = filters.get("mime_type") if filters else None
        owner_email = filters.get("owner_email") if filters else None
        join_docs = ""
        if mime_type or owner_email:
            join_docs = "JOIN documents d ON d.doc_id = c.doc_id"
            if mime_type:
                params.append(mime_type)
                where_clauses.append(f"d.mime_type = ${len(params)}")
            if owner_email:
                params.append(owner_email)
                where_clauses.append(f"d.owner_email = ${len(params)}")
        sql = f"""
            SELECT c.chunk_id, c.doc_id, c.doc_title, c.source_url, c.section_header,
                   c.content, c.token_count, c.chunk_index, c.allowed_emails, c.allowed_domain,
                   c.embedding, c.created_at, c.updated_at
            FROM document_chunks c {join_docs}
            WHERE {" AND ".join(where_clauses)}
            ORDER BY ts_rank({ts_doc}, {ts_query}) DESC LIMIT $3
        """
        async with self._pool.acquire() as conn:
            rows = await conn.fetch(sql, *params)
        return [self._row_to_chunk(r) for r in rows]

    async def exact_cache_lookup(self, query_hash: str, user_email: str) -> dict[str, Any] | None:
        async with self._pool.acquire() as conn:
            row = await conn.fetchrow(
                "SELECT answer, citations, tokens_used, created_at FROM rag_query_cache WHERE query_hash = $1 AND user_email = $2 LIMIT 1",
                query_hash, user_email,
            )
        if row is None:
            return None
        return {
            "answer": row["answer"],
            "citations": json.loads(row["citations"]) if isinstance(row["citations"], str) else row["citations"],
            "tokens_used": row["tokens_used"],
            "created_at": row["created_at"] if "created_at" in row else None,
        }

    async def semantic_cache_lookup(
        self, user_email: str, query_vector: list[float], threshold: float = 0.16
    ) -> dict[str, Any] | None:
        async with self._pool.acquire() as conn:
            row = await conn.fetchrow(
                """
                SELECT answer, citations, tokens_used, created_at, (embedding <=> $2) AS distance
                FROM rag_query_cache
                WHERE user_email = $1 AND (embedding <=> $2) < $3
                ORDER BY embedding <=> $2 LIMIT 1
                """,
                user_email, query_vector, threshold,
            )
        if row is None:
            return None
        return {
            "answer": row["answer"],
            "citations": json.loads(row["citations"]) if isinstance(row["citations"], str) else row["citations"],
            "tokens_used": row["tokens_used"],
            "distance": round(float(row["distance"]), 4),
            "created_at": row["created_at"] if "created_at" in row else None,
        }

    async def store_cache(
        self,
        cache_id: str,
        query_text: str,
        query_hash: str,
        user_email: str,
        embedding: list[float],
        answer: str,
        citations: list[dict[str, Any]] | None,
        tokens_used: int = 0,
    ) -> None:
        citations_json = json.dumps(citations or [])
        async with self._pool.acquire() as conn:
            await conn.execute(
                """
                INSERT INTO rag_query_cache
                    (cache_id, query_text, query_hash, user_email, embedding, answer, citations, tokens_used)
                VALUES ($1, $2, $3, $4, $5, $6, $7, $8)
                ON CONFLICT (cache_id) DO UPDATE SET
                    answer = EXCLUDED.answer, citations = EXCLUDED.citations,
                    embedding = EXCLUDED.embedding, tokens_used = EXCLUDED.tokens_used,
                    created_at = NOW()
                """,
                cache_id, query_text, query_hash, user_email, embedding, answer, citations_json, tokens_used,
            )

    async def invalidate_cache(self, doc_id: str | None = None) -> int:
        async with self._pool.acquire() as conn:
            res: str = await conn.execute("DELETE FROM rag_query_cache")
        return int(res.split()[-1]) if res else 0

    async def purge_poisoned_cache(self) -> int:
        """Delete cached fallback/refusal entries written by earlier failed runs."""
        async with self._pool.acquire() as conn:
            res: str = await conn.execute(
                """
                DELETE FROM rag_query_cache
                WHERE answer ILIKE '%don''t have sufficient documentation%'
                   OR answer ILIKE '%don''t have enough documentation%'
                   OR answer ILIKE '%relevant documents are shared with the rag system%'
                   OR answer ILIKE '%couldn''t generate a response%'
                   OR TRIM(answer) = ''
                """
            )
        return int(res.split()[-1]) if res else 0


def as_store(pool_or_store: Any) -> Any:
    """Return a unified store adapter if given a raw asyncpg pool (e.g. in tests)."""
    from backend.services.embedded_store import EmbeddedVectorStore

    if isinstance(pool_or_store, (PostgresVectorStore, EmbeddedVectorStore)):
        return pool_or_store
    return PostgresVectorStore(pool_or_store)
