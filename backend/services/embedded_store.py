"""Embedded local vector store using SQLite and NumPy.

Provides zero-dependency, local ACID storage with FTS5 BM25 text search and
vector cosine similarity. All blocking SQLite/NumPy operations are offloaded
to a worker thread via ``asyncio.to_thread``.
"""
from __future__ import annotations

import asyncio
import json
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from backend.core.logging import get_logger
from backend.models import DocumentChunk

log = get_logger(__name__)

_DEFAULT_DB_PATH = Path(__file__).parent.parent.parent / "data" / "embedded_rag.db"


class EmbeddedVectorStore:
    """Thread-safe SQLite + NumPy vector store with FTS5 full-text search."""

    def _check_user_permission(
        self,
        user_email: str | None,
        allowed_emails: list[str],
        allowed_domain: str | None,
    ) -> bool:
        """Verify whether user_email is allowed by chunk ACLs."""
        if not user_email:
            return True
        if user_email in allowed_emails:
            return True
        if allowed_domain:
            if allowed_domain == "*":
                return True
            user_domain = user_email.split("@")[-1].lower() if "@" in user_email else ""
            if user_domain == allowed_domain.lower():
                return True
        return not allowed_emails and not allowed_domain

    def __init__(self, db_path: str | Path | None = None) -> None:
        self.db_path = Path(db_path) if db_path else _DEFAULT_DB_PATH
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._init_db()

    def _get_connection(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        """Create relational tables and FTS5 virtual tables."""
        with self._lock, self._get_connection() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    doc_id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    source_url TEXT NOT NULL,
                    mime_type TEXT NOT NULL,
                    owner_email TEXT NOT NULL,
                    allowed_emails TEXT NOT NULL DEFAULT '[]',
                    allowed_domain TEXT,
                    last_modified TEXT NOT NULL,
                    synced_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS document_chunks (
                    chunk_id TEXT PRIMARY KEY,
                    doc_id TEXT NOT NULL,
                    doc_title TEXT NOT NULL,
                    source_url TEXT NOT NULL,
                    section_header TEXT,
                    content TEXT NOT NULL,
                    token_count INTEGER NOT NULL,
                    chunk_index INTEGER NOT NULL,
                    allowed_emails TEXT NOT NULL DEFAULT '[]',
                    allowed_domain TEXT,
                    embedding BLOB,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    FOREIGN KEY (doc_id) REFERENCES documents(doc_id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_chunks_doc_id ON document_chunks(doc_id);

                CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
                    chunk_id UNINDEXED,
                    doc_id UNINDEXED,
                    doc_title,
                    section_header,
                    content,
                    tokenize='porter unicode61'
                );

                CREATE TABLE IF NOT EXISTS rag_query_cache (
                    cache_id TEXT PRIMARY KEY,
                    query_text TEXT NOT NULL,
                    query_hash TEXT NOT NULL,
                    user_email TEXT NOT NULL,
                    embedding BLOB NOT NULL,
                    answer TEXT NOT NULL,
                    citations TEXT NOT NULL DEFAULT '[]',
                    tokens_used INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_query_cache_hash ON rag_query_cache(query_hash);
                """
            )

    def _sync_upsert_document(
        self,
        doc_id: str,
        title: str,
        source_url: str,
        mime_type: str,
        owner_email: str,
        allowed_emails: list[str] | None,
        allowed_domain: str | None,
        last_modified: datetime | None,
    ) -> None:
        now = datetime.now(timezone.utc).isoformat()
        lm_str = last_modified.isoformat() if last_modified else now
        allowed_json = json.dumps(allowed_emails or [])
        with self._lock, self._get_connection() as conn:
            conn.execute(
                """
                INSERT INTO documents (
                    doc_id, title, source_url, mime_type, owner_email,
                    allowed_emails, allowed_domain, last_modified, synced_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(doc_id) DO UPDATE SET
                    title=excluded.title,
                    source_url=excluded.source_url,
                    mime_type=excluded.mime_type,
                    allowed_emails=excluded.allowed_emails,
                    allowed_domain=excluded.allowed_domain,
                    last_modified=excluded.last_modified,
                    synced_at=excluded.synced_at;
                """,
                (doc_id, title, source_url, mime_type, owner_email, allowed_json, allowed_domain, lm_str, now),
            )

    async def upsert_document(
        self,
        doc_id: str,
        title: str,
        source_url: str = "",
        mime_type: str = "text/plain",
        owner_email: str = "local@system",
        allowed_emails: list[str] | None = None,
        allowed_domain: str | None = None,
        last_modified: datetime | None = None,
    ) -> None:
        """Upsert document metadata without blocking the event loop."""
        await asyncio.to_thread(
            self._sync_upsert_document,
            doc_id,
            title,
            source_url,
            mime_type,
            owner_email,
            allowed_emails,
            allowed_domain,
            last_modified,
        )

    def _sync_upsert_chunks(self, chunks: list[DocumentChunk]) -> None:
        with self._lock, self._get_connection() as conn:
            for c in chunks:
                emb_blob = np.array(c.embedding, dtype=np.float32).tobytes() if c.embedding else None
                allowed_json = json.dumps(c.allowed_emails or [])
                now_str = c.updated_at.isoformat() if c.updated_at else datetime.now(timezone.utc).isoformat()
                created_str = c.created_at.isoformat() if c.created_at else now_str

                conn.execute(
                    """
                    INSERT INTO document_chunks (
                        chunk_id, doc_id, doc_title, source_url, section_header,
                        content, token_count, chunk_index, allowed_emails, allowed_domain,
                        embedding, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(chunk_id) DO UPDATE SET
                        content=excluded.content,
                        section_header=excluded.section_header,
                        token_count=excluded.token_count,
                        embedding=excluded.embedding,
                        updated_at=excluded.updated_at;
                    """,
                    (
                        c.chunk_id, c.doc_id, c.doc_title, c.source_url, c.section_header,
                        c.content, c.token_count, c.chunk_index, allowed_json, c.allowed_domain,
                        emb_blob, created_str, now_str,
                    ),
                )
                conn.execute("DELETE FROM chunks_fts WHERE chunk_id = ?;", (c.chunk_id,))
                conn.execute(
                    "INSERT INTO chunks_fts (chunk_id, doc_id, doc_title, section_header, content) VALUES (?, ?, ?, ?, ?);",
                    (c.chunk_id, c.doc_id, c.doc_title, c.section_header or "", c.content),
                )

    async def upsert_chunks(self, chunks: list[DocumentChunk]) -> None:
        """Upsert chunks into both relational table and FTS5 index."""
        if not chunks:
            return
        await asyncio.to_thread(self._sync_upsert_chunks, chunks)

    async def upsert_document_and_chunks(self, doc: Any) -> None:
        """Upsert document metadata and its chunks together."""
        await asyncio.to_thread(
            self._sync_upsert_document,
            doc.doc_id, doc.title, doc.source_url, doc.mime_type,
            doc.owner_email, doc.allowed_emails, doc.allowed_domain, doc.last_modified,
        )
        if doc.chunks:
            await asyncio.to_thread(self._sync_upsert_chunks, doc.chunks)

    def _sync_dense_search(
        self,
        query_vector: list[float],
        top_k: int,
        user_email: str | None,
        doc_ids: list[str] | None,
        filters: dict[str, Any] | None,
    ) -> list[DocumentChunk]:
        q_vec = np.array(query_vector, dtype=np.float32)
        q_norm = np.linalg.norm(q_vec)
        if q_norm == 0:
            return []
        q_unit = q_vec / q_norm

        where_clauses = ["c.embedding IS NOT NULL"]
        params: list[Any] = []
        if doc_ids:
            placeholders = ",".join("?" for _ in doc_ids)
            where_clauses.append(f"c.doc_id IN ({placeholders})")
            params.extend(doc_ids)

        join_docs = ""
        mime_type = filters.get("mime_type") if filters else None
        owner_email = filters.get("owner_email") if filters else None
        if mime_type or owner_email:
            join_docs = "JOIN documents d ON d.doc_id = c.doc_id"
            if mime_type:
                where_clauses.append("d.mime_type = ?")
                params.append(mime_type)
            if owner_email:
                where_clauses.append("d.owner_email = ?")
                params.append(owner_email)

        where_stmt = " AND ".join(where_clauses)
        with self._lock, self._get_connection() as conn:
            rows = conn.execute(
                f"""
                SELECT c.chunk_id, c.doc_id, c.doc_title, c.source_url, c.section_header,
                       c.content, c.token_count, c.chunk_index, c.allowed_emails, c.allowed_domain,
                       c.embedding, c.created_at, c.updated_at
                FROM document_chunks c
                {join_docs}
                WHERE {where_stmt};
                """,
                tuple(params),
            ).fetchall()

        if not rows:
            return []

        scored_chunks: list[tuple[float, DocumentChunk]] = []
        for r in rows:
            emails = json.loads(r["allowed_emails"]) if r["allowed_emails"] else []
            if user_email and not self._check_user_permission(user_email, emails, r["allowed_domain"]):
                continue
            chunk_vec = np.frombuffer(r["embedding"], dtype=np.float32)
            c_norm = np.linalg.norm(chunk_vec)
            sim = float(np.dot(q_unit, chunk_vec / c_norm)) if c_norm > 0 else 0.0
            chunk = DocumentChunk(
                chunk_id=r["chunk_id"], doc_id=r["doc_id"], doc_title=r["doc_title"],
                source_url=r["source_url"], section_header=r["section_header"],
                content=r["content"], token_count=r["token_count"], chunk_index=r["chunk_index"],
                allowed_emails=emails, allowed_domain=r["allowed_domain"],
                embedding=chunk_vec.tolist(),
                created_at=datetime.fromisoformat(r["created_at"]),
                updated_at=datetime.fromisoformat(r["updated_at"]),
            )
            scored_chunks.append((sim, chunk))

        scored_chunks.sort(key=lambda x: x[0], reverse=True)
        return [chunk for _, chunk in scored_chunks[:top_k]]

    async def dense_search(
        self,
        query_vector: list[float],
        top_k: int = 15,
        user_email: str | None = None,
        doc_ids: list[str] | None = None,
        filters: dict[str, Any] | None = None,
    ) -> list[DocumentChunk]:
        """Perform vectorized cosine similarity search using NumPy."""
        return await asyncio.to_thread(
            self._sync_dense_search, query_vector, top_k, user_email, doc_ids, filters
        )

    def _sync_sparse_search(
        self,
        query: str,
        top_k: int,
        user_email: str | None,
        doc_ids: list[str] | None,
        filters: dict[str, Any] | None,
    ) -> list[DocumentChunk]:
        clean_terms = [t for t in query.split() if t.isalnum()]
        if not clean_terms:
            return []

        fts_query = " OR ".join(f'"{t}"' for t in clean_terms)
        where_clauses = ["chunks_fts MATCH ?"]
        params: list[Any] = [fts_query]

        if doc_ids:
            placeholders = ",".join("?" for _ in doc_ids)
            where_clauses.append(f"c.doc_id IN ({placeholders})")
            params.extend(doc_ids)

        join_docs = ""
        mime_type = filters.get("mime_type") if filters else None
        owner_email = filters.get("owner_email") if filters else None
        if mime_type or owner_email:
            join_docs = "JOIN documents d ON d.doc_id = c.doc_id"
            if mime_type:
                where_clauses.append("d.mime_type = ?")
                params.append(mime_type)
            if owner_email:
                where_clauses.append("d.owner_email = ?")
                params.append(owner_email)

        params.append(top_k)
        where_stmt = " AND ".join(where_clauses)
        with self._lock, self._get_connection() as conn:
            rows = conn.execute(
                f"""
                SELECT c.chunk_id, c.doc_id, c.doc_title, c.source_url, c.section_header,
                       c.content, c.token_count, c.chunk_index, c.allowed_emails, c.allowed_domain,
                       c.embedding, c.created_at, c.updated_at, bm25(chunks_fts) as rank
                FROM chunks_fts f
                JOIN document_chunks c ON f.chunk_id = c.chunk_id
                {join_docs}
                WHERE {where_stmt}
                ORDER BY rank ASC
                LIMIT ?;
                """,
                tuple(params),
            ).fetchall()

        results: list[DocumentChunk] = []
        for r in rows:
            emails = json.loads(r["allowed_emails"]) if r["allowed_emails"] else []
            if user_email and not self._check_user_permission(user_email, emails, r["allowed_domain"]):
                continue
            raw_blob = r["embedding"]
            emb = np.frombuffer(raw_blob, dtype=np.float32).tolist() if raw_blob else None
            results.append(
                DocumentChunk(
                    chunk_id=r["chunk_id"], doc_id=r["doc_id"], doc_title=r["doc_title"],
                    source_url=r["source_url"], section_header=r["section_header"],
                    content=r["content"], token_count=r["token_count"], chunk_index=r["chunk_index"],
                    allowed_emails=emails, allowed_domain=r["allowed_domain"], embedding=emb,
                    created_at=datetime.fromisoformat(r["created_at"]),
                    updated_at=datetime.fromisoformat(r["updated_at"]),
                )
            )
        return results

    async def sparse_search(
        self,
        query: str,
        top_k: int = 15,
        user_email: str | None = None,
        doc_ids: list[str] | None = None,
        filters: dict[str, Any] | None = None,
    ) -> list[DocumentChunk]:
        """Perform BM25 full-text search via SQLite FTS5."""
        return await asyncio.to_thread(
            self._sync_sparse_search, query, top_k, user_email, doc_ids, filters
        )

    def _sync_list_documents(self) -> list[dict[str, Any]]:
        with self._lock, self._get_connection() as conn:
            cursor = conn.execute(
                """
                SELECT d.doc_id, d.title, d.source_url, d.mime_type, d.synced_at,
                       COUNT(c.chunk_id) as chunk_count
                FROM documents d
                LEFT JOIN document_chunks c ON d.doc_id = c.doc_id
                GROUP BY d.doc_id
                ORDER BY d.title ASC;
                """
            )
            return [dict(r) for r in cursor.fetchall()]

    async def list_documents(self) -> list[dict[str, Any]]:
        """List all indexed documents and chunk counts."""
        return await asyncio.to_thread(self._sync_list_documents)

    async def get_sync_status(self) -> dict[str, Any]:
        """Return aggregate sync status (last_sync_at, total_documents, total_chunks)."""
        docs = await self.list_documents()
        last_sync = max((d["synced_at"] for d in docs if d.get("synced_at")), default=None)
        return {
            "last_sync_at": last_sync,
            "total_documents": len(docs),
            "total_chunks": sum(d.get("chunk_count", 0) for d in docs),
        }

    def _sync_get_document_timestamps(self) -> dict[str, datetime]:
        with self._lock, self._get_connection() as conn:
            rows = conn.execute("SELECT doc_id, last_modified FROM documents;").fetchall()
            out: dict[str, datetime] = {}
            for r in rows:
                try:
                    out[r["doc_id"]] = datetime.fromisoformat(r["last_modified"])
                except Exception:
                    pass
            return out

    async def get_document_timestamps(self) -> dict[str, datetime]:
        """Return mapping of doc_id -> last_modified for incremental skip checks."""
        return await asyncio.to_thread(self._sync_get_document_timestamps)

    def _sync_delete_document(self, doc_id: str) -> None:
        with self._lock, self._get_connection() as conn:
            conn.execute("DELETE FROM chunks_fts WHERE doc_id = ?;", (doc_id,))
            conn.execute("DELETE FROM document_chunks WHERE doc_id = ?;", (doc_id,))
            conn.execute("DELETE FROM documents WHERE doc_id = ?;", (doc_id,))

    async def delete_document(self, doc_id: str) -> None:
        """Cascade delete a document and its FTS5 index entries."""
        await asyncio.to_thread(self._sync_delete_document, doc_id)

    def _sync_delete_stale_drive_documents(
        self, active_doc_ids: list[str], active_titles: set[str]
    ) -> int:
        active_set = set(active_doc_ids)
        deleted = 0
        with self._lock, self._get_connection() as conn:
            rows = conn.execute("SELECT doc_id, title, source_url FROM documents;").fetchall()
            for r in rows:
                doc_id = r["doc_id"]
                src = r["source_url"] or ""
                title_norm = (r["title"] or "").strip().lower()
                is_stale_drive = doc_id not in active_set and not src.startswith("local://")
                is_superseded_local = src.startswith("local://") and title_norm in active_titles
                if is_stale_drive or is_superseded_local:
                    conn.execute("DELETE FROM chunks_fts WHERE doc_id = ?;", (doc_id,))
                    conn.execute("DELETE FROM document_chunks WHERE doc_id = ?;", (doc_id,))
                    conn.execute("DELETE FROM documents WHERE doc_id = ?;", (doc_id,))
                    deleted += 1
        return deleted

    async def delete_stale_drive_documents(
        self, active_doc_ids: list[str], active_titles: set[str]
    ) -> int:
        """Delete Drive docs removed from Drive and local:// duplicates."""
        return await asyncio.to_thread(self._sync_delete_stale_drive_documents, active_doc_ids, active_titles)

    def _sync_exact_cache_lookup(self, query_hash: str, user_email: str) -> dict[str, Any] | None:
        with self._lock, self._get_connection() as conn:
            row = conn.execute(
                "SELECT answer, citations, tokens_used, created_at FROM rag_query_cache WHERE query_hash = ? AND user_email = ? LIMIT 1;",
                (query_hash, user_email),
            ).fetchone()
            if not row:
                return None
            return {
                "answer": row["answer"],
                "citations": json.loads(row["citations"]) if isinstance(row["citations"], str) else row["citations"],
                "tokens_used": row["tokens_used"],
                "created_at": row["created_at"],
            }

    async def exact_cache_lookup(self, query_hash: str, user_email: str) -> dict[str, Any] | None:
        """Lookup exact match by SHA-256 hash."""
        return await asyncio.to_thread(self._sync_exact_cache_lookup, query_hash, user_email)

    def _sync_semantic_cache_lookup(
        self, user_email: str, query_vector: list[float], threshold: float
    ) -> dict[str, Any] | None:
        q_vec = np.array(query_vector, dtype=np.float32)
        q_norm = np.linalg.norm(q_vec)
        if q_norm == 0:
            return None
        q_unit = q_vec / q_norm

        with self._lock, self._get_connection() as conn:
            rows = conn.execute(
                "SELECT answer, citations, tokens_used, created_at, embedding FROM rag_query_cache WHERE user_email = ?;",
                (user_email,),
            ).fetchall()

        if not rows:
            return None

        best_hit: dict[str, Any] | None = None
        min_dist = float("inf")
        for r in rows:
            c_vec = np.frombuffer(r["embedding"], dtype=np.float32)
            c_norm = np.linalg.norm(c_vec)
            dist = 1.0 - float(np.dot(q_unit, c_vec / c_norm)) if c_norm > 0 else 1.0
            if dist < threshold and dist < min_dist:
                min_dist = dist
                best_hit = {
                    "answer": r["answer"],
                    "citations": json.loads(r["citations"]) if isinstance(r["citations"], str) else r["citations"],
                    "tokens_used": r["tokens_used"],
                    "distance": round(min_dist, 4),
                    "created_at": r["created_at"],
                }
        return best_hit

    async def semantic_cache_lookup(
        self, user_email: str, query_vector: list[float], threshold: float = 0.16
    ) -> dict[str, Any] | None:
        """Perform vectorized cosine distance match on cached query embeddings."""
        return await asyncio.to_thread(self._sync_semantic_cache_lookup, user_email, query_vector, threshold)

    def _sync_store_cache(
        self,
        cache_id: str,
        query_text: str,
        query_hash: str,
        user_email: str,
        embedding: list[float],
        answer: str,
        citations: list[dict[str, Any]] | None,
        tokens_used: int,
    ) -> None:
        emb_blob = np.array(embedding, dtype=np.float32).tobytes()
        citations_json = json.dumps(citations or [])
        now_str = datetime.now(timezone.utc).isoformat()
        with self._lock, self._get_connection() as conn:
            conn.execute(
                """
                INSERT INTO rag_query_cache (
                    cache_id, query_text, query_hash, user_email, embedding,
                    answer, citations, tokens_used, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(cache_id) DO UPDATE SET
                    answer=excluded.answer, citations=excluded.citations,
                    embedding=excluded.embedding, tokens_used=excluded.tokens_used,
                    created_at=excluded.created_at;
                """,
                (cache_id, query_text, query_hash, user_email, emb_blob, answer, citations_json, tokens_used, now_str),
            )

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
        """Persist a newly generated answer into the query cache."""
        await asyncio.to_thread(
            self._sync_store_cache, cache_id, query_text, query_hash, user_email,
            embedding, answer, citations, tokens_used,
        )

    def _sync_invalidate_cache(self, doc_id: str | None) -> int:
        with self._lock, self._get_connection() as conn:
            if doc_id:
                cursor = conn.execute("DELETE FROM rag_query_cache WHERE citations LIKE ?;", (f"%{doc_id}%",))
            else:
                cursor = conn.execute("DELETE FROM rag_query_cache;")
            return cursor.rowcount

    async def invalidate_cache(self, doc_id: str | None = None) -> int:
        """Invalidate query cache entries."""
        return await asyncio.to_thread(self._sync_invalidate_cache, doc_id)

    def _sync_purge_poisoned_cache(self) -> int:
        with self._lock, self._get_connection() as conn:
            cursor = conn.execute(
                """
                DELETE FROM rag_query_cache
                WHERE LOWER(answer) LIKE '%don''t have sufficient documentation%'
                   OR LOWER(answer) LIKE '%don''t have enough documentation%'
                   OR LOWER(answer) LIKE '%relevant documents are shared with the rag system%'
                   OR LOWER(answer) LIKE '%couldn''t generate a response%'
                   OR TRIM(answer) = '';
                """
            )
            return cursor.rowcount

    async def purge_poisoned_cache(self) -> int:
        """Delete cached fallback/refusal entries written by earlier failed runs."""
        return await asyncio.to_thread(self._sync_purge_poisoned_cache)


_GLOBAL_STORE: EmbeddedVectorStore | None = None


def get_embedded_store(db_path: str | Path | None = None) -> EmbeddedVectorStore:
    """Singleton provider for EmbeddedVectorStore."""
    global _GLOBAL_STORE
    if _GLOBAL_STORE is None or db_path is not None:
        _GLOBAL_STORE = EmbeddedVectorStore(db_path)
    return _GLOBAL_STORE
