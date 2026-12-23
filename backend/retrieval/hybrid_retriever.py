"""Hybrid retriever combining dense vector search and sparse BM25/full-text search.

Uses Reciprocal Rank Fusion (RRF) to merge results from both retrieval strategies,
providing robust, complementary document ranking.
"""
from __future__ import annotations

import asyncio
from collections import defaultdict
from typing import TYPE_CHECKING, Any

import structlog

from backend.core.exceptions import RetrievalError
from backend.models import DocumentChunk

if TYPE_CHECKING:
    pass

log = structlog.get_logger(__name__)


class HybridRetriever:
    """Combines dense vector retrieval and sparse full-text search via RRF fusion.

    Dense retrieval leverages pgvector cosine similarity to find semantically
    related chunks. Sparse retrieval uses PostgreSQL full-text search (tsvector /
    plainto_tsquery) for exact keyword coverage. Results from both are merged
    with Reciprocal Rank Fusion (RRF) so that chunks appearing highly in either
    list are promoted.

    Attributes:
        db_pool: An ``asyncpg.Pool`` connected to the target PostgreSQL database.
        embedder: Any object exposing ``async embed_query(query: str) -> list[float]``.
    """

    def __init__(
        self,
        db_pool: Any,
        embedder: Any,
        rrf_k: int = 60,
    ) -> None:
        """Initialise the retriever.

        Args:
            db_pool: Async connection pool to PostgreSQL or an EmbeddedVectorStore instance.
            embedder: Embedder instance with an ``embed_query`` coroutine.
            rrf_k: Reciprocal Rank Fusion smoothing constant (default 60).
        """
        self._pool = db_pool
        self._embedder = embedder
        self._rrf_k = rrf_k
        self._log = log.bind(component="HybridRetriever")

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _rrf_fusion(
        ranked_lists: list[list[DocumentChunk]],
        top_k: int,
        k: int = 60,
    ) -> list[DocumentChunk]:
        """Merge multiple ranked lists using Reciprocal Rank Fusion (RRF).

        Score for each chunk: ``sum(1 / (k + rank))`` across all lists where
        rank is 1-indexed. Higher combined score = better rank.

        Args:
            ranked_lists: One or more ordered lists of ``DocumentChunk`` objects.
            top_k: Number of top results to return after fusion.
            k: RRF smoothing constant (default 60, as in the original paper).

        Returns:
            Fused and re-ranked list of unique ``DocumentChunk`` objects.
        """
        scores: dict[str, float] = defaultdict(float)
        chunks_by_id: dict[str, DocumentChunk] = {}

        for ranked_list in ranked_lists:
            for rank, chunk in enumerate(ranked_list, start=1):
                scores[chunk.chunk_id] += 1.0 / (k + rank)
                # Keep the first occurrence so we don't lose metadata.
                chunks_by_id.setdefault(chunk.chunk_id, chunk)

        sorted_ids = sorted(scores, key=lambda cid: scores[cid], reverse=True)
        return [chunks_by_id[cid] for cid in sorted_ids[:top_k]]

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def retrieve(
        self,
        query: str,
        user_email: str,
        top_k: int,
        doc_ids: list[str] | None = None,
        filters: dict[str, Any] | None = None,
    ) -> list[DocumentChunk]:
        """Retrieve and fuse relevant document chunks for *query*.

        1. Embeds *query* asynchronously.
        2. Launches dense and sparse DB searches **in parallel**.
        3. Merges results via RRF and returns the top *top_k* chunks.

        Args:
            query: Natural-language query string.
            user_email: Email of the requesting user (access control).
            top_k: Number of fused results to return.
            doc_ids: Optional document IDs to scope search to.
            filters: Optional structured metadata filters (e.g. mime_type, owner_email).

        Returns:
            Ranked list of ``DocumentChunk`` objects, most relevant first.

        Raises:
            RetrievalError: If embedding or any database query fails.
        """
        self._log.info(
            "retrieve_start",
            query=query,
            user_email=user_email,
            top_k=top_k,
            doc_ids_count=len(doc_ids) if doc_ids else 0,
            filters=filters,
        )

        # 1. Embed the query.
        try:
            vector: list[float] = await self._embedder.embed_query(query)
        except Exception as exc:
            self._log.error("embedding_failed", error=str(exc))
            raise RetrievalError(f"Query embedding failed: {exc}") from exc

        # 2. Run both searches in parallel through the unified store adapter.
        from backend.services.database import as_store

        store = as_store(self._pool)
        try:
            dense_results, sparse_results = await asyncio.gather(
                store.dense_search(vector, top_k=top_k, user_email=user_email, doc_ids=doc_ids, filters=filters),
                store.sparse_search(query, top_k=top_k, user_email=user_email, doc_ids=doc_ids, filters=filters),
                return_exceptions=False,
            )
        except Exception as exc:
            self._log.error("hybrid_search_failed", error=str(exc))
            raise RetrievalError(f"Hybrid search failed: {exc}") from exc

        self._log.info(
            "retrieve_raw_counts",
            dense=len(dense_results),
            sparse=len(sparse_results),
        )

        # 3. Fuse with RRF.
        fused = self._rrf_fusion(
            [dense_results, sparse_results],
            top_k=top_k,
            k=self._rrf_k,
        )

        self._log.info("retrieve_done", fused_count=len(fused))
        return fused
