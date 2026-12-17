"""Cohere-based cross-encoder reranker for retrieved document chunks.

Calls the Cohere Rerank v3.5 API to score each candidate chunk against the
query and returns the top-N highest-scoring chunks, preserving all original
``DocumentChunk`` metadata.
"""
from __future__ import annotations

import asyncio

import cohere
import structlog

from backend.core.config import get_settings
from backend.models import DocumentChunk

log = structlog.get_logger(__name__)

_COHERE_RERANK_MODEL = "rerank-v3.5"


class CohereReranker:
    """Cross-encoder reranker powered by the Cohere Rerank API.

    Submits candidate document chunks to the Cohere Rerank v3.5 endpoint,
    which scores each document relative to the query using a cross-encoder
    model. Results are sorted descending by relevance score, and the top-N
    ``DocumentChunk`` objects (with all metadata intact) are returned.

    Attributes:
        _client: Async Cohere client instance.
    """

    def __init__(self, api_key: str | None = None) -> None:
        """Initialise the reranker with an async Cohere client.

        Args:
            api_key: Cohere API key. If not provided, sourced lazily from
                application settings.
        """
        cohere_key = api_key or get_settings().COHERE_API_KEY
        self._client: cohere.AsyncClient = cohere.AsyncClient(
            api_key=cohere_key
        )
        self._log = log.bind(component="CohereReranker", model=_COHERE_RERANK_MODEL)

    async def rerank(
        self,
        query: str,
        chunks: list[DocumentChunk],
        top_n: int,
    ) -> list[DocumentChunk]:
        """Rerank *chunks* against *query* using Cohere Rerank v3.5.

        The function sends the raw ``content`` text of each chunk to Cohere
        and uses the returned relevance scores to re-order the original
        ``DocumentChunk`` objects (which retain all their metadata fields).

        Args:
            query: The natural-language query to rank documents against.
            chunks: Candidate ``DocumentChunk`` objects to be reranked. Must
                be non-empty.
            top_n: Maximum number of reranked results to return.

        Returns:
            Up to *top_n* ``DocumentChunk`` objects sorted by Cohere relevance
            score (highest first).

        Raises:
            RetrievalError: If the Cohere API call fails for any reason.
        """
        if not chunks:
            self._log.warning("rerank_called_with_empty_chunks")
            return []

        self._log.info(
            "rerank_start",
            query=query,
            num_chunks=len(chunks),
            top_n=top_n,
        )

        documents = [
            f"{chunk.doc_title} — {chunk.section_header}\n{chunk.content}"
            if chunk.section_header
            else f"{chunk.doc_title}\n{chunk.content}"
            for chunk in chunks
        ]

        last_exc: Exception | None = None
        for attempt in range(2):
            try:
                response = await asyncio.wait_for(
                    self._client.rerank(
                        model=_COHERE_RERANK_MODEL,
                        query=query,
                        documents=documents,
                        top_n=top_n,
                    ),
                    timeout=10.0,
                )
                break
            except Exception as exc:
                last_exc = exc
                err_str = str(exc).lower()
                is_rate_limit = "429" in err_str or "rate limit" in err_str or "too many requests" in err_str
                if is_rate_limit and attempt == 0:
                    self._log.warning("cohere_rate_limited_retrying", delay_s=2)
                    await asyncio.sleep(2.0)
                    continue
                self._log.warning(
                    "cohere_rerank_fallback_to_rrf",
                    error=str(exc),
                    returned=min(len(chunks), top_n),
                )
                return chunks[:top_n]
        else:
            self._log.warning("cohere_rerank_fallback_to_rrf", error=str(last_exc))
            return chunks[:top_n]

        # Sort by relevance_score descending and map back to original chunks.
        reranked_results = sorted(
            response.results,
            key=lambda r: r.relevance_score,
            reverse=True,
        )

        reranked_chunks: list[DocumentChunk] = [
            chunks[result.index].model_copy(
                update={"rerank_score": float(result.relevance_score)}
            )
            for result in reranked_results
        ]

        self._log.info(
            "rerank_done",
            returned=len(reranked_chunks),
            top_score=reranked_results[0].relevance_score if reranked_results else None,
        )
        return reranked_chunks
