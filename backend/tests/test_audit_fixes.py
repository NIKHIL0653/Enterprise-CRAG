"""Regression tests for security, ACL, webhook, cache, and config fixes."""
from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import HTTPException

from backend.agent.nodes import verify_faithfulness_node
from backend.api.middleware import require_admin_api_key
from backend.ingestion.sync_manager import SyncManager
from backend.services.embedded_store import EmbeddedVectorStore


@pytest.mark.asyncio
async def test_ingest_file_sets_none_domain_and_invalidates_cache(tmp_path) -> None:
    store = EmbeddedVectorStore(tmp_path / "test.db")
    mock_drive = MagicMock()
    mock_chunker = MagicMock()
    mock_chunker.chunk_document.return_value = [
        MagicMock(
            chunk_id="c1",
            doc_id="upload_1",
            doc_title="policy.md",
            source_url="local://policy.md",
            section_header="Intro",
            content="Hello world",
            token_count=2,
            chunk_index=0,
            allowed_emails=["owner@acme.com"],
            allowed_domain=None,
            embedding=[0.1] * 4,
            created_at=None,
            updated_at=None,
        )
    ]
    mock_embedder = MagicMock()
    mock_embedder.embed_chunks = AsyncMock(side_effect=lambda chunks: chunks)

    manager = SyncManager(store, mock_drive, mock_chunker, mock_embedder)
    captured_docs = []
    store.upsert_document_and_chunks = AsyncMock(side_effect=lambda doc: captured_docs.append(doc))
    store.invalidate_cache = AsyncMock(return_value=1)

    await manager.ingest_file("policy.md", b"# Intro\nHello world", owner_email="owner@acme.com")

    assert len(captured_docs) == 1
    assert captured_docs[0].allowed_domain is None
    store.invalidate_cache.assert_awaited_once()


@pytest.mark.asyncio
async def test_incremental_sync_accepts_no_args_and_processes_pdf(tmp_path) -> None:
    store = EmbeddedVectorStore(tmp_path / "test.db")
    mock_drive = MagicMock()
    mock_drive.list_changed_files = AsyncMock(
        return_value=([{"id": "pdf1", "name": "spec.pdf", "mimeType": "application/pdf"}], "tok2")
    )
    manager = SyncManager(store, mock_drive, MagicMock(), MagicMock())
    manager._process_file = AsyncMock(return_value=None)

    stats, next_token = await manager.run_incremental_sync()

    assert next_token == "tok2"
    assert stats["failed"] == 1
    manager._process_file.assert_awaited_once()


@pytest.mark.asyncio
async def test_require_admin_api_key() -> None:
    with patch("backend.api.middleware.get_settings") as mock_settings:
        mock_settings.return_value.ADMIN_API_KEY = ""
        await require_admin_api_key(None)

        mock_settings.return_value.ADMIN_API_KEY = "secret-key"
        await require_admin_api_key("secret-key")
        with pytest.raises(HTTPException) as exc:
            await require_admin_api_key("wrong")
        assert exc.value.status_code == 401


@pytest.mark.asyncio
async def test_verify_faithfulness_skipped_when_disabled() -> None:
    llm_client = MagicMock()
    llm_client.generate_content_async = AsyncMock()
    with patch("backend.agent.nodes.settings.FAITHFULNESS_CHECK_ENABLED", False):
        result = await verify_faithfulness_node(
            {"relevant_docs": [], "answer": "hi", "token_usage": {}}, llm_client
        )
    assert result["is_faithful"] is True
    llm_client.generate_content_async.assert_not_awaited()


def test_embedded_store_wildcard_domain_acl(tmp_path) -> None:
    store = EmbeddedVectorStore(tmp_path / "test.db")
    assert store._check_user_permission("stranger@evil.com", [], "*") is True
    assert store._check_user_permission("stranger@evil.com", ["owner@acme.com"], "acme.com") is False
    assert store._check_user_permission("alice@acme.com", ["owner@acme.com"], "acme.com") is True


@pytest.mark.asyncio
async def test_create_pool_bootstraps_vector_extension_before_pool() -> None:
    from backend.services.database import create_pool

    events: list[str] = []
    bootstrap_conn = AsyncMock()
    bootstrap_conn.execute = AsyncMock(side_effect=lambda sql: events.append(f"exec:{sql}"))
    bootstrap_conn.close = AsyncMock(side_effect=lambda: events.append("close"))

    async def fake_create_pool(**_kwargs):
        events.append("create_pool")
        return MagicMock()

    with (
        patch("backend.services.database.asyncpg.connect", AsyncMock(return_value=bootstrap_conn)),
        patch("backend.services.database.asyncpg.create_pool", side_effect=fake_create_pool),
    ):
        await create_pool()

    assert events == ["exec:CREATE EXTENSION IF NOT EXISTS vector;", "close", "create_pool"]


def test_needs_condensation_ignores_short_standalone_questions() -> None:
    from backend.agent.nodes import _needs_condensation

    assert _needs_condensation("what is the travel policy?") is False
    assert _needs_condensation("remote work policy") is False
    assert _needs_condensation("what about it?") is True
    assert _needs_condensation("tell me more") is True
    assert _needs_condensation("expenses?") is True


@pytest.mark.asyncio
async def test_stream_rag_response_checks_cache_for_standalone_with_history() -> None:
    from backend.api.v1.query import _stream_rag_response
    from backend.models import QueryRequest

    mock_cache = MagicMock()
    mock_cache.lookup = AsyncMock(
        return_value={
            "answer": "Cached travel policy.",
            "citations": [],
            "cache_type": "exact",
            "latency_ms": 1.2,
            "tokens_saved": 120,
        }
    )
    mock_request = MagicMock()
    mock_request.app.state.cache_manager = mock_cache

    mock_graph = MagicMock()
    mock_graph.run = AsyncMock()

    body = QueryRequest(
        question="what is the travel policy?",
        user_email="alice@acme.com",
        history=[{"role": "user", "content": "what is the remote work policy?"}],
    )

    frames = [frame async for frame in _stream_rag_response(mock_graph, body, mock_request)]
    mock_cache.lookup.assert_awaited_once()
    mock_graph.run.assert_not_awaited()
    assert any('"cache_hit": "exact"' in f for f in frames)
