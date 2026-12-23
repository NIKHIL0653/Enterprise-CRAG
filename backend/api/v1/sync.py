"""FastAPI router for Google Drive sync endpoints.

Provides endpoints to trigger full or incremental Drive syncs and to query
the current sync status from the database.
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, File, HTTPException, Query, Request, UploadFile

from backend.api.middleware import require_admin_api_key
from backend.core.logging import get_logger
from backend.ingestion import SyncManager

logger = get_logger(__name__)

router = APIRouter(prefix="/sync", tags=["Sync"])


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


@router.post(
    "/full",
    dependencies=[Depends(require_admin_api_key)],
    summary="Trigger a full Google Drive sync",
    description=(
        "Crawls all accessible Google Drive files and upserts them into the "
        "vector store.  Returns sync statistics when the operation completes."
    ),
    responses={
        200: {"description": "Sync completed; returns stats dict"},
        500: {"description": "Sync failed"},
    },
)
async def full_sync(request: Request) -> dict[str, Any]:
    """Execute a full synchronisation of all Google Drive documents.

    Args:
        request: The raw FastAPI ``Request`` used to access ``app.state``.

    Returns:
        A dictionary of sync statistics (e.g. ``docs_indexed``,
        ``chunks_created``, ``duration_seconds``).
    """
    sync_manager: SyncManager = request.app.state.sync_manager
    log = logger.bind(sync_type="full")
    log.info("full_sync_started")
    stats: dict[str, Any] = await sync_manager.run_full_sync()
    log.info("full_sync_complete", stats=stats)
    return stats


@router.post(
    "/incremental",
    dependencies=[Depends(require_admin_api_key)],
    summary="Trigger an incremental Google Drive sync",
    description=(
        "Fetches only the changes since the last sync using the Drive Changes "
        "API.  An optional ``page_token`` can be supplied to resume from a "
        "specific position in the change log."
    ),
    responses={
        200: {"description": "Incremental sync completed; returns stats dict"},
        500: {"description": "Sync failed"},
    },
)
async def incremental_sync(
    request: Request,
    page_token: str | None = Query(
        default=None,
        description=(
            "Optional Drive Changes API page token to resume from.  "
            "If omitted the manager will use the last saved token."
        ),
    ),
) -> dict[str, Any]:
    """Execute an incremental synchronisation of recently changed documents.

    Args:
        request: The raw FastAPI ``Request`` used to access ``app.state``.
        page_token: Optional Drive Changes API page token.  When provided,
            syncing resumes from this position rather than the last
            persisted token.

    Returns:
        A dictionary of sync statistics describing only the incremental
        changes processed.
    """
    sync_manager: SyncManager = request.app.state.sync_manager
    log = logger.bind(sync_type="incremental", page_token=page_token)
    log.info("incremental_sync_started")
    stats_result = await sync_manager.run_incremental_sync(page_token=page_token)
    if isinstance(stats_result, tuple):
        stats, new_token = stats_result
        stats["next_page_token"] = new_token
    else:
        stats = stats_result
    log.info("incremental_sync_complete", stats=stats)
    return stats


@router.get(
    "/status",
    summary="Retrieve current sync status",
    description=(
        "Queries the database to return the last sync timestamp, total number "
        "of indexed documents, and total number of stored chunks."
    ),
    responses={
        200: {"description": "Sync status retrieved successfully"},
    },
)
async def sync_status(request: Request) -> dict[str, Any]:
    """Return the current sync status derived from the database.

    Executes lightweight aggregate queries against the ``documents`` and
    ``document_chunks`` tables to produce a status snapshot.

    Args:
        request: The raw FastAPI ``Request`` used to access ``app.state``.

    Returns:
        A dictionary containing:

        - ``last_sync_at``: ISO-8601 timestamp of the most recent sync, or
          ``None`` if no sync has occurred yet.
        - ``total_documents``: Total count of indexed documents.
        - ``total_chunks``: Total count of stored document chunks.
    """
    store = request.app.state.db_pool
    log = logger.bind(endpoint="sync_status")
    log.debug("fetching_sync_status")

    from backend.services.database import as_store

    status = await as_store(store).get_sync_status()
    log.info("sync_status_fetched", **status)
    return status


def _deduplicate_documents(docs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Deduplicate documents by title, preferring Drive-synced URLs over local://."""
    by_title: dict[str, dict[str, Any]] = {}
    for doc in docs:
        key = (doc.get("title") or doc.get("doc_id") or "").strip().lower()
        existing = by_title.get(key)
        if existing is None:
            by_title[key] = doc
            continue
        new_is_drive = str(doc.get("source_url") or "").startswith("http")
        old_is_drive = str(existing.get("source_url") or "").startswith("http")
        if new_is_drive and not old_is_drive:
            by_title[key] = doc
        elif new_is_drive == old_is_drive and (doc.get("chunk_count", 0) > existing.get("chunk_count", 0)):
            by_title[key] = doc
    return sorted(by_title.values(), key=lambda d: (d.get("title") or "").lower())


@router.get(
    "/documents",
    summary="List all indexed documents",
    description="Returns metadata and chunk count for each indexed document.",
)
async def list_documents(request: Request) -> list[dict[str, Any]]:
    """Return all indexed documents with their chunk counts, deduplicated by title."""
    from backend.services.database import as_store

    docs = await as_store(request.app.state.db_pool).list_documents()
    return _deduplicate_documents(docs)


@router.post(
    "/upload",
    dependencies=[Depends(require_admin_api_key)],
    summary="Upload and ingest a local document",
    description=(
        "Accepts a file upload (.pdf, .docx, .md, .txt), extracts its text content, "
        "chunks it, computes vector embeddings, and stores it in PostgreSQL."
    ),
    responses={
        200: {"description": "File successfully parsed and ingested"},
        400: {"description": "Invalid file or extractable content empty"},
        500: {"description": "Ingestion failed"},
    },
)
async def upload_document(
    request: Request,
    file: UploadFile = File(...),
    owner_email: str = Query(
        default="local_user@workspace.internal",
        description="Owner email to assign permissions to",
    ),
) -> dict[str, Any]:
    """Ingest a directly uploaded file."""
    if not file.filename:
        raise HTTPException(status_code=400, detail="Uploaded file must have a filename.")

    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    sync_manager: SyncManager = request.app.state.sync_manager
    try:
        result = await sync_manager.ingest_file(
            filename=file.filename,
            content_bytes=content,
            owner_email=owner_email,
            mime_type=file.content_type or "",
        )
        return result
    except Exception as exc:
        logger.error("file_upload_ingest_failed", filename=file.filename, error=str(exc))
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.post(
    "/webhook",
    summary="Google Drive push notification webhook receiver",
    description=(
        "Receives event-driven push notifications from Google Drive Changes API (channels.watch). "
        "Handles initial handshake (sync state) and triggers background incremental re-indexing "
        "and cache invalidation whenever a file is created, modified, or trashed in Drive."
    ),
    responses={
        200: {"description": "Webhook received and processed"},
    },
)
async def drive_webhook(request: Request) -> dict[str, Any]:
    """Handle Google Drive push notifications."""
    channel_id = request.headers.get("X-Goog-Channel-ID")
    resource_state = request.headers.get("X-Goog-Resource-State")  # e.g., 'sync', 'change', 'trash', 'add'
    message_number = request.headers.get("X-Goog-Message-Number")

    log = logger.bind(
        endpoint="drive_webhook",
        channel_id=channel_id,
        resource_state=resource_state,
        message_number=message_number,
    )

    if not channel_id or not resource_state:
        log.warning("invalid_drive_webhook_headers")
        return {"status": "ignored", "detail": "Missing X-Goog headers"}

    if resource_state == "sync":
        # Google sends a 'sync' state upon initial channel registration handshake
        log.info("drive_channel_subscription_verified", channel_id=channel_id)
        return {"status": "subscribed", "channel_id": channel_id}

    log.info("drive_change_notification_received", resource_state=resource_state)

    # Trigger asynchronous background incremental sync & cache invalidation
    sync_manager: SyncManager = request.app.state.sync_manager
    try:
        stats, _ = await sync_manager.run_incremental_sync()
        log.info("event_driven_sync_complete", stats=stats)
        return {
            "status": "processed",
            "resource_state": resource_state,
            "stats": stats,
        }
    except Exception as exc:
        log.error("event_driven_sync_failed", error=str(exc))
        return {
            "status": "error",
            "resource_state": resource_state,
            "error": str(exc),
        }
