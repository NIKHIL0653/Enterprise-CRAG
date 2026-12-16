# Production Deployment & Operations Runbook

## Container & Runtime Topology
The production stack runs on **Google Cloud Run** (stateless FastAPI containers) backed by **Cloud SQL PostgreSQL 16** with the `pgvector` and `pg_trgm` extensions enabled.

### Resource Sizing
- **API Service (`workspace-rag-api`):** 2 vCPU, 2 GiB RAM, min-instances `1` (prevents cold-start pool creation), max-instances `10`, concurrency `80`.
- **Database Pool (`asyncpg`):** `min_size=5`, `max_size=20` per container instance; migrations use `pg_advisory_lock(71423891)` to avoid multi-worker DDL races.

## Vector Index Maintenance
- **Index Type:** `ivfflat (embedding vector_cosine_ops) WITH (lists = 100)` on `document_chunks`.
- **Re-indexing Rule:** Whenever total indexed chunks grow by **> 2x** or exceed **100,000 rows**, run `REINDEX INDEX CONCURRENTLY idx_chunks_embedding;` followed by `ANALYZE document_chunks;` during low-traffic hours (02:00–04:00 UTC).

## Troubleshooting Playbook

### Symptom: Ingestion Fails with `429 Resource exhausted`
1. Check Gemini API quota utilization in Google Cloud Console (`generativelanguage.googleapis.com`).
2. Temporarily lower `_BATCH_SIZE` in `backend/ingestion/embedder.py` from `100` to `25`.
3. Re-trigger incremental sync (`POST /api/v1/sync/incremental`) after quota resets.

### Symptom: Stale Answers Returned After Document Edit
1. Verify Google Drive webhook delivery (`POST /api/v1/sync/webhook` returning HTTP `200`).
2. Manually purge the semantic query cache (`TRUNCATE TABLE rag_query_cache;`) if webhook delivery was delayed.

### Rollback Procedure
If P95 latency exceeds `2,500 ms` or faithfulness drops below `80%` after a release:
1. Route 100% traffic back to the previous Cloud Run revision via `gcloud run services update-traffic`.
2. Post an incident summary in `#incidents-ai` and attach the failing Langfuse trace URL.
