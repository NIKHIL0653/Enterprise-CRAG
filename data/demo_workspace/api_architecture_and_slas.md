# WorkspaceRAG API Architecture & Service SLAs

## System Overview
WorkspaceRAG is an internal Corrective Retrieval-Augmented Generation (CRAG) platform that indexes Google Workspace documents and local uploads into PostgreSQL 16 (`pgvector` + `tsvector`) with a SQLite FTS5 fallback for local development.

## Core Pipeline Stages
1. **Two-Tier Query Cache:** Checks canonicalized SHA-256 exact matches (`< 5 ms`) followed by cosine-similarity semantic cache lookup (`<= 0.16` distance).
2. **Hybrid Retrieval:** Runs 768-dimensional dense vector search and PostgreSQL BM25 full-text search in parallel, merging top-15 candidates via Reciprocal Rank Fusion (`RRF k=60`).
3. **Cross-Encoder Reranking:** Cohere `rerank-v3.5` scores the 15 fused candidates and retains the top-5 chunks.
4. **Corrective Guardrails:** Concurrent Gemini relevance grading filters low-signal chunks (`RELEVANCE_THRESHOLD = 0.5`), and a post-generation faithfulness verifier rejects ungrounded claims.

## API Endpoints & Rate Limits
| Endpoint | Method | Rate Limit | P95 Latency SLA |
|---|---|---|---|
| `/api/v1/query/` | `POST` (SSE) | 60 req/min per user | 1,200 ms (uncached) |
| `/api/v1/sync/upload` | `POST` | 20 files/min | 5,000 ms (<= 5 MB) |
| `/api/v1/sync/full` | `POST` | 2 req/hour | Async / Best-effort |
| `/api/v1/sync/webhook` | `POST` | 300 req/min | 250 ms |

## Standard Error Codes
- **`ERR_ACL_403`:** Requesting `user_email` is not listed in `allowed_emails` and does not match `allowed_domain`.
- **`ERR_EMBED_429`:** Upstream Gemini Embedding API quota exhausted; ingestion retries with exponential backoff (max 3 attempts, base delay 2s).
- **`ERR_NO_CONTEXT_200`:** All retrieved chunks scored below `0.5` relevance; returns the safe insufficient-documentation fallback.
