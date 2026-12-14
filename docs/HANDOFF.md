# Session Handoff & Engineering Roadmap

**Last Updated:** 2026-12-03
**Test Baseline:** `66 passed` (`65.07%` coverage, `ruff check backend/` clean, `run_benchmarks.py --dry-run` passing).

---

## Completed & Verified
- Removed Streamlit (`streamlit_app.py`, `.streamlit/`, `ui` service in `docker-compose.yml`); consolidated on [frontend/index.html](frontend/index.html) at `http://localhost:8000/chat` with Vercel monochrome light mode, fixed Drive Knowledge Base sidebar, and Evaluations tab.
- Fixed plain-English structured answer generation (`_SYSTEM_PROMPT` in [backend/agent/nodes.py](backend/agent/nodes.py)) and preserved Markdown newlines across SSE (`\\n` escaping in [backend/api/v1/query.py](backend/api/v1/query.py)).
- Added aligned demo enterprise corpus (`data/demo_workspace/*.md`) + 15-case [golden_dataset.jsonl](backend/evals/datasets/golden_dataset.jsonl) (12 grounded + 3 `negative_fallback`).
- Upgraded [run_benchmarks.py](backend/evals/run_benchmarks.py) with Gemini LLM-as-a-Judge, `429` exponential backoff, throttled execution, `--mode direct --ingest-dir`, and Langfuse 5.2.0 `create_score()` attached to real `get_current_trace_id()` traces.
- Added [backend/api/v1/evals.py](backend/api/v1/evals.py) (`GET /api/v1/evals/latest`, `POST /api/v1/evals/run`).
- Fixed `SyncManager.run_full_sync()` to delete stale/removed Drive documents and properly invalidate `QueryCacheManager`.
- Configured 2-tier CI in [.github/workflows/ci.yml](.github/workflows/ci.yml) and [.github/workflows/evals.yml](.github/workflows/evals.yml).

---

## Prioritized Next Tasks (Production-Readiness Roadmap)

### P0 — Security & Correctness Bugs
1. **Fix Domain ACL SQL Predicate & Add Auth:**
   - In [backend/retrieval/hybrid_retriever.py](backend/retrieval/hybrid_retriever.py), replace `c.allowed_domain IS NOT NULL` with `c.allowed_domain = split_part($1, '@', 2)` (and make `EmbeddedVectorStore._check_user_permission` fail-closed when ACLs are empty).
   - Add JWT/OAuth2 verification dependency so `user_email` is derived from a verified token rather than trusted from `QueryRequest` body.
2. **Fix Multi-Turn Grading & Cache Key Scoping:**
   - Pass `state.get("standalone_question") or state["question"]` into `grade_relevance_node` and `generate_answer_node` in [backend/agent/nodes.py](backend/agent/nodes.py).
   - Include `doc_ids` in `QueryCacheManager` lookup/store keys and bypass cache when `history` is non-empty.

### P1 — Architecture & Code Quality
3. **Unify Exceptions & VectorStore Abstraction:**
   - Remove duplicate `GoogleDriveError`, `EmbeddingError`, and `RetrievalError` definitions in `ingestion/` and `retrieval/`; import them from [backend/core/exceptions.py](backend/core/exceptions.py).
   - Extract a `VectorStore` `Protocol` so `SyncManager`, `HybridRetriever`, and `QueryCacheManager` have zero `isinstance(..., EmbeddedVectorStore)` branching.
   - Wrap `EmbeddedVectorStore` blocking SQLite/NumPy calls in `asyncio.to_thread()`.
4. **True CRAG Self-Correction & Content-Hash Sync:**
   - Add `retry_count` to `RAGState`; route failed `grade_relevance` to a bounded `rewrite_query_node` and failed `verify_faithfulness` to a critique-driven regeneration before falling back.
   - Skip re-chunking/re-embedding unchanged Drive files in `run_full_sync()` by comparing `last_modified`.
   - Persist `page_token` in DB for `run_incremental_sync()` and handle `removed=True` Drive changes.

### P2 — Repo Hygiene & CI
5. **Clean Packaging & Strict Typing:**
   - Move `backend/tests/` to top-level `tests/` and split `requirements-dev.txt` from `requirements.txt` so test/eval deps aren't baked into the prod Docker image.
   - Add `mypy backend/` to [.github/workflows/ci.yml](.github/workflows/ci.yml) and reconcile stale docs (`README.md`, `documentation.md`, `docs/INTERVIEW_MASTER_GUIDE.md`).
