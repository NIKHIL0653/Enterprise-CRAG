# AGENTS.md — Enterprise-CRAG (WorkspaceRAG)

This file provides persistent project context and engineering rules for AI coding agents working in this repository.

## Project Overview
Enterprise-CRAG is a Corrective Retrieval-Augmented Generation (CRAG) system over Google Workspace built with **Python 3.11, FastAPI, LangGraph, PostgreSQL 16 (`pgvector` + `pg_trgm`), SQLite FTS5 + NumPy (fallback), Cohere `rerank-v3.5`, Google Gemini, and Langfuse 5.2.0**.

## Key Entrypoints & Commands
- **API & Web UI:** `http://localhost:8000/chat` (served by [backend/main.py](backend/main.py) from [frontend/index.html](frontend/index.html)).
- **Run stack:** `docker compose up -d` (restarts API after Python edits: `docker compose restart api`).
- **Lint:** `docker compose exec -T api ruff check backend/`
- **Tests + Coverage (60% gate):** `docker compose exec -T api pytest backend/tests/ --cov=backend --cov-report=term-missing -v --tb=short`
- **Hermetic Eval Dry-Run:** `docker compose exec -T api python backend/evals/run_benchmarks.py --dry-run`
- **Live In-Process Evals:** `docker compose exec -T api python backend/evals/run_benchmarks.py --mode direct --ingest-dir data/demo_workspace`

## Architecture & Invariants
1. **Dual Storage Parity:** Every retrieval, upsert, deletion, and cache operation must work on both PostgreSQL (`asyncpg`) and [EmbeddedVectorStore](backend/services/embedded_store.py) (SQLite FTS5 + NumPy).
2. **LangGraph CRAG Flow ([backend/agent/](backend/agent/graph.py)):**
   `intent_route` $\rightarrow$ `retrieve` (Hybrid RRF $k=60$ + Cohere top-5) $\rightarrow$ `grade_relevance` (1 batched Gemini call) $\rightarrow$ `generate_answer` $\rightarrow$ `verify_faithfulness` $\rightarrow$ `END` / `safe_fallback`.
3. **SSE Newline Preservation:** [backend/api/v1/query.py](backend/api/v1/query.py) escapes `\n` as `\\n` across SSE `data:` frames; [frontend/index.html](frontend/index.html) unescapes `\\n` back to `\n` before `marked.parse()`. Keep single-line `data:` framing intact.
4. **Langfuse 5.2.0:** Capture the active OTel `trace_id` via `langfuse.get_current_trace_id()` in `WorkspaceRAGGraph.run()` and log eval metrics via `langfuse.create_score()`.
5. **UI Style:** [frontend/index.html](frontend/index.html) uses a pure monochrome Vercel light theme (`#ffffff`, `#fafafa`, `#eaeaea`, `#111111`, `#000000`) with zero emojis and zero accent colors.
6. **Documentation Integrity:** Detailed architecture lives in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md); current session state and next tasks live in [docs/HANDOFF.md](docs/HANDOFF.md).
