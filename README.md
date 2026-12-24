# Workspace RAG — Enterprise Corrective RAG over Google Workspace (Google Docs)

![CI/CD](https://github.com/NIKHIL0653/Production-CRAG/actions/workflows/ci.yml/badge.svg)
![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)
![PostgreSQL 16](https://img.shields.io/badge/postgres-16%20%2B%20pgvector-336791.svg)
![Cloud Run](https://img.shields.io/badge/deploy-Google%20Cloud%20Run-4285F4.svg)
![Langfuse](https://img.shields.io/badge/observability-Langfuse%20OTel-black.svg)
![License](https://img.shields.io/badge/license-MIT-green.svg)

**Workspace RAG** lets teams query live Google Drive documents in plain English with document-level ACLs, cited answers, sub-5ms repeat query caching, and automated quality gates before every Cloud Run deploy.

Built to solve the real failure modes that break RAG in production:
- **Zero-Stale Knowledge:** Incremental Drive sync + push webhooks update modified PDF/DOCX/Docs/MD files, drop removed docs, and invalidate stale cached answers.
- **95%+ Latency & Cost Reduction on Repeat Traffic:** Two-tier caching (canonical SHA-256 + `pgvector` HNSW semantic match) works on standalone queries even mid-conversation, answering repeats in **< 5ms** at $0 LLM cost.
- **Self-Healing Retrieval & Failover:** HNSW vector search + OR full-text search (RRF fusion), Cohere `rerank-v3.5`, corrective query rewriting, and a 60s TTL circuit breaker across Gemini, Groq, and NVIDIA NIM.
- **Lean, Gated Cloud Run Delivery:** Two-stage Docker image (**650 MB**, down from 1.54 GB), **88 pytest tests**, `ruff` lint, golden-dataset eval gate, and `paths-ignore` so docs commits never waste API credits.

---

## End-to-End Architecture

```mermaid
flowchart TB
    subgraph INGEST["1 · Ingest and Sync"]
        direction LR
        A["Google Drive<br/>+ Uploads"] --> B["Incremental Sync<br/>+ Cache Eviction"] --> C["Chunk + Contextual<br/>Embed (768d)"] --> D[("pgvector HNSW<br/>+ OR Full-Text")]
    end

    subgraph QUERY["2 · Query (Corrective RAG)"]
        direction LR
        Q["Question"] --> K{"2-Tier<br/>Cache"}
        K -->|Miss| R["Hybrid Search<br/>+ Cohere Rerank"]
        R --> G{"Relevant?"}
        G -->|Yes| L["Gemini / Groq / NIM<br/>(Circuit Breaker)"]
        G -->|"Rewrite once"| R
        G -->|"Still no"| F["Safe<br/>Fallback"]
        K -->|Hit| S["Cited<br/>Answer"]
        L --> S
        F --> S
    end

    subgraph SHIP["3 · Ship and Monitor"]
        direction LR
        P["Push to main<br/>(paths-ignore)"] --> T["Lint + 88 Tests"] --> E["Eval Gate"] --> CR["Cloud Run<br/>(workspace-rag)"] --> O["Langfuse<br/>+ JSON Logs"]
    end

    INGEST --> QUERY
    QUERY --> SHIP

    classDef default fill:#f4f4f5,stroke:#3f3f46,color:#18181b
    classDef key fill:#ede9fe,stroke:#6d28d9,color:#18181b
    class K,R,G,E key
```

---

## Layer-by-Layer Breakdown

### Layer 1: Ingestion & Sync Pipeline
Synchronizes Google Drive and local uploads without redundant re-embedding.

```mermaid
flowchart LR
    Src["Google Drive / File Upload"] --> Parsers["Format Parsers<br/>(PDF pages, DOCX XML, CSV, MD)"]
    Parsers --> Diff{"Modified Since<br/>Last Sync?"}
    Diff -->|"No"| Skip["Skip File<br/>(0 Embedding Calls)"]
    Diff -->|"Yes"| Chunker["Semantic Markdown Chunker<br/>(512 tok, 50 overlap)"]
    Chunker --> CtxEmb["Contextual Embedder<br/>(Title + Section + Content &rarr; 768d)"]
    CtxEmb --> Upsert["Upsert Chunks + ACLs<br/>&amp; Evict Stale Cache"]
```

- **Incremental & Webhook Sync ([sync_manager.py](backend/ingestion/sync_manager.py)):** Skips unchanged files by `last_modified`, syncs all supported MIME types, reconciles deleted Drive docs, supports `POST /api/v1/sync/webhook`, and invalidates cached answers on every sync or upload.
- **Contextual Embeddings ([embedder.py](backend/ingestion/embedder.py)):** Prepends `doc_title | section_header` before embedding with `models/gemini-embedding-001` (`768`d) so chunks retain document identity.
- **Multi-Format Upload (`POST /api/v1/sync/upload`):** Parses `.pdf`, `.docx`, `.csv`, `.md`, and `.txt` with private-by-default ACLs (`allowed_domain=None`).

---

### Layer 2: Hybrid Storage, ACLs & Two-Tier Caching
Single store adapter across Postgres and SQLite, with sub-5ms repeat query hits.

```mermaid
flowchart LR
    Query["Incoming Query"] --> T1{"Tier-1: Canonical<br/>SHA-256 Hash"}
    T1 -->|"Hit (&lt; 5ms)"| Out["Stream Cached Answer<br/>($0.00 LLM Cost)"]
    T1 -->|"Miss"| T2{"Tier-2: Semantic<br/>HNSW Cosine &le; 0.16"}
    T2 -->|"Hit (~400ms)"| Out
    T2 -->|"Miss"| Pipeline["Run CRAG Pipeline"]
    Pipeline -->|"Grounded Answer Only"| Store["Write-Through Cache"]
```

- **Dual Storage Parity ([database.py](backend/services/database.py), [embedded_store.py](backend/services/embedded_store.py)):** **PostgreSQL 16 (`pgvector` HNSW + GIN FTS)** in Cloud Run/Docker, with zero-dependency **SQLite FTS5 + NumPy** fallback. Bootstraps the `vector` extension before opening the `asyncpg` pool so fresh databases register codecs cleanly on first boot.
- **Document-Level ACLs:** Enforces `allowed_emails`, exact email-domain matching (`allowed_domain`), and wildcard (`*`) public Drive shares at query time.
- **Smart Two-Tier Cache ([cache.py](backend/services/cache.py), [query.py](backend/api/v1/query.py)):** Tier-1 normalized SHA-256 hash + Tier-2 `pgvector` HNSW cosine distance (`<= 0.16`). Serves standalone questions even mid-conversation while bypassing cache for pronoun/follow-up turns; never caches fallbacks, and clears cleanly when clicking **Clear** in chat.

---

### Layer 3: Retrieval, Reranking & CRAG Agent
High-recall hybrid retrieval paired with self-healing LLM orchestration.

```mermaid
flowchart LR
    Q["Search Query"] --> Dense["HNSW Dense Search<br/>(Top 15)"]
    Q --> Sparse["OR FTS Search<br/>(Title + Header + Body)"]
    Dense --> RRF["RRF Fusion (k=60)"]
    Sparse --> RRF
    RRF --> Cohere["Cohere rerank-v3.5<br/>(Top 5 with Title Context)"]
    Cohere -->|"Score &ge; 0.35"| Gen["Generate Answer<br/>(Gemini / Groq / NIM)"]
    Cohere -->|"Score &lt; 0.35"| Grade["LLM Batch Grader<br/>(1 Call / Rewrite Once)"]
    Grade --> Gen
```

- **Hybrid Search + RRF ([hybrid_retriever.py](backend/retrieval/hybrid_retriever.py)):** Runs HNSW vector search and OR-based full-text search in parallel, fused with Reciprocal Rank Fusion (`k=60`) through one unified store interface.
- **Cohere Fast-Pass & CRAG Loop ([reranker.py](backend/retrieval/reranker.py), [nodes.py](backend/agent/nodes.py)):** Reranks top 15 → 5 with Cohere `rerank-v3.5`. Strong matches (`>= 0.35`) fast-pass directly to generation; borderline matches run batched LLM grading and at most one corrective rewrite. Optional faithfulness check is gated by `FAITHFULNESS_CHECK_ENABLED`.
- **Circuit-Breaker Failover ([nodes.py](backend/agent/nodes.py)):** 60s TTL circuit breaker fails over `gemini-3-flash-preview` → `gemini-3.1-flash-lite-preview` → **Groq** → **NVIDIA NIM**, stripping `<think>` blocks and guarding against empty outputs.

---

### Layer 4: Security, Eval Gate & Lean Cloud Run CI/CD
Every code push to `main` is verified and shipped to scale-to-zero Cloud Run at near-$0 idle cost.

```mermaid
flowchart LR
    Push["Git Push to main<br/>(paths-ignore)"] --> CI["Job 1: lint-and-test<br/>ruff + 88 pytest tests"]
    CI -->|"Pass"| Eval["Job 2: eval-gate<br/>Dry-Run + Live Golden Dataset"]
    Eval -->|"Faithfulness &ge; 0.80<br/>Relevance &ge; 0.75<br/>Correctness &ge; 0.75"| CD["Job 3: deploy-cloud-run<br/>650 MB Image + Prune"]
    CD --> Smoke["Health Smoke Check<br/>GET /api/v1/query/health"]
```

- **Quality Gates ([ci.yml](.github/workflows/ci.yml), [run_benchmarks.py](backend/evals/run_benchmarks.py)):** Runs `ruff`, **88 pytest tests** (`>= 60%` coverage gate), and golden-dataset evals (faithfulness ≥ 0.80, relevance ≥ 0.75, correctness ≥ 0.75). Uses `paths-ignore` so README/docs/assets commits skip live API calls.
- **Lean Runtime & Hardening ([Dockerfile](Dockerfile), [middleware.py](backend/api/middleware.py)):** Two-stage Docker build (runtime-only `requirements.txt`, no `gcc` in prod → **650 MB**, non-root user), **GitHub-runner builds ($0 Cloud Build)**, scale-to-zero `workspace-rag` service (`min-instances=0`, `512Mi`), auto-pruning (`:latest` + 1 rollback), strict `ALLOWED_ORIGINS`, and optional `ADMIN_API_KEY` guard for mutating routes.

---

### Layer 5: Observability & Minimalist Web UI
Full-stack visibility from browser SSE telemetry to distributed LLM spans and cloud container logs.

```mermaid
flowchart LR
    User["User Browser<br/>(/chat SSE Stream)"] --> API["FastAPI Backend<br/>(request_id ContextVars)"]
    API --> Logs["Structured JSON Logs<br/>(Cloud Run Logging)"]
    API --> Langfuse["Langfuse v5 OTel<br/>(Spans, Tokens, Cost, Scores)"]
```

- **Langfuse v5 OTel Tracing ([graph.py](backend/agent/graph.py)):** Captures per-node latency, tokens, USD cost, and online quality scores.
- **Structured JSON Logs ([logging.py](backend/core/logging.py), [middleware.py](backend/api/middleware.py)):** Correlates every request line via `structlog.contextvars` (`request_id`) without logging database credentials.
- **Minimalist SSE UI ([frontend/index.html](frontend/index.html)):** Streams Markdown token-by-token with live stage indicators, source citations, latency/token/cost badges, and cache-clearing **Clear** chat.

---

## Visual Showcase & Production Proof

### 1. Workspace RAG Web UI (Live Q&A, Citations & Telemetry)
![Workspace RAG Chat UI](assets/images/ui_chat.png)
*Clean monochrome chat interface displaying grounded Markdown answers, source document cards, and real-time latency/token/cost metrics.*

### 2. Google Cloud Run Observability Logs
| Metrics & Container Health | Structured Request & Retrieval Logs |
| :---: | :---: |
| ![Google Cloud Run Obs](assets/images/cloud_run_1.png) | ![Google Cloud Run Logs](assets/images/cloud_run_2.png) |

*Structured JSON logs and Cloud Run telemetry showing request IDs, retrieval counts, Cohere rerank scores, and container health checks.*

### 3. LLM Observability Dashboard (Langfuse)
| Distributed Trace & Latency Breakdown | Token Economics & Evaluation Scores |
| :---: | :---: |
| ![Langfuse Observability Dashboard](assets/images/langfuse_dashboard1.png) | ![Langfuse Observability Dashboard 2](assets/images/langfuse_dashboard2.png) |

*End-to-end distributed traces in Langfuse capturing node-level latency, token economics, model failover, and evaluation scores.*

### 4. Automated CI/CD Pipeline (GitHub Actions)
![GitHub Actions CI/CD Workflow](assets/images/github_actions_cicd.png)
*Three-stage gated workflow (`lint-and-test` → `eval-gate` → `deploy-cloud-run`) ensuring only verified builds ship to production.*

---

## Tech Stack

| Layer | Technology |
|---|---|
| **API & Streaming** | Python 3.11, FastAPI, Uvicorn, Server-Sent Events (SSE) |
| **Agent Orchestration** | LangGraph (`StateGraph`), Pydantic v2, `pydantic-settings` |
| **LLMs & Failover** | Google Gemini (`gemini-3-flash-preview`, `gemini-3.1-flash-lite-preview`), Groq (`openai/gpt-oss-20b`), NVIDIA NIM (`nemotron-3.5-lightning-30b-a3b`) |
| **Embeddings & Reranking** | Google `models/gemini-embedding-001` (768d), Cohere `rerank-v3.5` |
| **Storage & Search** | PostgreSQL 16 (`pgvector` HNSW + GIN FTS), SQLite FTS5 + NumPy (fallback) |
| **Observability & Evals** | Langfuse v5 OTel, `structlog` JSON logs, LLM-as-a-Judge benchmark suite |
| **CI/CD & Cloud** | GitHub Actions, Docker (two-stage, 650 MB), Google Cloud Run (`workspace-rag`), Secret Manager |

---

## Quick Start

```bash
# 1. Start PostgreSQL (pgvector) + FastAPI API + Web UI
docker compose up -d

# 2. Open the Web UI
# http://localhost:8000/chat

# 3. Run linter, tests (88 passed), and eval dry-run
docker compose run --rm --no-deps api sh -c "pip install -q -r requirements-dev.txt && python -m ruff check backend/ && python -m pytest backend/tests/ -q"
docker compose exec -T api python backend/evals/run_benchmarks.py --dry-run
```
