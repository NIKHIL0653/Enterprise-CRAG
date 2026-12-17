# WorkspaceRAG — Enterprise Corrective RAG over Google Workspace

![CI/CD](https://github.com/NIKHIL0653/Production-CRAG/actions/workflows/ci.yml/badge.svg)
![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)
![PostgreSQL 16](https://img.shields.io/badge/postgres-16%20%2B%20pgvector-336791.svg)
![Cloud Run](https://img.shields.io/badge/deploy-Google%20Cloud%20Run-4285F4.svg)
![Langfuse](https://img.shields.io/badge/observability-Langfuse%20OTel-black.svg)
![License](https://img.shields.io/badge/license-MIT-green.svg)

**WorkspaceRAG** is a production-grade **Corrective Retrieval-Augmented Generation (CRAG)** platform that lets teams query their live Google Drive documents in plain English—with strict access control, cited answers, sub-5ms repeat-query caching, and automated quality gates before every cloud deployment.

### Why This Is Not a Demo Project
Most RAG demos stop at *"embed a PDF and call an LLM."* WorkspaceRAG solves the real-world engineering problems that break RAG in production:
- **Zero-Stale Knowledge:** Incremental Google Drive sync + webhook support automatically updates changed documents and evicts outdated cached answers.
- **95%+ Latency & Cost Reduction on Repeat Traffic:** Two-tier caching (exact SHA-256 + semantic vector match) answers repeated or rephrased questions in **< 5ms** without hitting paid LLM APIs.
- **Self-Healing Retrieval & Multi-Provider Resilience:** Combines HNSW vector search, multi-column keyword search, Cohere cross-encoder reranking, corrective query rewriting, and a TTL circuit breaker across Gemini and NVIDIA NIM.
- **Gated CI/CD to Google Cloud Run:** Every push to `main` must pass linting, 75 unit/integration tests (71% coverage), and automated RAG quality benchmarks before deploying to Cloud Run.

---

## End-to-End Architecture

```mermaid
flowchart LR
    classDef input fill:#f4f4f5,stroke:#18181b,stroke-width:1.5px,color:#18181b;
    classDef cache fill:#fef3c7,stroke:#d97706,stroke-width:1.5px,color:#18181b;
    classDef agent fill:#ede9fe,stroke:#6d28d9,stroke-width:1.5px,color:#18181b;
    classDef db fill:#dcfce7,stroke:#15803d,stroke-width:1.5px,color:#18181b;
    classDef ops fill:#e0f2fe,stroke:#0369a1,stroke-width:1.5px,color:#18181b;

    subgraph INGEST ["1. Ingestion & Sync Layer"]
        Drive["Google Drive / Direct Upload<br/>(PDF, DOCX, MD, CSV)"]:::input
        Sync["Sync Manager<br/>(Timestamp Skip + Stale Cleanup)"]
        Chunk["Semantic Chunker + Title Context<br/>(512 tok / 50 overlap)"]
        Emb["Gemini Embedder<br/>(gemini-embedding-001, 768d)"]
        Drive --> Sync --> Chunk --> Emb
    end

    subgraph STORE ["2. Dual Storage & Two-Tier Cache"]
        PG[("PostgreSQL 16 + pgvector<br/>HNSW + Multi-Column OR FTS<br/>(Fallback: SQLite FTS5 + NumPy)")]:::db
        Cache{"Two-Tier Query Cache<br/>T1: SHA-256 Exact (&lt;5ms)<br/>T2: Cosine &le; 0.16 (~400ms)"}:::cache
        Emb --> PG
        Sync -.->|"Invalidate on change"| Cache
    end

    subgraph CRAG ["3. Retrieval, Reranking & CRAG Agent"]
        UI["FastAPI SSE + Web UI<br/>(http://localhost:8000/chat)"]:::input
        Intent["Intent Route<br/>(Greeting Bypass / Follow-up Condense)"]:::agent
        Ret["Hybrid Search (RRF k=60)<br/>+ Cohere rerank-v3.5"]:::agent
        Grade{"Relevance Gate<br/>(Cohere Fast-Pass or LLM Batch)"}:::agent
        Rewrite["Corrective Query Rewrite<br/>(Max 1 Retry)"]:::agent
        Gen["Grounded Answer Generation<br/>(Gemini + Circuit-Breaker Failover)"]:::agent
        Verify["Optional Faithfulness Guard<br/>&amp; Safe Fallback"]:::agent

        UI --> Cache
        Cache -->|"Hit"| UI
        Cache -->|"Miss"| Intent
        Intent -->|"Chitchat"| UI
        Intent -->|"Query"| Ret
        Ret <--> PG
        Ret --> Grade
        Grade -->|"Pass"| Gen
        Grade -->|"Low Score"| Rewrite --> Ret
        Grade -->|"Retry Exhausted"| Verify
        Gen --> Verify --> UI
        Verify -.->|"Store Grounded Only"| Cache
    end

    subgraph OPS ["4. Observability & Gated Cloud Run CD"]
        Obs["Langfuse OTel Traces + Cost<br/>&amp; Cloud Run JSON Logs"]:::ops
        CICD["GitHub Actions<br/>Lint + 75 Tests + Eval Gate &rarr; Cloud Run"]:::ops
        UI -.-> Obs
    end
```

---

## Layer-by-Layer Breakdown

### Layer 1: Ingestion & Sync Pipeline
Keeps the knowledge base synchronized with Google Drive and local uploads without redundant re-embedding.

```mermaid
flowchart LR
    Src["Google Drive / File Upload"] --> Parsers["Format Parsers<br/>(PDF pages, DOCX XML, CSV, MD)"]
    Parsers --> Diff{"Modified Since<br/>Last Sync?"}
    Diff -->|"No"| Skip["Skip File<br/>(0 Embedding Calls)"]
    Diff -->|"Yes"| Chunker["Semantic Markdown Chunker<br/>(512 tok, 50 overlap)"]
    Chunker --> CtxEmb["Contextual Embedder<br/>(Title + Section + Content &rarr; 768d)"]
    CtxEmb --> Upsert["Upsert Chunks + ACLs<br/>&amp; Evict Stale Cache"]
```

- **Incremental & Webhook Sync ([sync_manager.py](backend/ingestion/sync_manager.py)):** Compares `last_modified` timestamps to skip unchanged files, removes trashed/unshared Drive docs, and supports real-time Drive push webhooks (`POST /api/v1/sync/webhook`).
- **Contextual Embeddings ([embedder.py](backend/ingestion/embedder.py)):** Prepends `doc_title` and `section_header` to each chunk before embedding with `models/gemini-embedding-001` (`768` dimensions), preventing section-level chunks from losing document identity.
- **Multi-Format Upload (`POST /api/v1/sync/upload`):** Ingests `.pdf`, `.docx`, `.md`, `.txt`, and `.csv` directly from the UI with page/section citation metadata.

---

### Layer 2: Hybrid Storage & Two-Tier Caching
Eliminates single-point database lock-in while cutting repeat query latency by 95%+.

```mermaid
flowchart LR
    Query["Incoming Query"] --> T1{"Tier-1: Canonical<br/>SHA-256 Hash"}
    T1 -->|"Hit (&lt; 5ms)"| Out["Stream Cached Answer<br/>($0.00 LLM Cost)"]
    T1 -->|"Miss"| T2{"Tier-2: Semantic<br/>Cosine Distance &le; 0.16"}
    T2 -->|"Hit (~400ms)"| Out
    T2 -->|"Miss"| Pipeline["Run CRAG Pipeline"]
    Pipeline -->|"Grounded Answer Only"| Store["Write-Through Cache"]
```

- **Dual Storage Parity ([database.py](backend/services/database.py), [embedded_store.py](backend/services/embedded_store.py)):** Runs on **PostgreSQL 16 (`pgvector` HNSW + GIN FTS)** in Cloud Run/Docker and automatically falls back to **Embedded SQLite FTS5 + NumPy** for zero-dependency local runs.
- **Two-Tier Query Cache ([cache.py](backend/services/cache.py)):** Normalizes punctuation/prefixes for Tier-1 exact hits and uses `pgvector` cosine distance (`<= 0.16`) for Tier-2 semantic hits—while never caching fallback/error responses ([query.py](backend/api/v1/query.py)).
- **Document-Level ACLs:** Preserves `allowed_emails` and `allowed_domain` metadata on every chunk and enforces access checks at query time.

---

### Layer 3: Retrieval, Reranking & CRAG Agent
Combines dense + keyword search, cross-encoder reranking, and fault-tolerant LLM orchestration.

```mermaid
flowchart LR
    Q["Search Query"] --> Dense["HNSW Dense Search<br/>(Top 15)"]
    Q --> Sparse["OR FTS Search<br/>(Title + Header + Body)"]
    Dense --> RRF["RRF Fusion (k=60)"]
    Sparse --> RRF
    RRF --> Cohere["Cohere rerank-v3.5<br/>(Top 5 with Title Context)"]
    Cohere -->|"Score &ge; 0.35"| Gen["Generate Answer<br/>(Gemini + Circuit Breaker)"]
    Cohere -->|"Score &lt; 0.35"| Grade["LLM Batch Grader<br/>(1 Call / Rewrite Fallback)"]
    Grade --> Gen
```

- **High-Recall Hybrid Search ([hybrid_retriever.py](backend/retrieval/hybrid_retriever.py)):** Fuses HNSW cosine similarity with OR-based full-text search across `doc_title`, `section_header`, and `content` via Reciprocal Rank Fusion (`k=60`).
- **Cohere Fast-Pass & Corrective Loop ([reranker.py](backend/retrieval/reranker.py), [nodes.py](backend/agent/nodes.py)):** Passes document titles/sections to Cohere `rerank-v3.5`; high-confidence matches (`>= 0.35`) fast-pass directly to generation, cutting latency and LLM calls. Borderline matches trigger batched LLM grading and at most one corrective query rewrite.
- **Circuit-Breaker Multi-Provider Failover ([nodes.py](backend/agent/nodes.py)):** Uses `models/gemini-3-flash-preview` with a 60s TTL circuit breaker that fails over cleanly to `models/gemini-3.1-flash-lite-preview` and **NVIDIA NIM** (`nvidia/nemotron-3.5-lightning-30b-a3b`), stripping `<think>` reasoning blocks and guarding against empty outputs.

---

### Layer 4: Automated Evaluation Gate & Cloud Run CI/CD
Every push to `main` is gated by automated tests and RAG quality benchmarks before reaching production.

```mermaid
flowchart LR
    Push["Git Push to main"] --> CI["Job 1: lint-and-test<br/>ruff + 75 pytest tests (71% cov)"]
    CI -->|"Pass"| Eval["Job 2: eval-gate<br/>Dry-Run + Live Golden Dataset"]
    Eval -->|"Faithfulness &ge; 0.80<br/>Relevance &ge; 0.75<br/>Correctness &ge; 0.75<br/>Guardrails = 100%"| CD["Job 3: deploy-cloud-run<br/>Cloud Build + Cloud Run"]
    CD --> Smoke["Health Smoke Check<br/>GET /api/v1/query/health"]
```

- **Strict Quality Gates ([ci.yml](.github/workflows/ci.yml), [run_benchmarks.py](backend/evals/run_benchmarks.py)):** Enforces `ruff` linting, `pytest` with `>= 60%` coverage (`75 passed`, `71%` actual), and RAG benchmarks over [golden_dataset.jsonl](backend/evals/datasets/golden_dataset.jsonl) covering grounded Q&A and out-of-scope refusal guardrails.
- **Zero-Touch Cloud Run Deployment ([Dockerfile](Dockerfile), [cloud_run.md](deploy/cloud_run.md)):** Builds a slim non-root container (`${PORT:-8000}`), injects secrets from GCP Secret Manager, deploys to **Google Cloud Run**, and verifies `/api/v1/query/health` before completing.

---

### Layer 5: Observability & Minimalist Web UI
Full-stack visibility from browser SSE telemetry to distributed LLM spans and cloud container logs.

```mermaid
flowchart LR
    User["User Browser<br/>(/chat SSE Stream)"] --> API["FastAPI Backend<br/>(RequestLoggingMiddleware)"]
    API --> Logs["Structured JSON Logs<br/>(Cloud Run Logging)"]
    API --> Langfuse["Langfuse v5 OTel<br/>(Spans, Tokens, Cost, Scores)"]
```

- **Langfuse v5 OpenTelemetry Tracing ([graph.py](backend/agent/graph.py)):** Captures per-node latency, prompt/completion token counts, itemized USD cost, and online relevance/faithfulness scores.
- **Structured Telemetry & UI ([frontend/index.html](frontend/index.html)):** Streams Markdown answers token-by-token over SSE with live stage indicators, expandable source citations, and per-query latency/token/cost badges.

---

## Visual Showcase & Production Proof

> Add screenshots in `docs/images/` and uncomment the image tags below to showcase live production evidence.

### 1. WorkspaceRAG Web UI (Live Q&A, Citations & Telemetry)
<!-- ![WorkspaceRAG Chat UI](docs/images/ui_chat.png) -->
*Clean monochrome chat interface displaying grounded Markdown answers, source document cards, and real-time latency/token/cost metrics.*

### 2. Google Cloud Run Observability Logs
<!-- ![Google Cloud Run Logs](docs/images/cloud_run_logs.png) -->
*Structured JSON logs in Google Cloud Logging showing request IDs, retrieval counts, Cohere rerank scores, and container health checks.*

### 3. LLM Observability Dashboard (Langfuse)
<!-- ![Langfuse Observability Dashboard](docs/images/langfuse_dashboard.png) -->
*End-to-end distributed traces in Langfuse capturing node-level latency, token economics, model failover, and evaluation scores.*

### 4. Automated CI/CD Pipeline (GitHub Actions)
<!-- ![GitHub Actions CI/CD Workflow](docs/images/github_actions_cicd.png) -->
*Three-stage gated workflow (`lint-and-test` &rarr; `eval-gate` &rarr; `deploy-cloud-run`) ensuring only verified builds ship to production.*

---

## Tech Stack

| Layer | Technology |
|---|---|
| **API & Streaming** | Python 3.11, FastAPI, Uvicorn, Server-Sent Events (SSE) |
| **Agent Orchestration** | LangGraph (`StateGraph`), Pydantic v2, `pydantic-settings` |
| **LLMs & Failover** | Google Gemini (`gemini-3-flash-preview`, `gemini-3.1-flash-lite-preview`), NVIDIA NIM (`nemotron-3.5-lightning-30b-a3b`) |
| **Embeddings & Reranking** | Google `models/gemini-embedding-001` (768d), Cohere `rerank-v3.5` |
| **Storage & Search** | PostgreSQL 16 (`pgvector` HNSW + GIN FTS), SQLite FTS5 + NumPy (fallback) |
| **Observability & Evals** | Langfuse v5 OTel, `structlog` JSON logs, custom LLM-as-a-Judge suite |
| **CI/CD & Cloud** | GitHub Actions, Docker, Google Cloud Build, Google Cloud Run, GCP Secret Manager |

---

## Quick Start

```bash
# 1. Start PostgreSQL (pgvector) + FastAPI API + Web UI
docker compose up -d

# 2. Open the Web UI
# http://localhost:8000/chat

# 3. Run linter, tests (75 passed, 71% coverage), and eval dry-run
docker compose exec -T api ruff check backend/
docker compose exec -T api pytest backend/tests/ --cov=backend --cov-report=term-missing -q
docker compose exec -T api python backend/evals/run_benchmarks.py --dry-run
```

For Google Cloud Run and GitHub Actions setup, see [deploy/cloud_run.md](deploy/cloud_run.md).
