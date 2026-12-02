# Enterprise-CRAG (WorkspaceRAG) — End-to-End System Architecture

## 1. Project Summary & Capabilities

**Enterprise-CRAG (WorkspaceRAG)** is a production-oriented **Corrective Retrieval-Augmented Generation (CRAG)** platform built over Google Workspace. Unlike basic "naive RAG" prototypes that embed text and blindly pass top-$k$ chunks to an LLM, Enterprise-CRAG implements a self-correcting state machine with multi-tier caching, hybrid lexical + semantic search, cross-encoder reranking, pre- and post-generation hallucination guards, distributed observability, and automated LLM-as-a-Judge evaluations.

### Core Features
- **Live Google Drive Synchronization & Reconciliation:** Crawls configured Google Drive folders (Google Docs, PDFs, Word `.docx`, Markdown, CSV, plain text), extracts sharing permissions (ACLs), and automatically removes stale/deleted Drive documents and chunks on re-sync.
- **Zero-Dependency Dual Storage Backend:** Runs on **PostgreSQL 16 + `pgvector`** in Docker/production and automatically falls back to an **Embedded Vector Store (SQLite FTS5 + NumPy)** when Postgres is unavailable (local dev or CI).
- **Two-Tier Semantic Query Cache:** Serves repeated queries via canonicalized SHA-256 exact match (`< 5ms`, zero API calls) and paraphrased queries via `pgvector` cosine distance (`<= 0.16`), with automatic invalidation when documents change.
- **Hybrid Search + Cross-Encoder Reranking:** Executes dense vector search and sparse BM25/FTS full-text search in parallel, merges candidates with **Reciprocal Rank Fusion (RRF, $k=60$)**, and refines top-15 candidates down to top-5 using **Cohere `rerank-v3.5`**.
- **Corrective RAG (CRAG) State Machine:** Built with **LangGraph**, featuring conversational intent bypass, multi-turn query condensation, batched relevance grading, plain-English structured synthesis, and a post-generation faithfulness verifier that routes ungrounded answers to a safe refusal fallback.
- **Distributed Observability & Token Economics:** Instruments every pipeline run with **Langfuse 5.2.0** OpenTelemetry traces, capturing per-node latency, prompt/completion tokens, itemized USD costs (LLM + embeddings + Cohere rerank), and attached evaluation scores.
- **Minimal Monochrome Web UI & CLI:** Single-page Vercel-style light-mode chat interface served directly by FastAPI at `/chat` with a fixed Knowledge Base sidebar, SSE streaming, inline citations, and a 1-click **Evaluations** dashboard, alongside a zero-dependency `cli.py`.
- **Two-Tier CI & Automated Evals:** Fast PR quality gates (`ruff`, `pytest --cov` $\ge 60\%$, hermetic `--dry-run` evals) and nightly/manual live LLM-as-a-Judge benchmarks (`Faithfulness`, `Answer Relevance`, `Answer Correctness`, `Context Hit Rate`).

---

## 2. End-to-End Architecture Overview

```mermaid
flowchart TD
    classDef ui fill:#fafafa,stroke:#111111,stroke-width:1.5px,color:#111111;
    classDef api fill:#ffffff,stroke:#111111,stroke-width:1.5px,color:#111111;
    classDef store fill:#f5f5f5,stroke:#666666,stroke-width:1.5px,color:#111111;
    classDef agent fill:#ffffff,stroke:#000000,stroke-width:2px,color:#000000;

    subgraph INGEST ["1. Ingestion & Sync Layer"]
        GDrive["Google Drive v3 / Docs v1 API"]:::ui
        Sync["SyncManager\n(Upsert + Stale Doc Deletion)"]:::api
        Parsers["Multi-Format Parsers\n(PDF, DOCX XML, CSV, MD)"]:::api
        Chunker["SemanticMarkdownChunker\n(512 tok / 50 overlap)"]:::api
        Embedder["GeminiEmbedder\n(768-d, RETRIEVAL_DOCUMENT)"]:::api

        GDrive -->|Fetch files & ACLs| Sync
        Sync --> Parsers --> Chunker --> Embedder
    end

    subgraph STORAGE ["2. Dual Storage & Cache Layer"]
        PG[("PostgreSQL 16 + pgvector\n• ivfflat cosine index\n• GIN tsvector FTS\n• GIN allowed_emails")]:::store
        SQLite[("EmbeddedVectorStore\n(SQLite FTS5 + NumPy)\nLocal / CI Fallback")]:::store
        Cache["QueryCacheManager\nT1: Canonical SHA-256\nT2: Cosine Distance <= 0.16"]:::store
    end

    Embedder -->|Transactional Upsert| PG
    Embedder -->|Fallback Upsert| SQLite
    Sync -.->|Invalidate on change/delete| Cache

    subgraph API_LAYER ["3. FastAPI Gateway (backend/main.py)"]
        Client["Web UI (/chat) & CLI (cli.py)"]:::ui
        Middleware["RequestLoggingMiddleware\n(X-Request-ID + Error Handlers)"]:::api
        QueryEP["POST /api/v1/query/ (SSE)"]:::api
        SyncEP["POST /api/v1/sync/*"]:::api
        EvalEP["GET/POST /api/v1/evals/*"]:::api

        Client -->|HTTP / SSE| Middleware
        Middleware --> QueryEP & SyncEP & EvalEP
    end

    QueryEP -->|1. Lookup| Cache
    Cache -->|HIT: Stream + Saved Cost| Client

    subgraph CRAG ["4. LangGraph CRAG State Machine"]
        Intent["intent_route_node\n(Greeting Bypass / Query Condensation)"]:::agent
        Retrieve["retrieve_node\n(Parallel Dense+Sparse RRF -> Cohere top-5)"]:::agent
        Grade["grade_relevance_node\n(1 Batched Gemini Call, >= 0.5)"]:::agent
        Generate["generate_answer_node\n(Sibling Merge + Plain-English Synthesis)"]:::agent
        Verify["verify_faithfulness_node\n(Claim Grounding Audit)"]:::agent
        Fallback["safe_fallback_node\n('Insufficient documentation')"]:::store

        Intent -->|Chitchat| Client
        Intent -->|Search| Retrieve
        Retrieve <-->|ACL-filtered query| PG
        Retrieve <-->|ACL-filtered fallback| SQLite
        Retrieve --> Grade
        Grade -->|Score >= 0.5| Generate
        Grade -->|Irrelevant| Fallback
        Generate --> Verify
        Verify -->|Faithful| QueryEP
        Verify -->|Hallucination| Fallback
        Fallback --> QueryEP
    end

    Cache -->|MISS| Intent
    QueryEP -.->|Async Write-Through| Cache
    CRAG -.->|OTel Trace + Usage + Scores| Langfuse["Langfuse 5.2.0 Cloud"]:::ui
```

---

## 3. Layer-by-Layer Deep Dive

### 3.1 Presentation Layer ([frontend/index.html](file:///c:/Users/nikhil/Projects/Enterprise-CRAG/frontend/index.html), [cli.py](file:///c:/Users/nikhil/Projects/Enterprise-CRAG/cli.py))
- **FastAPI-Served Single-Page App:** `backend/main.py` serves `frontend/index.html` directly at `/` and `/chat`. It uses Tailwind CSS (CDN) and `marked.js` in a pure monochrome light-mode layout (`#ffffff` canvas, `#fafafa` surfaces, `1px solid #eaeaea` hairline borders).
- **Fixed Knowledge Base Sidebar:** Displays live document inventory and chunk counts (`GET /api/v1/sync/documents`, `GET /api/v1/sync/status`), a **Sync Drive** trigger (`POST /api/v1/sync/full`), and the active **User Identity** (`user_email`) for ACL-scoped queries.
- **SSE Stream Consumption:** Reads `text/event-stream` chunks from `POST /api/v1/query/`, unescapes `\\n` markers back into Markdown newlines so lists and headings render cleanly via `marked.parse()`, and renders source citation cards + monospace telemetry (`latency`, `cache_hit`, `tokens`, `cost_usd`).
- **Evaluations View:** A top-bar `Chat | Evaluations` switcher loads `GET /api/v1/evals/latest` and triggers `POST /api/v1/evals/run`, presenting KPI cards and expandable question-by-question breakdowns for both engineers and non-technical reviewers.
- **Developer CLI (`cli.py`):** A Python standard-library-only CLI (`health`, `query`, `upload`, `docs`, `eval`) for terminal workflows and scripting.

---

### 3.2 API Gateway & Middleware Layer ([backend/main.py](file:///c:/Users/nikhil/Projects/Enterprise-CRAG/backend/main.py), [backend/api/](file:///c:/Users/nikhil/Projects/Enterprise-CRAG/backend/api/middleware.py))
- **Lifespan Dependency Injection:** On startup, `lifespan()` in `backend/main.py` initializes the database pool (falling back to `EmbeddedVectorStore` if Postgres is unreachable), runs idempotent DDL migrations, configures Gemini, Langfuse, Cohere, `GoogleDriveClient`, `SemanticMarkdownChunker`, `GeminiEmbedder`, `HybridRetriever`, `QueryCacheManager`, `SyncManager`, and compiles `WorkspaceRAGGraph`, attaching them to `app.state`.
- **Middleware & Error Handling (`middleware.py`):**
  - `RequestLoggingMiddleware` binds a unique `X-Request-ID` UUID to `structlog`, logs request start/completion/duration, and echoes `X-Request-ID` in response headers.
  - Global exception handlers map `WorkspaceRAGError` subclasses to structured JSON responses and prevent raw stack traces from leaking on unhandled `500` errors.
- **Endpoints:**
  - `POST /api/v1/query/` & `GET /api/v1/query/health` ([query.py](file:///c:/Users/nikhil/Projects/Enterprise-CRAG/backend/api/v1/query.py))
  - `POST /api/v1/sync/full`, `/incremental`, `/upload`, `/webhook`, `GET /status`, `/documents` ([sync.py](file:///c:/Users/nikhil/Projects/Enterprise-CRAG/backend/api/v1/sync.py))
  - `GET /api/v1/evals/latest`, `POST /api/v1/evals/run` ([evals.py](file:///c:/Users/nikhil/Projects/Enterprise-CRAG/backend/api/v1/evals.py))

---

### 3.3 Document Ingestion & Sync Pipeline ([backend/ingestion/](file:///c:/Users/nikhil/Projects/Enterprise-CRAG/backend/ingestion/sync_manager.py))
1. **Discovery & Auth (`google_drive_client.py`):** Uses a Google Service Account (`drive.readonly` scope) with blocking `googleapiclient` calls wrapped in `asyncio.to_thread()`. `get_all_files_in_folder()` performs BFS folder traversal ignoring trashed files (`trashed = false`); `get_file_permissions()` extracts `allowed_emails` and `allowed_domain`.
2. **Multi-Format Parsing (`parsers.py`):**
   - **Google Docs:** Exported as `text/plain`.
   - **PDF (`pypdf`):** Extracts per-page text with injected `## Page N` Markdown headers for page-level citations.
   - **Word (`.docx`):** Zero-dependency `zipfile` + `xml.etree.ElementTree` parser reading `word/document.xml` paragraphs and converting tables into GitHub Flavored Markdown tables.
   - **CSV:** Converts rows into GFM Markdown tables.
3. **Section-Aware Chunking (`chunker.py`):** `SemanticMarkdownChunker` splits text into sections by Markdown (`#`, `##`, `###`) or ALL-CAPS headings, then slides a `tiktoken` (`cl100k_base`) window of **512 tokens** with **50-token overlap** within each section. Each chunk receives a deterministic 16-char SHA-256 `chunk_id` (`doc_id|section_header|chunk_index`) and inherits parent ACLs.
4. **Asymmetric Embedding (`embedder.py`):** `GeminiEmbedder` embeds chunks in batches of 100 using `task_type="RETRIEVAL_DOCUMENT"` (and queries with `task_type="RETRIEVAL_QUERY"`) at **768 dimensions**.
5. **Persistence & Stale Reconciliation (`sync_manager.py`):**
   - `_upsert_to_db()` atomically updates `documents`, deletes old chunks for `doc_id`, and bulk-inserts new chunks inside a transaction.
   - `_delete_stale_documents()` compares DB records against active Drive file IDs and deletes any removed/trashed/unshared Drive documents (cascading to `document_chunks` and FTS5).
   - Whenever documents are upserted or deleted, `QueryCacheManager.invalidate_for_docs()` clears stale cached answers.

---

### 3.4 Storage & Two-Tier Caching Layer ([backend/services/](file:///c:/Users/nikhil/Projects/Enterprise-CRAG/backend/services/database.py))
- **PostgreSQL 16 Schema (`database.py`):** Migrations run under a PostgreSQL advisory lock (`pg_advisory_lock(71423891)`) to prevent multi-worker race conditions:
  - `documents`: Document metadata, owner, `allowed_emails TEXT[]`, `allowed_domain TEXT`.
  - `document_chunks`: Chunk text, `embedding vector(768)` indexed with **`ivfflat (vector_cosine_ops, lists = 100)`**, `GIN` index on `to_tsvector('english', content)`, `GIN` index on `allowed_emails`, and `ON DELETE CASCADE` foreign key to `documents`.
  - `rag_query_cache`: Cached answers, citations (`JSONB`), token counts, `query_hash` B-tree index, and `embedding vector(768)` `ivfflat` index.
- **Embedded Local Store (`embedded_store.py`):** SQLite + `FTS5` (`porter unicode61` tokenizer for BM25) + NumPy `float32` cosine similarity, providing identical hybrid search, ACL checks, and two-tier caching without Docker.
- **Two-Tier Semantic Cache (`cache.py`):**
  1. **Tier 1 (Exact Canonical Hash):** `_canonical_normalize()` lowercases, strips punctuation, removes conversational prefixes (`what is`, `explain`, `tell me about`, etc.) and articles (`a`, `an`, `the`), and hashes `user_email:canonical_query` with SHA-256. Hits return in `< 5ms` with zero embedding or LLM calls.
  2. **Tier 2 (Semantic Vector Match):** On a Tier-1 miss, embeds the query and searches `rag_query_cache` scoped by `user_email` for cosine distance `< 0.16` ($\ge 84\%$ similarity). Cache hits stream immediately and report `tokens_saved` and `cost_saved_usd`.
  3. **Write-Through:** On a cache miss, `query.py` schedules `cache_manager.store(...)` via `asyncio.create_task` so it never blocks the user's SSE stream.

---

### 3.5 Retrieval & Reranking Layer ([backend/retrieval/](file:///c:/Users/nikhil/Projects/Enterprise-CRAG/backend/retrieval/hybrid_retriever.py))
1. **Parallel Hybrid Search (`hybrid_retriever.py`):** Embeds `standalone_question` once, then runs `_dense_search()` (`<=>` cosine distance) and `_sparse_search()` (`to_tsvector` / `plainto_tsquery` `ts_rank`) **concurrently** via `asyncio.gather()`, fetching top-15 candidates from each with optional `doc_ids` and metadata (`mime_type`, `owner_email`) filters.
2. **Reciprocal Rank Fusion (RRF):** Merges both ranked lists using:
   $$\text{RRF}(d) = \sum_{L \in \{\text{dense}, \text{sparse}\}} \frac{1}{60 + r_L(d)}$$
   producing the top-15 fused candidates.
3. **Cross-Encoder Reranking (`reranker.py`):** `CohereReranker` sends the 15 candidate chunks to Cohere **`rerank-v3.5`**, scoring query-document pairs jointly and returning the top-5 highest-signal chunks.

---

### 3.6 Prompt Handling & Agentic CRAG Pipeline ([backend/agent/](file:///c:/Users/nikhil/Projects/Enterprise-CRAG/backend/agent/graph.py))
`WorkspaceRAGGraph` compiles a LangGraph `StateGraph` over `RAGState`:
1. **`intent_route_node`:**
   - **Conversational Fast-Path:** If `history` is empty and the input matches greeting/chitchat patterns (`hi`, `thanks`, `who are you`, etc.), returns an instant reply and skips retrieval/LLMs.
   - **Query Condensation:** If `history` is present, Gemini rewrites follow-up questions (resolving pronouns like *"it"*, *"that"*) using the last 4 turns into a `standalone_question` for retrieval.
2. **`retrieve_node`:** Runs `HybridRetriever.retrieve(top_k=15)` $\rightarrow$ `CohereReranker.rerank(top_n=5)`.
3. **`grade_relevance_node`:** Evaluates all 5 reranked chunks in **a single batched Gemini JSON call** (reducing LLM calls per query from 5 to 1). Requires at least one relevant chunk with `max(score) >= 0.5`; otherwise routes to `safe_fallback_node`.
4. **`generate_answer_node`:**
   - **Sibling Merging (`_build_context`):** Sorts relevant chunks by `(doc_id, chunk_index)` and stitches contiguous chunks from the same document section so sentences aren't fragmented across chunk boundaries.
   - **Structured Plain-English Synthesis:** Prompts Gemini to explain concepts in plain, accessible English (rather than copying dense jargon verbatim), leading with a 1–2 sentence summary followed by bold-lead-in bullet points, and injects up to 4 prior turns under `### Prior Conversation`.
   - **Post-Processing:** Extracts structured `Citation` objects and strips raw inline `[Doc: ...]` tags and LaTeX artifacts.
5. **`verify_faithfulness_node`:** Audits every factual claim in the generated answer against the merged context (`{"faithful": true/false, "score": 0.0-1.0, "issues": [...]}`). If `faithful` is `false`, routes to `safe_fallback_node` rather than returning a hallucination.
6. **Rate-Limit Resilience:** `_gemini_generate_with_usage()` implements exponential backoff (`2s, 4s, 8s`) on `429` / `ResourceExhausted` responses.

---

### 3.7 Observability, Cost Economics & Evaluation Layer
- **Langfuse 5.2.0 Tracing (`graph.py`, `nodes.py`):** Every query opens a root `workspace-rag-pipeline` span tagged with `model`, `session_id`, `environment` (`ci`/`local`), and `git_sha`. Child `generation` spans record prompt/output and Gemini `usage_metadata` token counts. `final_state["trace_id"]` captures `langfuse.get_current_trace_id()` so evaluation scores attach directly to the exact OTel trace.
- **Itemized Cost Tracking (`core/cost.py`):** Computes USD spend across Gemini input/output tokens, query embedding tokens, and Cohere rerank calls.
- **Aligned Demo Corpus & LLM-as-a-Judge (`data/demo_workspace/`, `run_benchmarks.py`):**
  - 4 realistic enterprise Markdown documents (`remote_work_policy.md`, `engineering_onboarding.md`, `security_incident_response.md`, `product_strategy_okrs.md`) paired with 15 aligned test cases in `golden_dataset.jsonl` (12 grounded + 3 `negative_fallback` guardrail checks).
  - Live runs score **Faithfulness**, **Answer Relevance**, **Answer Correctness**, and **Context Hit Rate** using Gemini-as-a-Judge (with paced execution and `429` backoff) and push scores to Langfuse via `create_score()`.
- **Two-Tier CI (`.github/workflows/`):**
  - `ci.yml` (every push/PR): `ruff check backend/`, `pytest --cov=backend` (enforcing $\ge 60\%$ coverage), and `run_benchmarks.py --dry-run`.
  - `evals.yml` (nightly / manual): Runs `run_benchmarks.py --mode direct --ingest-dir data/demo_workspace` in-process using `EmbeddedVectorStore`, uploads `eval-scorecard` artifact, and pushes traces/scores to Langfuse.

---

## 4. Architectural Choices & Trade-Offs ("Why This, Not That?")

| Decision | Chosen Approach | Alternative Not Chosen | Why This Is Better |
|---|---|---|---|
| **Orchestration** | **LangGraph `StateGraph`** | Linear LangChain chain | Explicit conditional routing (`intent_route` $\rightarrow$ `grade_relevance` $\rightarrow$ `verify_faithfulness` $\rightarrow$ `safe_fallback`) makes guardrails deterministic, inspectable, and testable per node. |
| **Retrieval** | **Hybrid Dense + BM25 (RRF $k=60$)** | Vector-only search | Dense embeddings capture semantics while BM25 catches exact acronyms, error codes, and numbers (`$1,500`, `SEV-1`, `99.95%`). RRF merges both without needing score calibration. |
| **Precision Filtering** | **Cohere `rerank-v3.5` (15 $\rightarrow$ 5)** | Top-5 from bi-encoder alone | Bi-encoders embed query and chunk independently; a cross-encoder attends across both simultaneously, sharply reducing context noise before LLM grading. |
| **Relevance Grading** | **1 Batched Gemini Call** | 5 parallel per-chunk LLM calls | Cuts LLM calls per query by 57% (7 $\rightarrow$ 3), reducing latency and preventing `429` rate-limit exhaustion under concurrent evals. |
| **Vector Database** | **PostgreSQL 16 + `pgvector` + SQLite Fallback** | Standalone vector DB (Pinecone/Qdrant) | Keeping vectors, FTS (`tsvector`), relational `documents`, ACL arrays, and `rag_query_cache` in Postgres guarantees ACID transactions and single-query ACL enforcement, while SQLite+NumPy enables zero-Docker CI and local runs. |
| **Caching** | **Two-Tier (Canonical SHA-256 + Semantic Vector)** | Exact-match Redis only | Canonicalization resolves minor phrasing differences in `< 5ms` with zero API calls; Tier-2 semantic lookup catches paraphrased queries ($\ge 84\%$ similarity). |
| **Streaming** | **SSE with `\\n` Escaping** | Raw token splits or polling | Escaping `\n` across `data:` frames preserves Markdown headings and bullet lists during streaming while remaining compatible with line-based SSE parsers. |
| **Frontend** | **FastAPI-Served HTML/Tailwind SPA (`/chat`)** | Separate Streamlit container | Eliminates a second container/runtime, gives full control over monochrome styling, and keeps chat + fixed Knowledge Base sidebar + Evaluations in one lightweight deployment. |
| **Evaluations** | **Gemini LLM-as-a-Judge + `--dry-run` CI** | Word-overlap heuristics only | Word-overlap penalizes plain-English synthesis; LLM-as-a-Judge accurately scores semantic faithfulness and correctness while `--dry-run` keeps PR CI free and deterministic. |
