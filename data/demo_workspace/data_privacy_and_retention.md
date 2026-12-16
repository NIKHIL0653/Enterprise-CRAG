# Data Privacy, Compliance & Retention Policy

## Access Control & Multi-Tenancy
WorkspaceRAG enforces **document-level Access Control Lists (ACLs)** synchronized from Google Drive sharing metadata (`allowed_emails` and `allowed_domain`).
- Permissions are evaluated **at the database query layer** before any chunk enters the Cohere reranker or LLM context window.
- Directly uploaded local files default to **owner-only visibility** (`allowed_emails = [owner_email]`) unless explicitly shared.

## PII Handling & Telemetry
- **Prompt & Response Tracing:** Langfuse traces capture `session_id`, `user_email`, token counts, and latency metrics.
- **Log Redaction:** Application logs (`structlog` JSON) must **never** log raw document body text, OAuth tokens, or API keys. Only `doc_id`, `chunk_count`, and `request_id` are emitted.
- **Third-Party Subprocessors:** Query text and top-5 relevant excerpts are transmitted over TLS 1.3 to **Google Gemini** (inference/embeddings) and **Cohere** (reranking) under zero-data-retention enterprise agreements.

## Retention & Deletion SLAs
| Data Store | Retention Period | Deletion Trigger |
|---|---|---|
| `documents` & `document_chunks` | Until source file is trashed/deleted | Immediate via Drive webhook or `DELETE` sync |
| `rag_query_cache` | Max **7 days** or until source edit | Automatic invalidation on document update |
| Application JSON Logs | **90 days** (cold archive 1 year) | Automated S3/GCS lifecycle policy |
| Employee Offboarding | **24 hours** from Okta deactivation | HRIS webhook revokes `user_email` access |
