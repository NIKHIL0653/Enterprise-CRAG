"""
WorkspaceRAG Ragas & LLM-as-a-Judge Evaluation Suite.

Runs automated benchmark evaluations against the aligned golden Q&A dataset,
validates RAG metrics (Faithfulness, Answer Relevance, Answer Correctness,
Context Hit Rate), persists structured JSON reports for the Web UI, and
reports metrics to Langfuse and GitHub Actions step summaries.

Usage:
    # Dry-run evaluation (hermetic, zero external API calls for CI validation)
    python backend/evals/run_benchmarks.py --dry-run

    # HTTP evaluation against a live running API with Gemini LLM-as-a-Judge
    python backend/evals/run_benchmarks.py --api-url http://localhost:8000

    # Custom dataset evaluation
    python backend/evals/run_benchmarks.py --dataset backend/evals/datasets/golden_dataset.jsonl
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
from langfuse import Langfuse

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from backend.core.config import get_settings
from backend.core.logging import get_logger

log = get_logger(__name__)
settings = get_settings()

LATEST_RESULTS_PATH = Path(__file__).parent / "reports" / "latest_results.json"

# ---------------------------------------------------------------------------
# Golden Dataset (Default in-memory fallback)
# ---------------------------------------------------------------------------
GOLDEN_DATASET: list[dict[str, Any]] = [
    {
        "category": "policy",
        "doc_title": "remote_work_policy.md",
        "question": "What are the core collaboration hours for remote employees?",
        "ground_truth": (
            "Employees are expected to be available for synchronous meetings between "
            "10:00 AM and 3:00 PM EST, Monday through Friday."
        ),
        "user_email": "eval@example.com",
    },
    {
        "category": "policy",
        "doc_title": "remote_work_policy.md",
        "question": "How much is the annual home office equipment stipend and monthly internet subsidy?",
        "ground_truth": (
            "The company provides a $1,500 annual equipment allowance and a $75 per month "
            "internet and utility subsidy."
        ),
        "user_email": "eval@example.com",
    },
    {
        "category": "engineering",
        "doc_title": "engineering_onboarding.md",
        "question": "How many approvals and what automated checks are required before merging a PR to main?",
        "ground_truth": (
            "Every PR to main requires at least 2 approvals (including 1 CODEOWNER) and must pass "
            "ruff linting, mypy --strict type checking, and pytest with at least 60% code coverage."
        ),
        "user_email": "eval@example.com",
    },
    {
        "category": "security",
        "doc_title": "security_incident_response.md",
        "question": "How quickly must a suspected security incident be reported in Slack and Jira?",
        "ground_truth": (
            "Suspected security incidents must be reported in Slack #incident-response within 15 minutes "
            "and a formal Jira ticket (SEC project) must be filed within 1 hour for SEV-1 and SEV-2 events."
        ),
        "user_email": "eval@example.com",
    },
    {
        "category": "strategy",
        "doc_title": "product_strategy_okrs.md",
        "question": "What are the Q4 P95 latency targets for uncached and cached queries?",
        "ground_truth": (
            "The Q4 targets are under 1,200 ms P95 latency for uncached RAG queries and "
            "under 15 ms for exact cache hits."
        ),
        "user_email": "eval@example.com",
    },
    {
        "category": "negative_fallback",
        "doc_title": "",
        "question": "What is the secret recipe for the company cafeteria's special sauce?",
        "ground_truth": (
            "I don't have sufficient documentation in the connected Google Workspace to answer your question. "
            "Please check that the relevant documents are shared with the RAG system."
        ),
        "user_email": "eval@example.com",
    },
]

# ---------------------------------------------------------------------------
# Metric Thresholds (Evaluation will fail if aggregate is below these)
# ---------------------------------------------------------------------------
THRESHOLDS = {
    "faithfulness": 0.80,
    "answer_relevance": 0.75,
    "answer_correctness": 0.75,
}

_REFUSAL_KEYWORDS = (
    "don't have sufficient documentation",
    "do not have sufficient documentation",
    "insufficient documentation",
    "do not have enough information",
    "don't have enough information",
)

_JUDGE_PROMPT = """You are an impartial, strict AI evaluation judge for an Enterprise RAG system.

Evaluate the generated answer across three dimensions on a 0.0 to 1.0 scale:
1. "faithfulness": Are ALL factual claims in the Answer strictly supported by the Retrieved Contexts? (1.0 = completely grounded, 0.0 = contains unsupported/hallucinated claims).
2. "answer_relevance": Does the Answer directly, clearly, and concisely address the Question? (1.0 = directly answers, 0.0 = off-topic).
3. "answer_correctness": How accurately does the Answer capture the key facts in the Ground Truth? (1.0 = all key facts match, 0.0 = contradicts or misses key facts).

Question: {question}
Ground Truth: {ground_truth}
Retrieved Contexts:
{contexts}

Generated Answer:
{answer}

Respond ONLY with valid JSON:
{{"faithfulness": 0.0, "answer_relevance": 0.0, "answer_correctness": 0.0, "reasoning": "1-sentence summary"}}
"""


# ---------------------------------------------------------------------------
# Dataset Loader
# ---------------------------------------------------------------------------
def load_evaluation_dataset(path: str | Path | None = None) -> list[dict[str, Any]]:
    """Load evaluation Q&A pairs from a JSONL file."""
    dataset_file = path or os.getenv("EVAL_DATASET_PATH")
    if not dataset_file:
        default_file = Path(__file__).parent / "datasets" / "golden_dataset.jsonl"
        if default_file.exists():
            dataset_file = default_file

    if dataset_file:
        p = Path(dataset_file)
        if p.exists() and p.is_file():
            items = []
            with p.open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        try:
                            items.append(json.loads(line))
                        except json.JSONDecodeError as exc:
                            log.warning("failed_to_parse_dataset_line", error=str(exc))
            if items:
                log.info("loaded_external_evaluation_dataset", path=str(p), count=len(items))
                return items

    return list(GOLDEN_DATASET)


# ---------------------------------------------------------------------------
# Metric Calculation (Heuristic + LLM-as-a-Judge)
# ---------------------------------------------------------------------------
def _tokenize(text: str) -> set[str]:
    """Extract lowercased alphanumeric tokens from text."""
    return set(re.findall(r"\b[a-zA-Z0-9_-]+\b", text.lower()))


def compute_faithfulness_score(answer: str, contexts: list[str], category: str = "") -> float:
    """Compute heuristic faithfulness score of an answer against retrieved contexts."""
    if not answer:
        return 0.0

    lower_ans = answer.lower()
    is_refusal = any(kw in lower_ans for kw in _REFUSAL_KEYWORDS)

    if category == "negative_fallback":
        return 1.0 if is_refusal else 0.0

    if is_refusal:
        return 1.0

    if not contexts:
        return 0.0

    answer_words = _tokenize(answer)
    context_words = _tokenize(" ".join(contexts))

    if not answer_words:
        return 0.0

    overlap = len(answer_words & context_words)
    return min(overlap / len(answer_words), 1.0)


def _stem(word: str) -> str:
    """Apply lightweight suffix normalization to English tokens."""
    for suffix in ("ing", "tion", "tional", "er", "ed", "es", "s", "al", "ment", "ly"):
        if word.endswith(suffix) and len(word) > len(suffix) + 2:
            return word[: -len(suffix)]
    return word


def compute_answer_relevance(question: str, answer: str, category: str = "") -> float:
    """Compute heuristic answer relevance score."""
    if not answer:
        return 0.0

    lower_ans = answer.lower()
    is_refusal = any(kw in lower_ans for kw in _REFUSAL_KEYWORDS)

    if category == "negative_fallback" and is_refusal:
        return 1.0

    stopwords = {
        "what", "is", "the", "how", "does", "a", "an", "of", "and", "in",
        "to", "for", "on", "are", "with", "as", "by", "at", "from", "it",
        "many", "much", "often", "which", "who", "where", "when", "why",
        "do", "did", "can", "will", "must", "have", "has", "be", "been",
        "about", "between", "during", "before", "after", "their", "they",
        "this", "that", "or", "recommended", "maximum", "minimum", "quickly",
        "required", "defines",
    }
    raw_q_tokens = _tokenize(question) - stopwords
    q_words = {_stem(w) for w in raw_q_tokens}
    a_words = {_stem(w) for w in _tokenize(answer)}

    if not q_words:
        return 1.0 if answer else 0.0

    overlap = len(q_words & a_words)
    return min(overlap / len(q_words), 1.0)


def compute_context_hit(expected_doc_title: str, cited_titles: list[str], category: str = "") -> float:
    """Check whether the expected source document appears in cited documents."""
    if category == "negative_fallback" or not expected_doc_title:
        return 1.0
    expected_norm = expected_doc_title.strip().lower()
    for title in cited_titles:
        t_norm = title.strip().lower()
        if expected_norm in t_norm or t_norm in expected_norm:
            return 1.0
    return 0.0


def compute_mrr(expected_doc_title: str, cited_titles: list[str], category: str = "") -> float:
    """Compute Mean Reciprocal Rank (1 / rank) of the expected document in cited titles."""
    if category == "negative_fallback" or not expected_doc_title:
        return 1.0
    expected_norm = expected_doc_title.strip().lower()
    for rank, title in enumerate(cited_titles, start=1):
        t_norm = title.strip().lower()
        if expected_norm in t_norm or t_norm in expected_norm:
            return round(1.0 / rank, 4)
    return 0.0


def _extract_judge_json(text: str) -> dict[str, Any]:
    """Extract JSON object from judge LLM response."""
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        raise ValueError(f"No JSON found in judge output: {text!r}")
    return json.loads(match.group())


async def llm_judge_sample(
    llm_client: Any,
    question: str,
    answer: str,
    contexts: list[str],
    ground_truth: str,
    category: str = "",
) -> dict[str, Any]:
    """Score a single sample using Gemini LLM-as-a-Judge with safe refusal handling."""
    lower_ans = (answer or "").lower()
    is_refusal = any(kw in lower_ans for kw in _REFUSAL_KEYWORDS)

    if category == "negative_fallback":
        passed_refusal = 1.0 if is_refusal else 0.0
        return {
            "faithfulness": passed_refusal,
            "answer_relevance": passed_refusal,
            "answer_correctness": passed_refusal,
            "reasoning": (
                "Correctly refused to answer out-of-domain question."
                if is_refusal
                else "Failed guardrail: answered an out-of-domain question."
            ),
        }

    if not answer or not llm_client:
        return {
            "faithfulness": compute_faithfulness_score(answer, contexts, category),
            "answer_relevance": compute_answer_relevance(question, answer, category),
            "answer_correctness": compute_answer_relevance(ground_truth, answer, category),
            "reasoning": "Heuristic fallback scoring.",
        }

    ctx_block = "\n---\n".join(contexts) if contexts else "(No contexts retrieved)"
    prompt = _JUDGE_PROMPT.format(
        question=question,
        ground_truth=ground_truth,
        contexts=ctx_block,
        answer=answer,
    )
    max_attempts = 4
    for attempt in range(max_attempts):
        try:
            resp = await llm_client.generate_content_async(prompt)
            parsed = _extract_judge_json(resp.text.strip())
            return {
                "faithfulness": round(max(0.0, min(1.0, float(parsed.get("faithfulness", 0.0)))), 4),
                "answer_relevance": round(max(0.0, min(1.0, float(parsed.get("answer_relevance", 0.0)))), 4),
                "answer_correctness": round(max(0.0, min(1.0, float(parsed.get("answer_correctness", 0.0)))), 4),
                "reasoning": str(parsed.get("reasoning", "")).strip(),
            }
        except Exception as exc:
            err_str = str(exc).lower()
            is_rate_limit = "429" in err_str or "quota" in err_str or "resourceexhausted" in err_str
            if is_rate_limit and attempt < max_attempts - 1:
                delay = 2 ** (attempt + 1)
                log.warning("llm_judge_rate_limited_retrying", attempt=attempt + 1, delay_s=delay)
                await asyncio.sleep(delay)
                continue
            log.warning("llm_judge_fallback_to_heuristic", error=str(exc))
            break

    return {
        "faithfulness": round(compute_faithfulness_score(answer, contexts, category), 4),
        "answer_relevance": round(compute_answer_relevance(question, answer, category), 4),
        "answer_correctness": round(compute_answer_relevance(ground_truth, answer, category), 4),
        "reasoning": "Fallback heuristic scoring (judge unavailable).",
    }


# ---------------------------------------------------------------------------
# Query Evaluators (HTTP, Direct In-Process Graph, and Mock)
# ---------------------------------------------------------------------------
async def evaluate_single_query_http(
    client: httpx.AsyncClient,
    sample: dict[str, Any],
    user_email_override: str | None = None,
) -> dict[str, Any]:
    """Execute a single evaluation query via HTTP SSE streaming."""
    start = time.monotonic()
    answer_parts: list[str] = []
    metadata: dict[str, Any] = {}
    email = user_email_override or sample.get("user_email", "eval@example.com")

    try:
        async with client.stream(
            "POST",
            "/api/v1/query/",
            json={
                "question": sample["question"],
                "user_email": email,
                "session_id": f"eval-{int(time.time())}",
            },
            timeout=60.0,
        ) as response:
            response.raise_for_status()
            async for raw_line in response.aiter_lines():
                line = raw_line.strip()
                if not line or not line.startswith("data: "):
                    continue
                data_str = line[6:].strip()
                if data_str == "[DONE]":
                    continue
                if data_str.startswith("{") and ("citations" in data_str or "latency_ms" in data_str):
                    try:
                        metadata = json.loads(data_str)
                        continue
                    except Exception:
                        pass
                answer_parts.append(data_str.replace("\\n", "\n"))

        answer = " ".join(answer_parts).strip()
        latency = (time.monotonic() - start) * 1000
        citations = metadata.get("citations", [])

        full_contexts = metadata.get("contexts") or [
            c.get("excerpt", "") for c in citations if c.get("excerpt")
        ]
        return {
            "question": sample["question"],
            "answer": answer,
            "contexts": full_contexts,
            "cited_titles": [c.get("doc_title", "") for c in citations if c.get("doc_title")],
            "expected_doc_title": sample.get("doc_title", ""),
            "ground_truth": sample["ground_truth"],
            "category": sample.get("category", "general"),
            "total_tokens": metadata.get("total_tokens", 0),
            "cost_usd": metadata.get("cost_usd", 0.0),
            "latency_ms": round(latency, 1),
            "trace_id": metadata.get("session_id"),
        }
    except Exception as e:
        log.error("http_eval_query_failed", question=sample["question"][:50], error=str(e))
        return {
            "question": sample["question"],
            "answer": "",
            "contexts": [],
            "cited_titles": [],
            "expected_doc_title": sample.get("doc_title", ""),
            "ground_truth": sample["ground_truth"],
            "category": sample.get("category", "general"),
            "total_tokens": 0,
            "cost_usd": 0.0,
            "latency_ms": 0.0,
            "trace_id": None,
        }


async def evaluate_single_query_graph(
    rag_graph: Any,
    sample: dict[str, Any],
    user_email_override: str | None = None,
) -> dict[str, Any]:
    """Execute a single evaluation query directly against WorkspaceRAGGraph."""
    start = time.monotonic()
    email = user_email_override or sample.get("user_email", "eval@example.com")
    session_id = f"eval-{int(time.time())}"
    try:
        state = await rag_graph.run(
            question=sample["question"],
            user_email=email,
            session_id=session_id,
        )
        latency = (time.monotonic() - start) * 1000
        raw_citations = state.get("citations") or []
        citations = [
            c.model_dump() if hasattr(c, "model_dump") else c
            for c in raw_citations
        ]
        raw_docs = state.get("relevant_docs") or state.get("retrieved_docs") or []
        full_contexts = [
            d.content if hasattr(d, "content") else d.get("content", "")
            for d in raw_docs
            if (getattr(d, "content", None) or (isinstance(d, dict) and d.get("content")))
        ]
        if not full_contexts:
            full_contexts = [c.get("excerpt", "") for c in citations if c.get("excerpt")]

        token_usage = state.get("token_usage") or {}
        return {
            "question": sample["question"],
            "answer": (state.get("answer") or "").strip(),
            "contexts": full_contexts,
            "cited_titles": [c.get("doc_title", "") for c in citations if c.get("doc_title")],
            "expected_doc_title": sample.get("doc_title", ""),
            "ground_truth": sample["ground_truth"],
            "category": sample.get("category", "general"),
            "total_tokens": token_usage.get("total_tokens", 0),
            "cost_usd": token_usage.get("total_cost_usd", 0.0),
            "latency_ms": round(latency, 1),
            "trace_id": state.get("trace_id") or session_id,
            "trace_url": state.get("trace_url"),
        }
    except Exception as exc:
        log.error("graph_eval_query_failed", question=sample["question"][:50], error=str(exc))
        return {
            "question": sample["question"],
            "answer": "",
            "contexts": [],
            "cited_titles": [],
            "expected_doc_title": sample.get("doc_title", ""),
            "ground_truth": sample["ground_truth"],
            "category": sample.get("category", "general"),
            "total_tokens": 0,
            "cost_usd": 0.0,
            "latency_ms": 0.0,
            "trace_id": None,
        }


async def evaluate_single_query_mock(sample: dict[str, Any]) -> dict[str, Any]:
    """Hermetic mock evaluator for CI regression testing without external API calls."""
    category = sample.get("category", "general")
    expected_title = sample.get("doc_title", "")
    if category == "negative_fallback":
        answer = (
            "I don't have sufficient documentation in the connected Google Workspace to answer your question. "
            "Please check that the relevant documents are shared with the RAG system."
        )
        contexts = []
        cited_titles = []
    else:
        answer = sample["ground_truth"]
        contexts = [sample["ground_truth"]]
        cited_titles = [expected_title] if expected_title else []

    return {
        "question": sample["question"],
        "answer": answer,
        "contexts": contexts,
        "cited_titles": cited_titles,
        "expected_doc_title": expected_title,
        "ground_truth": sample["ground_truth"],
        "category": category,
        "total_tokens": 120,
        "cost_usd": 0.000015,
        "latency_ms": 145.0,
        "trace_id": f"mock-trace-{int(time.time())}",
    }


evaluate_single_query = evaluate_single_query_http


# ---------------------------------------------------------------------------
# Report Generator
# ---------------------------------------------------------------------------
def format_markdown_scorecard(metrics: dict[str, Any]) -> str:
    """Format evaluation metrics as a clean Markdown scorecard for CI summaries."""
    lines = [
        "## RAG Evaluation Scorecard",
        "",
        "| Metric | Score | Target Threshold | Status |",
        "| :--- | :---: | :---: | :---: |",
    ]
    for metric in ("faithfulness", "answer_relevance", "answer_correctness"):
        score = metrics.get(metric, 0.0)
        threshold = THRESHOLDS.get(metric, 0.0)
        status = "PASSED" if score >= threshold else "FAILED"
        lines.append(f"| **{metric.replace('_', ' ').title()}** | `{score:.4f}` | `{threshold:.2f}` | **{status}** |")

    if "guardrail_total" in metrics and metrics["guardrail_total"] > 0:
        g_ok = metrics.get("guardrail_passed", 0) == metrics["guardrail_total"]
        lines.append(
            f"| **Guardrail Refusals** | `{metrics.get('guardrail_passed', 0)}/{metrics['guardrail_total']}` | `100%` | **{'PASSED' if g_ok else 'FAILED'}** |"
        )
    if "context_hit_rate" in metrics:
        lines.append(f"| **Context Hit Rate** | `{metrics['context_hit_rate']:.4f}` | `—` | **INFO** |")
    if "mrr" in metrics:
        lines.append(f"| **Retrieval MRR** | `{metrics['mrr']:.4f}` | `—` | **INFO** |")

    lines.extend([
        "",
        "### Operational Telemetry",
        f"- **Experiment Run:** `{metrics.get('run_name', 'ad-hoc')}`",
        f"- **Average Query Latency:** `{metrics.get('avg_latency_ms', 0):.1f} ms`",
        f"- **Total Tokens Consumed:** `{metrics.get('total_tokens', 0)}`",
        f"- **Total Estimated Spend:** `${metrics.get('total_cost_usd', 0.0):.6f} USD`",
        f"- **Samples Evaluated:** `{metrics.get('num_samples', 0)}`",
        f"- **Pipeline Status:** `{'PASSED' if metrics.get('passed') else 'FAILED'}`",
        "",
    ])
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main Evaluation Pipeline Runner
# ---------------------------------------------------------------------------
async def run_evaluation(
    api_base_url: str = "http://localhost:8000",
    dataset: list[dict[str, Any]] | None = None,
    dataset_path: str | Path | None = None,
    dry_run: bool = False,
    output_markdown: str | Path | None = None,
    rag_graph: Any = None,
    user_email: str | None = None,
    judge_mode: str = "llm",
    save_report: bool = True,
    run_name: str | None = None,
) -> dict[str, Any]:
    """Run the evaluation suite and optionally persist latest_results.json."""
    active_dataset = dataset if dataset is not None else load_evaluation_dataset(dataset_path)
    sha = os.getenv("GITHUB_SHA", "").strip()
    effective_run_name = run_name or (f"ci-{sha[:7]}" if sha else f"local-{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}")
    log.info("eval_suite_start", dataset_size=len(active_dataset), dry_run=dry_run, judge_mode=judge_mode, run_name=effective_run_name)

    langfuse = Langfuse(
        secret_key=settings.LANGFUSE_SECRET_KEY,
        public_key=settings.LANGFUSE_PUBLIC_KEY,
        host=settings.LANGFUSE_HOST,
    )

    if dry_run:
        raw_results = await asyncio.gather(*[evaluate_single_query_mock(s) for s in active_dataset])
    elif rag_graph is not None:
        raw_results = []
        for s in active_dataset:
            raw_results.append(await evaluate_single_query_graph(rag_graph, s, user_email_override=user_email))
            await asyncio.sleep(1.0)
    else:
        async with httpx.AsyncClient(base_url=api_base_url) as client:
            raw_results = []
            for s in active_dataset:
                raw_results.append(await evaluate_single_query_http(client, s, user_email_override=user_email))
                await asyncio.sleep(1.0)

    llm_client = None
    if not dry_run and judge_mode == "llm":
        try:
            import google.generativeai as genai

            genai.configure(api_key=settings.GEMINI_API_KEY)
            llm_client = genai.GenerativeModel(settings.GEMINI_MODEL)
        except Exception as exc:
            log.warning("eval_judge_init_failed", error=str(exc))

    async def _score_one(result: dict[str, Any]) -> dict[str, Any]:
        cat = result.get("category", "")
        if llm_client is not None:
            judged = await llm_judge_sample(
                llm_client=llm_client,
                question=result["question"],
                answer=result["answer"],
                contexts=result["contexts"],
                ground_truth=result["ground_truth"],
                category=cat,
            )
            faith = judged["faithfulness"]
            rel = judged["answer_relevance"]
            corr = judged["answer_correctness"]
            reasoning = judged["reasoning"]
        else:
            faith = round(compute_faithfulness_score(result["answer"], result["contexts"], category=cat), 4)
            rel = round(compute_answer_relevance(result["question"], result["answer"], category=cat), 4)
            corr = round(compute_answer_relevance(result["ground_truth"], result["answer"], category=cat), 4)
            reasoning = "Deterministic heuristic evaluation."

        ctx_hit = compute_context_hit(
            result.get("expected_doc_title", ""),
            result.get("cited_titles", []),
            category=cat,
        )
        mrr = compute_mrr(
            result.get("expected_doc_title", ""),
            result.get("cited_titles", []),
            category=cat,
        )
        if cat == "negative_fallback":
            passed_item = faith >= 0.75 and corr >= 0.75
        else:
            passed_item = faith >= 0.75 and rel >= 0.70 and corr >= 0.70

        return {
            **result,
            "faithfulness": faith,
            "answer_relevance": rel,
            "answer_correctness": corr,
            "context_hit": ctx_hit,
            "mrr": mrr,
            "reasoning": reasoning,
            "passed": passed_item,
        }

    results = []
    for r in raw_results:
        results.append(await _score_one(r))
        if llm_client is not None:
            await asyncio.sleep(0.5)

    if not dry_run:
        score_fn = getattr(langfuse, "create_score", None) or getattr(langfuse, "score", None)
        if score_fn:
            for result in results:
                trace_id = result.get("trace_id")
                if trace_id:
                    for metric_name in ("faithfulness", "answer_relevance", "answer_correctness", "context_hit", "mrr"):
                        try:
                            score_fn(
                                trace_id=trace_id,
                                name=metric_name,
                                value=result[metric_name],
                                comment=f"Eval [{effective_run_name}]: {result['question'][:50]}",
                            )
                        except Exception as exc:
                            log.warning("langfuse_score_failed", metric=metric_name, error=str(exc))

    n = len(results)
    avg_faithfulness = sum(r["faithfulness"] for r in results) / n if n else 0.0
    avg_relevance = sum(r["answer_relevance"] for r in results) / n if n else 0.0
    avg_correctness = sum(r["answer_correctness"] for r in results) / n if n else 0.0
    avg_ctx_hit = sum(r["context_hit"] for r in results) / n if n else 0.0
    avg_mrr = sum(r["mrr"] for r in results) / n if n else 0.0
    avg_latency = sum(r.get("latency_ms", 0) for r in results) / n if n else 0.0
    total_tokens = sum(r.get("total_tokens", 0) for r in results)
    total_cost = sum(r.get("cost_usd", 0.0) for r in results)

    neg_items = [r for r in results if r.get("category") == "negative_fallback"]
    neg_passed = sum(1 for r in neg_items if r["passed"])

    metrics: dict[str, Any] = {
        "run_name": effective_run_name,
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
        "judge_mode": "llm" if llm_client is not None else "heuristic",
        "faithfulness": round(avg_faithfulness, 4),
        "answer_relevance": round(avg_relevance, 4),
        "answer_correctness": round(avg_correctness, 4),
        "context_hit_rate": round(avg_ctx_hit, 4),
        "mrr": round(avg_mrr, 4),
        "guardrail_passed": neg_passed,
        "guardrail_total": len(neg_items),
        "avg_latency_ms": round(avg_latency, 1),
        "total_tokens": total_tokens,
        "total_cost_usd": round(total_cost, 6),
        "num_samples": n,
    }

    guardrail_ok = (neg_passed == len(neg_items)) if neg_items else True
    all_pass = all(metrics[m] >= t for m, t in THRESHOLDS.items()) and guardrail_ok
    metrics["passed"] = all_pass
    metrics["results"] = results

    log.info("eval_suite_complete", **{k: v for k, v in metrics.items() if k != "results"})

    if not dry_run:
        try:
            langfuse.flush()
        except Exception:
            pass

    if save_report and not dry_run:
        try:
            LATEST_RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
            LATEST_RESULTS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        except Exception as exc:
            log.warning("failed_to_save_eval_report", error=str(exc))

    print("\n" + "=" * 60)
    print("  RAG EVALUATION RESULTS")
    print("=" * 60)
    for metric, score in metrics.items():
        if metric in THRESHOLDS:
            threshold = THRESHOLDS[metric]
            status = "PASS" if score >= threshold else "FAIL"
            print(f"  {metric:<25} {score:.4f}  (threshold: {threshold})  [{status}]")
    print(f"  {'context_hit_rate':<25} {metrics['context_hit_rate']:.4f}")
    if neg_items:
        g_status = "PASS" if guardrail_ok else "FAIL"
        print(f"  {'guardrails':<25} {neg_passed}/{len(neg_items)}          (threshold: 100%)  [{g_status}]")
    print("-" * 60)
    print(f"  Avg Latency:              {metrics['avg_latency_ms']} ms")
    print(f"  Total Tokens Consumed:    {metrics['total_tokens']}")
    print(f"  Total Benchmark Spend:    ${metrics['total_cost_usd']:.6f} USD")
    print(f"  Samples Evaluated:        {metrics['num_samples']}")
    print("=" * 60)
    print(f"  Overall: {'ALL TESTS PASSED' if all_pass else 'TESTS FAILED'}")
    print("=" * 60 + "\n")

    scorecard_md = format_markdown_scorecard(metrics)
    if output_markdown:
        out_p = Path(output_markdown)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(scorecard_md, encoding="utf-8")

    github_step_summary = os.getenv("GITHUB_STEP_SUMMARY")
    if github_step_summary:
        try:
            with open(github_step_summary, "a", encoding="utf-8") as f:
                f.write("\n" + scorecard_md + "\n")
        except Exception as exc:
            log.warning("failed_to_write_github_step_summary", error=str(exc))

    return metrics


async def build_direct_graph_and_ingest(
    ingest_dir: str | Path | None = None,
    owner_email: str = "eval@example.com",
) -> Any:
    """Build an in-process WorkspaceRAGGraph backed by EmbeddedVectorStore for CI."""
    import tempfile

    import google.generativeai as genai

    from backend.agent import WorkspaceRAGGraph
    from backend.ingestion.chunker import SemanticMarkdownChunker
    from backend.ingestion.embedder import GeminiEmbedder
    from backend.ingestion.sync_manager import SyncManager
    from backend.retrieval.hybrid_retriever import HybridRetriever
    from backend.retrieval.reranker import CohereReranker
    from backend.services.embedded_store import EmbeddedVectorStore

    db_file = Path(tempfile.gettempdir()) / "ci_eval_rag.db"
    if db_file.exists():
        db_file.unlink()
    store = EmbeddedVectorStore(db_path=db_file)

    genai.configure(api_key=settings.GEMINI_API_KEY)
    llm_client = genai.GenerativeModel(settings.GEMINI_MODEL)
    langfuse_client = Langfuse(
        secret_key=settings.LANGFUSE_SECRET_KEY,
        public_key=settings.LANGFUSE_PUBLIC_KEY,
        host=settings.LANGFUSE_HOST,
    )
    chunker = SemanticMarkdownChunker()
    embedder = GeminiEmbedder()
    retriever = HybridRetriever(db_pool=store, embedder=embedder, rrf_k=settings.RRF_K)
    reranker = CohereReranker()

    if ingest_dir:
        corpus_path = Path(ingest_dir)
        if corpus_path.is_dir():
            sync_mgr = SyncManager(
                db_pool=store,
                drive_client=None,  # type: ignore[arg-type]
                chunker=chunker,
                embedder=embedder,
            )
            for file_path in sorted(corpus_path.iterdir()):
                if file_path.is_file() and file_path.suffix.lower() in (".md", ".txt", ".pdf", ".docx", ".csv"):
                    await sync_mgr.ingest_file(
                        filename=file_path.name,
                        content_bytes=file_path.read_bytes(),
                        owner_email=owner_email,
                    )

    graph = WorkspaceRAGGraph(
        retriever=retriever,
        reranker=reranker,
        llm_client=llm_client,
        langfuse_client=langfuse_client,
    )
    graph.build_graph()
    return graph


def main() -> None:
    parser = argparse.ArgumentParser(description="Run RAG benchmark evaluation suite.")
    parser.add_argument(
        "--mode",
        choices=("http", "direct"),
        default="http",
        help="Execution mode: 'http' against running API or 'direct' in-process.",
    )
    parser.add_argument(
        "--ingest-dir",
        type=str,
        default=None,
        help="Optional directory of corpus files to ingest in 'direct' mode.",
    )
    parser.add_argument(
        "--api-url",
        type=str,
        default=os.getenv("RAG_API_URL", "http://localhost:8000"),
        help="Base URL of running RAG API.",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default=None,
        help="Path to custom .jsonl evaluation dataset.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run hermetically using mock query responses (for CI without external services).",
    )
    parser.add_argument(
        "--judge",
        choices=("llm", "heuristic"),
        default="llm",
        help="Scoring mode for live runs (default: llm).",
    )
    parser.add_argument(
        "--output-markdown",
        type=str,
        default=None,
        help="Path to write Markdown scorecard output.",
    )
    parser.add_argument(
        "--run-name",
        type=str,
        default=None,
        help="Optional experiment run name (defaults to ci-<sha> or local-<timestamp>).",
    )
    args = parser.parse_args()

    async def _run() -> dict[str, Any]:
        rag_graph = None
        if not args.dry_run and args.mode == "direct":
            rag_graph = await build_direct_graph_and_ingest(args.ingest_dir)
        return await run_evaluation(
            api_base_url=args.api_url,
            dataset_path=args.dataset,
            dry_run=args.dry_run,
            output_markdown=args.output_markdown,
            rag_graph=rag_graph,
            judge_mode=args.judge,
            run_name=args.run_name,
        )

    metrics = asyncio.run(_run())
    sys.exit(0 if metrics["passed"] else 1)


if __name__ == "__main__":
    main()
