"""LangGraph node functions for the workspace RAG pipeline.

Each node is an ``async`` function that accepts a ``RAGState`` TypedDict (and
bound dependencies via ``functools.partial``) and returns a dictionary of
state keys to update.

Nodes:
    retrieve_node           – Hybrid retrieval + Cohere reranking.
    grade_relevance_node    – Per-chunk Gemini relevance scoring.
    generate_answer_node    – Grounded answer generation with inline citations.
    verify_faithfulness_node – Faithfulness check of the generated answer.
    safe_fallback_node      – Returns a safe "insufficient documentation" reply.
"""
from __future__ import annotations

import asyncio
import json
import re
import time
from typing import TYPE_CHECKING, Any

import httpx
import structlog

from backend.core.config import get_settings
from backend.models import Citation, DocumentChunk, RAGState
from backend.retrieval import CohereReranker, HybridRetriever

if TYPE_CHECKING:
    pass

log = structlog.get_logger(__name__)
settings = get_settings()

# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

_SAFE_ANSWER = (
    "I don't have sufficient documentation in the connected Google Workspace "
    "to answer your question. Please check that the relevant documents are "
    "shared with the RAG system."
)


_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.MULTILINE)


def _strip_reasoning(text: str) -> str:
    """Remove ``<think>...</think>`` (including truncated unclosed ``<think>``) blocks."""
    cleaned = _THINK_BLOCK_RE.sub("", text)
    # Handle truncated reasoning where </think> was cut off by max_tokens
    cleaned = re.sub(r"<think>.*$", "", cleaned, flags=re.DOTALL | re.IGNORECASE)
    return cleaned.strip()


def _extract_json(text: str) -> dict[str, Any]:
    """Extract the first valid JSON object from an LLM text response.

    Strips ``<think>`` reasoning blocks and markdown code fences, then scans
    ``{`` positions using :class:`json.JSONDecoder` so nested JSON objects and
    surrounding prose are handled cleanly.

    Args:
        text: Raw text from an LLM that may contain extra prose around the JSON.

    Returns:
        Parsed dictionary from the first valid JSON object found.

    Raises:
        ValueError: If no valid JSON object is found in *text*.
    """
    cleaned = _CODE_FENCE_RE.sub("", _strip_reasoning(text)).strip()
    decoder = json.JSONDecoder(strict=False)
    for idx, ch in enumerate(cleaned):
        if ch != "{":
            continue
        try:
            obj, _ = decoder.raw_decode(cleaned, idx)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            return obj
    raise ValueError(f"No JSON object found in LLM response: {text!r}")


class _ProviderCircuitBreaker:
    """Lightweight in-process TTL circuit breaker for LLM providers."""

    def __init__(self, cooldown_seconds: float = 60.0) -> None:
        self._cooldown = cooldown_seconds
        self._tripped_until: dict[str, float] = {}

    def is_open(self, provider: str) -> bool:
        until = self._tripped_until.get(provider, 0.0)
        if until <= 0.0:
            return False
        if time.monotonic() >= until:
            self._tripped_until.pop(provider, None)
            return False
        return True

    def trip(self, provider: str, reason: str) -> None:
        self._tripped_until[provider] = time.monotonic() + self._cooldown
        log.warning(
            "llm_circuit_breaker_tripped",
            provider=provider,
            cooldown_s=self._cooldown,
            reason=reason,
        )

    def reset(self) -> None:
        self._tripped_until.clear()


_llm_breaker = _ProviderCircuitBreaker(cooldown_seconds=60.0)


async def _openai_compat_generate_with_usage(
    prompt: str,
    *,
    base_url: str,
    api_key: str,
    model: str,
    provider_name: str,
    timeout_s: float = 20.0,
) -> tuple[str, dict[str, Any]]:
    """Call an OpenAI-compatible ``/chat/completions`` endpoint as failover."""
    key = api_key.strip()
    if not key:
        raise RuntimeError(f"{provider_name} API key is not configured.")

    url = f"{base_url.rstrip('/')}/chat/completions"
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.1,
        "max_tokens": 2048,
    }
    headers = {
        "Authorization": f"Bearer {key}",
        "Content-Type": "application/json",
    }
    async with httpx.AsyncClient(timeout=timeout_s) as client:
        resp = await client.post(url, json=payload, headers=headers)
        resp.raise_for_status()
        data = resp.json()

    text = _strip_reasoning(data["choices"][0]["message"]["content"] or "")
    if not text:
        raise RuntimeError(f"{provider_name} returned an empty response.")
    raw_usage = data.get("usage") or {}
    prompt_tok = int(raw_usage.get("prompt_tokens") or max(1, len(prompt.split())))
    comp_tok = int(raw_usage.get("completion_tokens") or max(1, len(text.split())))
    usage: dict[str, Any] = {
        "prompt_tokens": prompt_tok,
        "completion_tokens": comp_tok,
        "total_tokens": int(raw_usage.get("total_tokens") or (prompt_tok + comp_tok)),
        "model": model,
    }
    return text, usage


async def _nvidia_nim_generate_with_usage(prompt: str) -> tuple[str, dict[str, Any]]:
    """Call NVIDIA NIM OpenAI-compatible chat completions as a fast failover."""
    return await _openai_compat_generate_with_usage(
        prompt,
        base_url=settings.NVIDIA_BASE_URL,
        api_key=settings.NVIDIA_API_KEY,
        model=settings.NVIDIA_FAST_MODEL,
        provider_name="NVIDIA NIM",
    )


async def _groq_generate_with_usage(prompt: str) -> tuple[str, dict[str, Any]]:
    """Call Groq OpenAI-compatible chat completions as an ultra-fast failover."""
    return await _openai_compat_generate_with_usage(
        prompt,
        base_url=settings.GROQ_BASE_URL,
        api_key=settings.GROQ_API_KEY,
        model=settings.GROQ_FAST_MODEL,
        provider_name="Groq",
        timeout_s=15.0,
    )


def _extract_gemini_usage(response: Any, prompt: str, text: str, model_name: str) -> dict[str, Any]:
    metadata = getattr(response, "usage_metadata", None)
    if metadata:
        p = getattr(metadata, "prompt_token_count", 0) or 0
        c = getattr(metadata, "candidates_token_count", 0) or 0
        t = getattr(metadata, "total_token_count", 0) or (p + c)
        return {"prompt_tokens": p, "completion_tokens": c, "total_tokens": t, "model": model_name.removeprefix("models/")}
    p_est = max(1, len(prompt.split()))
    c_est = max(1, len(text.split()))
    return {"prompt_tokens": p_est, "completion_tokens": c_est, "total_tokens": p_est + c_est, "model": model_name.removeprefix("models/")}


async def _gemini_generate_with_usage(
    llm_client: Any,
    prompt: str,
) -> tuple[str, dict[str, Any]]:
    """Call primary Gemini model with circuit-breaker + bounded retry and failover."""
    last_exc: Exception | None = None

    if not _llm_breaker.is_open("gemini_primary"):
        max_attempts = 2
        for attempt in range(max_attempts):
            try:
                response = await asyncio.wait_for(
                    llm_client.generate_content_async(prompt), timeout=10.0
                )
                text = response.text.strip()
                if not text:
                    raise RuntimeError("Primary Gemini model returned an empty response.")
                return text, _extract_gemini_usage(
                    response, prompt, text, settings.GEMINI_MODEL
                )
            except Exception as exc:
                last_exc = exc
                err_str = str(exc).lower()
                is_rate_limit = (
                    "429" in err_str
                    or "quota" in err_str
                    or "resourceexhausted" in err_str
                )
                if is_rate_limit and attempt < max_attempts - 1:
                    delay = attempt + 1
                    log.warning(
                        "gemini_rate_limited_retrying",
                        attempt=attempt + 1,
                        delay_s=delay,
                    )
                    await asyncio.sleep(delay)
                    continue
                _llm_breaker.trip("gemini_primary", str(exc)[:160])
                break

        log.warning("gemini_primary_failed_trying_fallback", error=str(last_exc))

    # Fallback 1: Lightweight Gemini model
    fallback_model = settings.GEMINI_FALLBACK_MODEL.strip()
    if (
        fallback_model
        and fallback_model != settings.GEMINI_MODEL
        and not _llm_breaker.is_open("gemini_fallback")
    ):
        try:
            import google.generativeai as genai

            fb_client = genai.GenerativeModel(fallback_model)
            response = await asyncio.wait_for(
                fb_client.generate_content_async(prompt), timeout=10.0
            )
            text = response.text.strip()
            if not text:
                raise RuntimeError("Fallback Gemini model returned an empty response.")
            log.info("gemini_fallback_succeeded", model=fallback_model)
            return text, _extract_gemini_usage(response, prompt, text, fallback_model)
        except Exception as fb_exc:
            last_exc = fb_exc
            _llm_breaker.trip("gemini_fallback", str(fb_exc)[:160])
            log.warning(
                "gemini_fallback_failed", model=fallback_model, error=str(fb_exc)
            )

    # Fallback 2: Groq ultra-fast inference
    if settings.GROQ_API_KEY.strip() and not _llm_breaker.is_open("groq"):
        try:
            text, usage = await _groq_generate_with_usage(prompt)
            log.info("groq_failover_succeeded", model=settings.GROQ_FAST_MODEL)
            return text, usage
        except Exception as groq_exc:
            last_exc = groq_exc
            _llm_breaker.trip("groq", str(groq_exc)[:160])
            log.warning(
                "groq_failover_failed",
                model=settings.GROQ_FAST_MODEL,
                error=str(groq_exc),
            )

    # Fallback 3: NVIDIA NIM fast lightweight model
    if settings.NVIDIA_API_KEY.strip() and not _llm_breaker.is_open("nvidia_nim"):
        try:
            text, usage = await _nvidia_nim_generate_with_usage(prompt)
            log.info("nvidia_nim_failover_succeeded", model=settings.NVIDIA_FAST_MODEL)
            return text, usage
        except Exception as nv_exc:
            last_exc = nv_exc
            _llm_breaker.trip("nvidia_nim", str(nv_exc)[:160])
            log.warning(
                "nvidia_nim_failover_failed",
                model=settings.NVIDIA_FAST_MODEL,
                error=str(nv_exc),
            )

    raise RuntimeError(f"All LLM providers failed: {last_exc}") from last_exc


async def _traced_generate(
    llm_client: Any,
    prompt: str,
    *,
    name: str,
    langfuse_client: Any = None,
) -> tuple[str, dict[str, Any]]:
    """Run LLM generation once and record Langfuse usage_details + cost_details."""
    clean_default_model = settings.GEMINI_MODEL.removeprefix("models/")
    if langfuse_client and hasattr(langfuse_client, "start_as_current_observation"):
        with langfuse_client.start_as_current_observation(
            name=name,
            as_type="generation",
            model=clean_default_model,
            input=prompt,
        ) as gen_span:
            text, usage = await _gemini_generate_with_usage(llm_client, prompt)
            try:
                p_tok = int(usage.get("prompt_tokens", 0))
                c_tok = int(usage.get("completion_tokens", 0))
                t_tok = int(usage.get("total_tokens", p_tok + c_tok))
                in_cost = round((p_tok / 1_000_000) * settings.GEMINI_INPUT_COST_PER_M, 6)
                out_cost = round((c_tok / 1_000_000) * settings.GEMINI_OUTPUT_COST_PER_M, 6)
                gen_span.update(
                    output=text,
                    model=str(usage.get("model") or clean_default_model),
                    usage_details={"input": p_tok, "output": c_tok, "total": t_tok},
                    cost_details={
                        "input": in_cost,
                        "output": out_cost,
                        "total": round(in_cost + out_cost, 6),
                    },
                )
            except Exception as exc:
                log.warning("langfuse_generation_update_failed", span=name, error=str(exc))
            return text, usage

    return await _gemini_generate_with_usage(llm_client, prompt)


async def _gemini_generate(llm_client: Any, prompt: str) -> str:
    """Call the Gemini generate API and return the response text.

    Args:
        llm_client: A configured ``google.generativeai.GenerativeModel`` instance.
        prompt: Full prompt string to send.

    Returns:
        Stripped response text from the model.

    Raises:
        RuntimeError: If the Gemini call fails.
    """
    text, _ = await _gemini_generate_with_usage(llm_client, prompt)
    return text


# ---------------------------------------------------------------------------
# Conversational intent routing
# ---------------------------------------------------------------------------

_CONVERSATIONAL_PATTERNS = re.compile(
    r"^(hi|hello|hey|thanks|thank you|bye|goodbye|how are you|who are you|"
    r"what are you|what can you do|help me|tell me about yourself|"
    r"what is your name)\W*$",
    re.IGNORECASE,
)


_AMBIGUOUS_FOLLOWUP_RE = re.compile(
    r"\b(it|its|they|them|their|this|that|those|these|he|she|his|her|same|above|more|else|one)\b",
    re.IGNORECASE,
)


def _needs_condensation(question: str) -> bool:
    """Return True if a follow-up question likely depends on prior conversation."""
    words = question.split()
    return len(words) < 6 or bool(_AMBIGUOUS_FOLLOWUP_RE.search(question))


async def intent_route_node(
    state: RAGState,
    llm_client: Any = None,
) -> dict[str, Any]:
    """Fast-path for conversational inputs and query condensation for multi-turn chat.

    1. Checks if the user's question matches common conversational patterns. If
       so and no prior history exists, returns a canned response immediately,
       bypassing retrieval and all downstream LLM calls to save cost and latency.
    2. If conversation history is present, invokes Gemini to reformulate ambiguous
       follow-ups into standalone search queries resolving pronouns and antecedents.

    Args:
        state: Current RAGState containing the user's question and history.
        llm_client: Optional Gemini GenerativeModel used for query reformulation.

    Returns:
        Dict with state updates (pre-filled answer for greeting, or
        ``standalone_question`` and updated ``token_usage``).
    """
    question = state.get("question", "").strip()
    history = state.get("history") or []

    if not history and _CONVERSATIONAL_PATTERNS.match(question):
        log.bind(node="intent_route").info("conversational_bypass", question=question)
        return {
            "answer": (
                "I'm WorkspaceRAG, an AI assistant connected to your Google Workspace. "
                "Ask me anything about your indexed documents."
            ),
            "citations": [],
            "is_relevant": True,
            "is_faithful": True,
            "retrieved_docs": [],
            "relevant_docs": [],
        }

    standalone_question = question
    token_usage = dict(state.get("token_usage") or {})

    # If history is present and query is ambiguous, condense follow-up into a standalone query
    if history and llm_client and _needs_condensation(question):
        history_lines: list[str] = []
        for turn in history[-4:]:
            role = "User" if turn.get("role") == "user" else "Assistant"
            history_lines.append(f"{role}: {turn.get('content', '')}")
        history_text = "\n".join(history_lines)

        condense_prompt = (
            "You are an expert search query reformulation engine for an enterprise search system.\n"
            "Given the conversation history and a follow-up question, rewrite the follow-up question "
            "into a complete, standalone search query that preserves all necessary context, nouns, "
            "and entity references.\n"
            "If the question is already complete and standalone, return it unchanged.\n"
            "Do NOT answer the question. Output ONLY the standalone query.\n\n"
            f"### Conversation History\n{history_text}\n\n"
            f"### Follow-up Question\n{question}\n\n"
            "### Standalone Query:"
        )
        try:
            condensed, usage = await _gemini_generate_with_usage(llm_client, condense_prompt)
            if condensed and len(condensed) >= 3:
                standalone_question = condensed.strip().strip('"').strip("'")
                log.bind(node="intent_route").info(
                    "query_condensed",
                    original=question,
                    standalone=standalone_question,
                )
                token_usage["prompt_tokens"] = token_usage.get("prompt_tokens", 0) + usage["prompt_tokens"]
                token_usage["completion_tokens"] = token_usage.get("completion_tokens", 0) + usage["completion_tokens"]
                token_usage["total_tokens"] = token_usage.get("total_tokens", 0) + usage["total_tokens"]
        except Exception as exc:
            log.warning("query_condensation_failed", error=str(exc))

    return {
        "question": question,
        "standalone_question": standalone_question,
        "token_usage": token_usage,
    }


# ---------------------------------------------------------------------------
# Node: retrieve
# ---------------------------------------------------------------------------


async def retrieve_node(
    state: RAGState,
    retriever: HybridRetriever,
    reranker: CohereReranker,
) -> dict[str, Any]:
    """Retrieve and rerank document chunks relevant to the user question.

    1. Uses ``standalone_question`` (with antecedents resolved) if available.
    2. Calls ``HybridRetriever.retrieve`` with the search query and email.
    3. Passes raw results through ``CohereReranker.rerank`` to surface the
       most relevant chunks.

    Args:
        state: Current ``RAGState`` containing ``question`` and ``user_email``.
        retriever: Configured ``HybridRetriever`` instance (injected via partial).
        reranker: Configured ``CohereReranker`` instance (injected via partial).

    Returns:
        Dict with key ``retrieved_docs`` containing the reranked chunks.
    """
    search_query = state.get("standalone_question") or state["question"]
    node_log = log.bind(node="retrieve", question=state["question"], search_query=search_query)
    node_log.info("node_start")

    doc_ids = state.get("doc_ids")
    raw_chunks: list[DocumentChunk] = await retriever.retrieve(
        query=search_query,
        user_email=state["user_email"],
        top_k=settings.TOP_K_RETRIEVAL,
        doc_ids=doc_ids,
    )

    reranked_chunks: list[DocumentChunk] = await reranker.rerank(
        query=search_query,
        chunks=raw_chunks,
        top_n=settings.TOP_K_RERANK,
    )

    node_log.info("node_done", retrieved=len(reranked_chunks))
    return {"retrieved_docs": reranked_chunks}


# ---------------------------------------------------------------------------
# Node: rewrite_query (CRAG corrective re-retrieval)
# ---------------------------------------------------------------------------


async def rewrite_query_node(
    state: RAGState,
    llm_client: Any,
    langfuse_client: Any = None,
) -> dict[str, Any]:
    """Rewrite the search query when initial retrieval yields irrelevant chunks."""
    current_q = state.get("standalone_question") or state["question"]
    retry_count = int(state.get("retry_count", 0)) + 1
    token_usage = dict(state.get("token_usage") or {})
    node_log = log.bind(node="rewrite_query", retry_count=retry_count)

    prompt = (
        "You are a search query optimizer for an enterprise knowledge base.\n"
        "The initial search query did not return sufficiently relevant documents.\n"
        "Rewrite the query using clearer keywords, synonyms, or expanded terms to improve document recall.\n"
        "Output ONLY the rewritten search query.\n\n"
        f"Original query: {current_q}\n"
        "Rewritten query:"
    )
    rewritten = current_q
    try:
        text, usage = await _traced_generate(
            llm_client, prompt, name="rewrite_query", langfuse_client=langfuse_client
        )
        if text and len(text.strip()) >= 3:
            rewritten = text.strip().strip('"').strip("'")
        token_usage["prompt_tokens"] = token_usage.get("prompt_tokens", 0) + int(usage.get("prompt_tokens", 0))
        token_usage["completion_tokens"] = token_usage.get("completion_tokens", 0) + int(usage.get("completion_tokens", 0))
        token_usage["total_tokens"] = token_usage.get("total_tokens", 0) + int(usage.get("total_tokens", 0))
    except Exception as exc:
        node_log.warning("rewrite_query_failed", error=str(exc))

    node_log.info("node_done", original=current_q, rewritten=rewritten)
    return {
        "standalone_question": rewritten,
        "retry_count": retry_count,
        "token_usage": token_usage,
    }


# ---------------------------------------------------------------------------
# Node: grade_relevance
# ---------------------------------------------------------------------------


async def _grade_single_chunk(
    chunk: "DocumentChunk",
    question: str,
    llm_client: Any,
    node_log: Any,
    langfuse_client: Any = None,
) -> tuple["DocumentChunk", float, bool, dict[str, int]]:
    """Grade a single document chunk for relevance to the user question.

    This is a module-level helper used by ``grade_relevance_node`` to enable
    concurrent evaluation via ``asyncio.gather``.

    Args:
        chunk: The ``DocumentChunk`` to evaluate.
        question: The user's question string.
        llm_client: Configured ``google.generativeai.GenerativeModel`` instance.
        node_log: Bound structlog logger from the calling node.
        langfuse_client: Optional Langfuse client for child generation tracing.

    Returns:
        A 4-tuple of ``(chunk, score, is_relevant, usage_dict)``.
    """
    prompt = (
        "You are a document relevance grader.\n"
        f"Query: {question}\n"
        f"Document excerpt: {chunk.content}\n"
        'Reply with a single JSON: {"relevant": true/false, "score": 0.0-1.0}'
    )
    usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    try:
        if langfuse_client and hasattr(langfuse_client, "start_as_current_observation"):
            try:
                with langfuse_client.start_as_current_observation(
                    name="grade_relevance_chunk",
                    as_type="generation",
                    model=settings.GEMINI_MODEL,
                    input=prompt,
                ) as gen_span:
                    raw, usage = await _gemini_generate_with_usage(llm_client, prompt)
                    gen_span.update(
                        output=raw,
                        usage={
                            "input": usage["prompt_tokens"],
                            "output": usage["completion_tokens"],
                            "total": usage["total_tokens"],
                        },
                        model=settings.GEMINI_MODEL,
                    )
            except Exception:
                raw, usage = await _gemini_generate_with_usage(llm_client, prompt)
        else:
            raw, usage = await _gemini_generate_with_usage(llm_client, prompt)

        parsed = _extract_json(raw)
        score = float(parsed.get("score", 0.0))
        is_relevant = bool(parsed.get("relevant", False))
    except Exception as exc:
        node_log.warning(
            "relevance_grade_parse_failed",
            chunk_id=chunk.chunk_id,
            error=str(exc),
        )
        score = 0.0
        is_relevant = False
    return chunk, score, is_relevant, usage


async def grade_relevance_node(
    state: RAGState,
    llm_client: Any,
    langfuse_client: Any = None,
) -> dict[str, Any]:
    """Grade all retrieved chunks in a single batched Gemini call.

    Reduces LLM API calls per query from N (one per chunk) to 1, preventing
    rate-limit exhaustion and cutting grading latency.
    """
    search_query = state.get("standalone_question") or state["question"]
    node_log = log.bind(node="grade_relevance", question=state["question"], search_query=search_query)
    docs = state["retrieved_docs"]
    node_log.info("node_start", num_docs=len(docs))

    token_usage = dict(state.get("token_usage") or {})

    if not docs:
        node_log.warning("no_retrieved_docs")
        return {"is_relevant": False, "relevant_docs": [], "token_usage": token_usage}

    # Fast-pass when Cohere cross-encoder already scored top chunks strongly
    has_rerank_scores = any(c.rerank_score is not None for c in docs)
    if has_rerank_scores:
        max_rerank = max(float(c.rerank_score or 0.0) for c in docs)
        if max_rerank >= settings.COHERE_FAST_PASS_THRESHOLD:
            fast_docs = [c for c in docs if float(c.rerank_score or 0.0) >= 0.15] or docs[:3]
            node_log.info(
                "grade_relevance_cohere_fast_pass",
                max_rerank=round(max_rerank, 4),
                relevant_count=len(fast_docs),
            )
            return {
                "is_relevant": True,
                "relevant_docs": fast_docs,
                "token_usage": token_usage,
            }

    excerpts = "\n\n".join(
        f"[{i}] ({chunk.doc_title}): {chunk.content}"
        for i, chunk in enumerate(docs)
    )
    prompt = (
        "You are a document relevance grader.\n"
        f"Query: {search_query}\n\n"
        f"Candidate excerpts:\n{excerpts}\n\n"
        'Reply ONLY with JSON: {"grades": [{"index": 0, "relevant": true/false, "score": 0.0-1.0}, ...]}'
    )

    scores: list[float] = []
    relevant_docs: list[DocumentChunk] = []
    usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}

    try:
        raw, usage = await _traced_generate(
            llm_client,
            prompt,
            name="grade_relevance_batch",
            langfuse_client=langfuse_client,
        )

        parsed = _extract_json(raw)
        grades_by_idx = {
            int(g["index"]): g
            for g in parsed.get("grades", [])
            if isinstance(g, dict) and "index" in g
        }
        for i, chunk in enumerate(docs):
            g = grades_by_idx.get(i, {})
            score = float(g.get("score", 0.0))
            is_rel_chunk = bool(g.get("relevant", False))
            scores.append(score)
            if is_rel_chunk:
                relevant_docs.append(chunk)
    except Exception as exc:
        node_log.warning("batch_relevance_grade_failed", error=str(exc))
        # Fall back to Cohere cross-encoder rerank scores when available.
        has_rerank_scores = any(c.rerank_score is not None for c in docs)
        if has_rerank_scores:
            scores = [float(c.rerank_score or 0.0) for c in docs]
            relevant_docs = [
                c for c in docs if (c.rerank_score or 0.0) >= settings.RELEVANCE_THRESHOLD
            ]
        else:
            scores = [0.0] * len(docs)
            relevant_docs = []

    token_usage["prompt_tokens"] = token_usage.get("prompt_tokens", 0) + usage["prompt_tokens"]
    token_usage["completion_tokens"] = token_usage.get("completion_tokens", 0) + usage["completion_tokens"]
    token_usage["total_tokens"] = token_usage.get("total_tokens", 0) + usage["total_tokens"]

    avg_score = sum(scores) / len(scores) if scores else 0.0
    max_score = max(scores, default=0.0)
    is_relevant = len(relevant_docs) > 0 and max_score >= settings.RELEVANCE_THRESHOLD

    node_log.info(
        "node_done",
        avg_score=avg_score,
        relevant_count=len(relevant_docs),
        is_relevant=is_relevant,
        tokens=token_usage.get("total_tokens", 0),
    )
    return {"is_relevant": is_relevant, "relevant_docs": relevant_docs, "token_usage": token_usage}


# ---------------------------------------------------------------------------
# Node: generate_answer
# ---------------------------------------------------------------------------

_SYSTEM_PROMPT = (
    "You are a helpful enterprise knowledge assistant.\n"
    "Use ONLY the provided context to answer accurately, concisely, and in plain, accessible language.\n"
    "Do NOT copy-paste dense jargon or long verbatim passages from the document; synthesize and explain concepts simply so anyone can understand them (briefly clarify technical terms if needed).\n"
    "Structure every answer for fast reading:\n"
    "- Start with a direct 1-2 sentence summary answering the question.\n"
    "- Follow with concise bullet points using **bold lead-ins** (e.g., `- **Topic:** clear explanation`) or numbered steps where appropriate.\n"
    "- Keep paragraphs short and to the point—avoid filler or repetition.\n"
    "Do NOT insert repetitive bracketed citations into sentences. Mention the source naturally only if helpful.\n"
    "Avoid raw LaTeX markup or backslashed formatting for ordinary text and numbers.\n"
    "If context is insufficient, say 'I don\\'t have sufficient documentation to answer this.'"
)

_CITATION_PATTERN = re.compile(
    r"\[Doc:\s*(?P<title>[^,\]]+),\s*§(?P<section>[^\]]*)\]"
)


def _build_context(docs: list[DocumentChunk]) -> str:
    """Format relevant documents into a single context string for the LLM.

    Merges contiguous sibling chunks from the same document and section to
    prevent redundant headers and fragmented sentences across chunk boundaries.

    Args:
        docs: List of ``DocumentChunk`` objects to include.

    Returns:
        Multi-block context string with per-chunk/section headers.
    """
    if not docs:
        return ""

    # Sort stably by doc_id and chunk_index to ensure sequential reading order
    sorted_docs = sorted(docs, key=lambda d: (d.doc_id, d.chunk_index))
    merged_blocks: list[str] = []
    current_doc_id: str | None = None
    current_section: str | None = None
    current_last_index: int = -999
    current_texts: list[str] = []
    current_title: str = ""
    current_url: str = ""

    for doc in sorted_docs:
        section = doc.section_header or "—"
        if (
            doc.doc_id == current_doc_id
            and section == current_section
            and doc.chunk_index == current_last_index + 1
        ):
            # Contiguous sibling chunk — append content smoothly
            current_texts.append(doc.content)
            current_last_index = doc.chunk_index
        else:
            if current_texts:
                merged_blocks.append(
                    f"[Doc: {current_title}, §{current_section}]\n"
                    f"Source: {current_url}\n"
                    + "\n\n".join(current_texts)
                )
            current_doc_id = doc.doc_id
            current_title = doc.doc_title
            current_url = doc.source_url
            current_section = section
            current_last_index = doc.chunk_index
            current_texts = [doc.content]

    if current_texts:
        merged_blocks.append(
            f"[Doc: {current_title}, §{current_section}]\n"
            f"Source: {current_url}\n"
            + "\n\n".join(current_texts)
        )

    return "\n\n---\n\n".join(merged_blocks)


def _parse_citations(
    answer: str,
    docs: list[DocumentChunk],
) -> list[Citation]:
    """Extract inline ``[Doc: ..., §...]`` references from the answer text.

    For each match the function looks up the corresponding ``DocumentChunk``
    by title and section to populate the ``Citation`` object with full
    metadata including an excerpt from the chunk.

    Args:
        answer: Generated answer text that may contain citation references.
        docs: Relevant document chunks (used as the metadata source).

    Returns:
        Deduplicated list of ``Citation`` objects found in *answer*.
    """
    # Build lookup by (title, section) for fast matching.
    doc_lookup: dict[tuple[str, str], DocumentChunk] = {}
    for doc in docs:
        key = (doc.doc_title.strip(), (doc.section_header or "—").strip())
        doc_lookup[key] = doc

    seen: set[tuple[str, str]] = set()
    citations: list[Citation] = []

    for match in _CITATION_PATTERN.finditer(answer):
        title = match.group("title").strip()
        section = match.group("section").strip()
        key = (title, section)
        if key in seen:
            continue
        seen.add(key)

        chunk = doc_lookup.get(key)
        if chunk:
            citations.append(
                Citation(
                    doc_id=chunk.doc_id,
                    doc_title=chunk.doc_title,
                    source_url=chunk.source_url,
                    section_header=chunk.section_header,
                    excerpt=chunk.content[:200],
                )
            )
        else:
            # Citation referenced by LLM but not found in retrieved docs;
            # create a minimal stub so the reference is not silently lost.
            citations.append(
                Citation(
                    doc_id="unknown",
                    doc_title=title,
                    source_url="",
                    section_header=section if section != "—" else None,
                    excerpt="",
                )
            )

    return citations


async def generate_answer_node(
    state: RAGState,
    llm_client: Any,
    langfuse_client: Any = None,
) -> dict[str, Any]:
    """Generate a grounded, cited answer from the relevant document chunks.

    Constructs a context string from ``state["relevant_docs"]``, prepends the
    system instructions, and calls Gemini. The raw answer is then parsed for
    ``[Doc: ..., §...]`` citation markers to populate ``citations``.

    Args:
        state: Current ``RAGState`` with ``question`` and ``relevant_docs``.
        llm_client: Configured ``google.generativeai.GenerativeModel`` instance.
        langfuse_client: Optional Langfuse client for child generation tracing.

    Returns:
        Dict with keys ``answer`` (str), ``citations`` (list[Citation]),
        and ``token_usage`` (dict).
    """
    node_log = log.bind(node="generate_answer", question=state["question"])
    node_log.info("node_start", num_relevant=len(state["relevant_docs"]))

    token_usage = dict(state.get("token_usage") or {})

    context = _build_context(state["relevant_docs"])
    history = state.get("history") or []
    history_block = ""
    if history:
        history_lines: list[str] = []
        for turn in history[-4:]:
            role = "User" if turn.get("role") == "user" else "Assistant"
            history_lines.append(f"{role}: {turn.get('content', '')}")
        history_block = "### Prior Conversation\n" + "\n".join(history_lines) + "\n\n"

    search_query = state.get("standalone_question") or state["question"]
    full_prompt = (
        f"{_SYSTEM_PROMPT}\n\n"
        f"{history_block}"
        f"### Context\n{context}\n\n"
        f"### Question\n{search_query}\n\n"
        "### Answer"
    )

    try:
        answer, usage = await _traced_generate(
            llm_client,
            full_prompt,
            name="generate_answer",
            langfuse_client=langfuse_client,
        )

        token_usage["prompt_tokens"] = token_usage.get("prompt_tokens", 0) + usage["prompt_tokens"]
        token_usage["completion_tokens"] = token_usage.get("completion_tokens", 0) + usage["completion_tokens"]
        token_usage["total_tokens"] = token_usage.get("total_tokens", 0) + usage["total_tokens"]

    except RuntimeError as exc:
        node_log.error("generation_failed", error=str(exc))
        return {
            "answer": _SAFE_ANSWER,
            "citations": [],
            "token_usage": token_usage,
        }

    citations = _parse_citations(answer, state["relevant_docs"])
    if not citations and state["relevant_docs"]:
        seen_ids: set[str] = set()
        for doc in state["relevant_docs"]:
            if doc.doc_id not in seen_ids:
                seen_ids.add(doc.doc_id)
                citations.append(
                    Citation(
                        doc_id=doc.doc_id,
                        doc_title=doc.doc_title,
                        source_url=doc.source_url,
                        section_header=doc.section_header,
                        excerpt=doc.content[:200],
                    )
                )

    # Clean inline citation tags and awkward LaTeX formatting (preserve currency like $275)
    clean_ans = re.sub(r'\[Doc:\s*[^\]]+\]', '', answer)
    clean_ans = re.sub(r'\\text\{([^}]+)\}', r'\1', clean_ans)
    clean_ans = re.sub(r'\$([^$\n]*[\\_{}^][^$\n]*)\$', r'\1', clean_ans)
    clean_ans = re.sub(r'[ \t]+', ' ', clean_ans)
    clean_ans = re.sub(r'\s+([.,;:!?])', r'\1', clean_ans).strip()
    if not clean_ans:
        node_log.warning("empty_answer_after_cleanup_using_safe_fallback")
        clean_ans = _SAFE_ANSWER

    node_log.info(
        "node_done",
        answer_length=len(clean_ans),
        num_citations=len(citations),
        tokens=token_usage.get("total_tokens", 0),
    )
    return {"answer": clean_ans, "citations": citations, "token_usage": token_usage}


# ---------------------------------------------------------------------------
# Node: verify_faithfulness
# ---------------------------------------------------------------------------


async def verify_faithfulness_node(
    state: RAGState,
    llm_client: Any,
    langfuse_client: Any = None,
) -> dict[str, Any]:
    """Check whether every factual claim in the answer is grounded in context.

    Sends the joined context and the generated answer to Gemini and asks for a
    JSON verdict containing ``faithful`` (bool), ``score`` (float), and
    ``issues`` (list of unsupported claims).

    Args:
        state: Current ``RAGState`` with ``relevant_docs`` and ``answer``.
        llm_client: Configured ``google.generativeai.GenerativeModel`` instance.
        langfuse_client: Optional Langfuse client for child generation tracing.

    Returns:
        Dict with keys ``is_faithful`` (bool), ``faithfulness_score`` (float),
        and ``token_usage`` (dict).
    """
    node_log = log.bind(node="verify_faithfulness")
    node_log.info("node_start")

    token_usage = dict(state.get("token_usage") or {})

    context = _build_context(state["relevant_docs"])
    prompt = (
        "Given the context and the answer, check if the factual claims in the "
        "answer are supported by the context. Do NOT penalize brief parenthetical "
        "definitions or plain-English clarifications of technical terms if all "
        "underlying facts are grounded.\n\n"
        f"### Context\n{context}\n\n"
        f"### Answer\n{state['answer']}\n\n"
        'Return JSON: {"faithful": true/false, "score": 0.0-1.0, "issues": [list of unsupported claims]}'
    )

    try:
        raw, usage = await _traced_generate(
            llm_client,
            prompt,
            name="verify_faithfulness",
            langfuse_client=langfuse_client,
        )

        token_usage["prompt_tokens"] = token_usage.get("prompt_tokens", 0) + usage["prompt_tokens"]
        token_usage["completion_tokens"] = token_usage.get("completion_tokens", 0) + usage["completion_tokens"]
        token_usage["total_tokens"] = token_usage.get("total_tokens", 0) + usage["total_tokens"]

        parsed = _extract_json(raw)
        is_faithful: bool = bool(parsed.get("faithful", False))
        faithfulness_score: float = float(parsed.get("score", 0.0))
        issues: list[str] = parsed.get("issues", [])
    except Exception as exc:
        node_log.warning("faithfulness_parse_failed", error=str(exc))
        # Fail open on transient LLM/parse errors so a grounded answer isn't
        # discarded in favor of _SAFE_ANSWER; explicit {"faithful": false}
        # verdicts still route to safe_fallback_node.
        is_faithful = True
        faithfulness_score = 0.7
        issues = []

    node_log.info(
        "node_done",
        is_faithful=is_faithful,
        faithfulness_score=faithfulness_score,
        issues=issues,
        tokens=token_usage.get("total_tokens", 0),
    )
    return {
        "is_faithful": is_faithful,
        "faithfulness_score": faithfulness_score,
        "token_usage": token_usage,
    }


# ---------------------------------------------------------------------------
# Node: safe_fallback
# ---------------------------------------------------------------------------


async def safe_fallback_node(state: RAGState) -> dict[str, Any]:  # noqa: ARG001
    """Return a safe, user-facing fallback answer when grounding checks fail.

    This node is reached when either:
    - No relevant documents were found (``is_relevant`` is ``False``), or
    - The generated answer failed the faithfulness check.

    Args:
        state: Current ``RAGState`` (unused; signature required by LangGraph).

    Returns:
        Dict with ``answer`` set to the safe fallback string, empty
        ``citations``, and ``is_faithful`` set to ``True`` (the fallback answer
        itself is always faithful — it makes no factual claims).
    """
    log.bind(node="safe_fallback").info("node_triggered")
    return {
        "answer": _SAFE_ANSWER,
        "citations": [],
        "is_faithful": True,
    }
