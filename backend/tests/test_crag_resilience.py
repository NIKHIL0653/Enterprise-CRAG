"""Unit tests for CRAG resilience: JSON extraction, circuit breaker, and fallbacks."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from backend.agent.nodes import (
    _extract_json,
    _gemini_generate_with_usage,
    _llm_breaker,
    grade_relevance_node,
    verify_faithfulness_node,
)
from backend.models import DocumentChunk


def _chunk(cid: str = "c1", rerank_score: float | None = None) -> DocumentChunk:
    return DocumentChunk(
        chunk_id=cid,
        doc_id="d1",
        doc_title="expense_and_travel_policy.md",
        source_url="https://drive.google.com/file/d/d1/view",
        content="Meal Per-Diem: $75/day domestic, $95/day international.",
        token_count=12,
        chunk_index=0,
        rerank_score=rerank_score,
    )


def test_extract_json_handles_think_blocks_fences_and_nested_braces() -> None:
    """Verify _extract_json strips <think> blocks, fences, and parses nested JSON."""
    raw = (
        "<think>Considering {internal} thoughts before answering.</think>\n"
        "```json\n"
        '{"grades": [{"index": 0, "relevant": true, "score": 0.91}]}\n'
        "```\n"
        "Extra trailing prose with {braces}."
    )
    parsed = _extract_json(raw)
    assert parsed["grades"][0]["relevant"] is True
    assert parsed["grades"][0]["score"] == 0.91


@pytest.mark.asyncio
async def test_circuit_breaker_skips_tripped_primary_provider() -> None:
    """Verify a tripped primary provider is skipped on subsequent calls."""
    _llm_breaker.reset()
    failing_client = MagicMock()
    failing_client.generate_content_async = AsyncMock(
        side_effect=RuntimeError("404 model not found")
    )

    with patch("backend.agent.nodes._nvidia_nim_generate_with_usage", new_callable=AsyncMock) as mock_nim, \
         patch("backend.agent.nodes.settings") as mock_settings:
        mock_settings.GEMINI_MODEL = "models/bad-model"
        mock_settings.GEMINI_FALLBACK_MODEL = ""
        mock_settings.GROQ_API_KEY = ""
        mock_settings.NVIDIA_API_KEY = "nvapi-test"
        mock_settings.NVIDIA_FAST_MODEL = "nvidia/test"
        mock_nim.return_value = ("ok", {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7})

        text1, _ = await _gemini_generate_with_usage(failing_client, "hello")
        assert text1 == "ok"
        assert failing_client.generate_content_async.call_count == 1
        assert _llm_breaker.is_open("gemini_primary")

        # Second call should skip primary completely
        text2, _ = await _gemini_generate_with_usage(failing_client, "hello again")
        assert text2 == "ok"
        assert failing_client.generate_content_async.call_count == 1

    _llm_breaker.reset()


@pytest.mark.asyncio
async def test_grade_relevance_uses_standalone_question_and_rerank_fallback() -> None:
    """Verify grade_relevance grades standalone_question and falls back to rerank_score."""
    _llm_breaker.reset()
    mock_llm = MagicMock()
    mock_llm.generate_content_async = AsyncMock(
        return_value=MagicMock(text="not valid json at all", usage_metadata=None)
    )

    chunks = [_chunk("c1", rerank_score=0.88), _chunk("c2", rerank_score=0.12)]
    with patch("backend.agent.nodes.settings") as mock_settings:
        mock_settings.GEMINI_MODEL = "models/gemini-3-flash-preview"
        mock_settings.GEMINI_FALLBACK_MODEL = ""
        mock_settings.GROQ_API_KEY = ""
        mock_settings.NVIDIA_API_KEY = ""
        mock_settings.RELEVANCE_THRESHOLD = 0.5
        mock_settings.COHERE_FAST_PASS_THRESHOLD = 0.95
        mock_settings.GEMINI_INPUT_COST_PER_M = 0.075
        mock_settings.GEMINI_OUTPUT_COST_PER_M = 0.30

        out = await grade_relevance_node(
            state={
                "question": "what about meals?",
                "standalone_question": "meal per-diem allowance on business trips",
                "retrieved_docs": chunks,
            },
            llm_client=mock_llm,
        )

    sent_prompt = mock_llm.generate_content_async.call_args[0][0]
    assert "meal per-diem allowance on business trips" in sent_prompt
    assert out["is_relevant"] is True
    assert [c.chunk_id for c in out["relevant_docs"]] == ["c1"]
    _llm_breaker.reset()


@pytest.mark.asyncio
async def test_verify_faithfulness_fails_open_on_parse_error_but_respects_explicit_false() -> None:
    """Verify verify_faithfulness fails open on malformed JSON, but rejects explicit false."""
    _llm_breaker.reset()
    bad_llm = MagicMock()
    bad_llm.generate_content_async = AsyncMock(
        return_value=MagicMock(text="unparseable output", usage_metadata=None)
    )
    out_err = await verify_faithfulness_node(
        state={"answer": "Meal per-diem is $75/day.", "relevant_docs": [_chunk()]},
        llm_client=bad_llm,
    )
    assert out_err["is_faithful"] is True

    false_llm = MagicMock()
    false_llm.generate_content_async = AsyncMock(
        return_value=MagicMock(
            text='{"faithful": false, "score": 0.1, "issues": ["unsupported claim"]}',
            usage_metadata=None,
        )
    )
    with patch("backend.agent.nodes.settings") as mock_settings:
        mock_settings.FAITHFULNESS_CHECK_ENABLED = True
        mock_settings.GEMINI_MODEL = "models/gemini-3-flash-preview"
        mock_settings.GEMINI_FALLBACK_MODEL = ""
        mock_settings.GROQ_API_KEY = ""
        mock_settings.NVIDIA_API_KEY = ""
        mock_settings.GEMINI_INPUT_COST_PER_M = 0.075
        mock_settings.GEMINI_OUTPUT_COST_PER_M = 0.30
        out_false = await verify_faithfulness_node(
            state={"answer": "Meal per-diem is $500/day.", "relevant_docs": [_chunk()]},
            llm_client=false_llm,
        )
    assert out_false["is_faithful"] is False
    _llm_breaker.reset()


@pytest.mark.asyncio
async def test_grade_relevance_cohere_fast_pass_skips_llm() -> None:
    """Verify high Cohere rerank scores fast-pass without an LLM call."""
    _llm_breaker.reset()
    mock_llm = MagicMock()
    mock_llm.generate_content_async = AsyncMock()

    chunks = [_chunk("c1", rerank_score=0.72), _chunk("c2", rerank_score=0.05)]
    with patch("backend.agent.nodes.settings") as mock_settings:
        mock_settings.COHERE_FAST_PASS_THRESHOLD = 0.35
        out = await grade_relevance_node(
            state={"question": "what is the meal allowance?", "retrieved_docs": chunks},
            llm_client=mock_llm,
        )

    assert out["is_relevant"] is True
    assert [c.chunk_id for c in out["relevant_docs"]] == ["c1"]
    assert mock_llm.generate_content_async.call_count == 0


def test_route_faithfulness_preserves_high_score_answers() -> None:
    """Verify _route_faithfulness only falls back when faithfulness_score < 0.5."""
    from langgraph.graph import END

    from backend.agent.graph import WorkspaceRAGGraph

    assert WorkspaceRAGGraph._route_faithfulness({"is_faithful": True, "faithfulness_score": 1.0}) == END
    assert WorkspaceRAGGraph._route_faithfulness({"is_faithful": False, "faithfulness_score": 0.95}) == END
    assert WorkspaceRAGGraph._route_faithfulness({"is_faithful": False, "faithfulness_score": 0.2}) == "fallback"


@pytest.mark.asyncio
async def test_generate_answer_never_returns_empty_on_truncated_reasoning() -> None:
    """Verify generate_answer_node falls back to _SAFE_ANSWER instead of returning ''."""
    from backend.agent.nodes import _SAFE_ANSWER, _strip_reasoning, generate_answer_node

    assert _strip_reasoning("<think>truncated reasoning without closing tag") == ""

    _llm_breaker.reset()
    mock_llm = MagicMock()
    mock_llm.generate_content_async = AsyncMock(
        return_value=MagicMock(text="   ", usage_metadata=None)
    )
    with patch("backend.agent.nodes.settings") as mock_settings:
        mock_settings.GEMINI_MODEL = "models/gemini-3-flash-preview"
        mock_settings.GEMINI_FALLBACK_MODEL = ""
        mock_settings.GROQ_API_KEY = ""
        mock_settings.NVIDIA_API_KEY = ""
        mock_settings.GEMINI_INPUT_COST_PER_M = 0.075
        mock_settings.GEMINI_OUTPUT_COST_PER_M = 0.30
        out = await generate_answer_node(
            state={"question": "what is data retention?", "relevant_docs": [_chunk()]},
            llm_client=mock_llm,
        )
    assert out["answer"] == _SAFE_ANSWER
    _llm_breaker.reset()


def test_extract_json_handles_control_characters() -> None:
    """Verify _extract_json tolerates raw newlines inside JSON string values."""
    raw = '{"faithfulness": 0.9, "reasoning": "Line one\nLine two"}'
    parsed = _extract_json(raw)
    assert parsed["faithfulness"] == 0.9
    assert "Line two" in parsed["reasoning"]


@pytest.mark.asyncio
async def test_cohere_reranker_falls_back_to_rrf_on_api_error() -> None:
    """Verify CohereReranker falls back to RRF order instead of crashing on API errors."""
    from backend.retrieval.reranker import CohereReranker

    reranker = CohereReranker(api_key="test-key")
    reranker._client = MagicMock()
    reranker._client.rerank = AsyncMock(side_effect=RuntimeError("429 too many requests"))

    chunks = [_chunk("c1"), _chunk("c2"), _chunk("c3")]
    with patch("backend.retrieval.reranker.asyncio.sleep", new_callable=AsyncMock):
        out = await reranker.rerank(query="meal allowance", chunks=chunks, top_n=2)

    assert [c.chunk_id for c in out] == ["c1", "c2"]
    assert reranker._client.rerank.call_count == 2


@pytest.mark.asyncio
async def test_groq_failover_chain_before_nvidia_nim() -> None:
    """Verify Groq is tried before NVIDIA NIM when Gemini fails, and falls through if Groq fails."""
    _llm_breaker.reset()
    failing_client = MagicMock()
    failing_client.generate_content_async = AsyncMock(side_effect=RuntimeError("429 quota"))

    with patch("backend.agent.nodes._groq_generate_with_usage", new_callable=AsyncMock) as mock_groq, \
         patch("backend.agent.nodes._nvidia_nim_generate_with_usage", new_callable=AsyncMock) as mock_nim, \
         patch("backend.agent.nodes.asyncio.sleep", new_callable=AsyncMock), \
         patch("backend.agent.nodes.settings") as mock_settings:
        mock_settings.GEMINI_MODEL = "models/gemini-3-flash-preview"
        mock_settings.GEMINI_FALLBACK_MODEL = ""
        mock_settings.GROQ_API_KEY = "gsk-test"
        mock_settings.GROQ_FAST_MODEL = "openai/gpt-oss-20b"
        mock_settings.NVIDIA_API_KEY = "nvapi-test"
        mock_settings.NVIDIA_FAST_MODEL = "nvidia/test"

        mock_groq.return_value = ("groq-ok", {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7})
        text1, _ = await _gemini_generate_with_usage(failing_client, "hi")
        assert text1 == "groq-ok"
        assert mock_nim.call_count == 0

        # If Groq fails, breaker trips and falls through to NVIDIA NIM
        mock_groq.side_effect = RuntimeError("429 groq limit")
        mock_nim.return_value = ("nim-ok", {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7})
        text2, _ = await _gemini_generate_with_usage(failing_client, "hi again")
        assert text2 == "nim-ok"
        assert _llm_breaker.is_open("groq")

    _llm_breaker.reset()



