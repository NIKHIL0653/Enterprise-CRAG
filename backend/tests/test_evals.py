"""Unit tests for offline evaluation suite utilities and dataset contracts."""
from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.api.v1.evals import router as evals_router
from backend.evals.generate_dataset import (
    extract_json,
    generate_dataset,
    get_mock_chunks,
)
from backend.evals.run_benchmarks import (
    GOLDEN_DATASET,
    compute_answer_relevance,
    compute_context_hit,
    compute_faithfulness_score,
    evaluate_single_query,
    llm_judge_sample,
    load_evaluation_dataset,
)


def test_golden_dataset_structure() -> None:
    """Validate that every sample in the golden dataset adheres to the schema."""
    assert len(GOLDEN_DATASET) >= 5
    required_keys = {"question", "ground_truth", "user_email", "category"}

    for idx, sample in enumerate(GOLDEN_DATASET):
        missing = required_keys - set(sample.keys())
        assert not missing, f"Sample #{idx} missing required keys: {missing}"
        assert len(sample["question"].strip()) > 5
        assert len(sample["ground_truth"].strip()) > 5
        assert "@" in sample["user_email"]


def test_compute_faithfulness_score() -> None:
    """Test keyword-overlap faithfulness score calculation."""
    # Complete match
    contexts = ["The company remote work policy allows full-time remote."]
    answer = "The company remote work policy allows full-time remote."
    score = compute_faithfulness_score(answer, contexts)
    assert score == 1.0

    # Partial match
    answer_partial = "The company allows full-time remote in Antarctica."
    score_partial = compute_faithfulness_score(answer_partial, contexts)
    assert 0.0 < score_partial < 1.0

    # Safe fallback refusal on ungrounded query
    fallback_ans = "I don't have sufficient documentation in the connected Google Workspace to answer your question."
    assert compute_faithfulness_score(fallback_ans, [], category="negative_fallback") == 1.0

    # Empty inputs
    assert compute_faithfulness_score("", contexts) == 0.0
    assert compute_faithfulness_score(answer, []) == 0.0


def test_compute_answer_relevance() -> None:
    """Test keyword-overlap answer relevance calculation."""
    question = "What is the annual equipment stipend?"
    answer = "The annual equipment stipend is $1500."
    score = compute_answer_relevance(question, answer)
    assert score > 0.5

    # Completely irrelevant answer
    answer_irrelevant = "Bananas are yellow fruit grown in tropical climates."
    assert compute_answer_relevance(question, answer_irrelevant) == 0.0

    # Empty answer
    assert compute_answer_relevance(question, "") == 0.0


@pytest.mark.asyncio
async def test_evaluate_single_query_sse_parser() -> None:
    """Test that evaluate_single_query correctly parses an SSE stream."""
    sample = {
        "question": "What is the remote work policy?",
        "ground_truth": "Full time remote allowed.",
        "user_email": "test@acme.com",
    }

    sse_lines = [
        "data: Full\n",
        "data: time\n",
        "data: remote\n",
        "data: allowed.\n",
        "data: [DONE]\n",
        'data: {"citations": [{"excerpt": "Remote policy excerpt"}], "total_tokens": 120, "cost_usd": 0.000015, "latency_ms": 150}\n',
    ]

    mock_response = MagicMock()
    mock_response.raise_for_status = MagicMock()

    async def mock_aiter_lines():
        for line in sse_lines:
            yield line

    mock_response.aiter_lines = mock_aiter_lines

    mock_client = MagicMock()

    class MockStreamContext:
        async def __aenter__(self):
            return mock_response

        async def __aexit__(self, exc_type, exc_val, exc_tb):
            return None

    mock_client.stream = MagicMock(return_value=MockStreamContext())

    result = await evaluate_single_query(mock_client, sample)
    assert result["answer"] == "Full time remote allowed."
    assert result["contexts"] == ["Remote policy excerpt"]
    assert result["total_tokens"] == 120
    assert result["cost_usd"] == 0.000015


def test_load_evaluation_dataset_from_disk(tmp_path) -> None:
    """Test loading a custom JSONL evaluation dataset."""
    test_jsonl = tmp_path / "custom_eval.jsonl"
    test_jsonl.write_text(
        '{"category": "test", "question": "What is Q?", "ground_truth": "Ans A", "user_email": "u@a.com"}\n'
        '{"category": "test2", "question": "What is Q2?", "ground_truth": "Ans B", "user_email": "u@a.com"}\n',
        encoding="utf-8",
    )
    dataset = load_evaluation_dataset(test_jsonl)
    assert len(dataset) == 2
    assert dataset[0]["question"] == "What is Q?"
    assert dataset[1]["ground_truth"] == "Ans B"


def test_load_evaluation_dataset_fallback_missing_file() -> None:
    """Test fallback when specified dataset path does not exist."""
    dataset = load_evaluation_dataset("non_existent_file_path_12345.jsonl")
    assert len(dataset) >= 5
    valid_categories = {
        "architecture", "reranking", "guardrails", "caching", "security",
        "negative_fallback", "policy", "stipend", "strategy", "engineering",
    }
    assert dataset[0]["category"] in valid_categories


def test_generate_dataset_extract_json() -> None:
    """Test JSON extraction from model response prose."""
    raw = 'Here is the response:\n```json\n{"question": "How to deploy?", "ground_truth": "Run script", "category": "engineering"}\n```'
    parsed = extract_json(raw)
    assert parsed["question"] == "How to deploy?"
    assert parsed["category"] == "engineering"

    with pytest.raises(ValueError, match="No JSON object"):
        extract_json("No json here")


@pytest.mark.asyncio
async def test_generate_dataset_dry_run(tmp_path) -> None:
    """Test offline synthetic dataset generation."""
    out_file = tmp_path / "synthetic.jsonl"
    mock_chunks = get_mock_chunks(3)
    assert len(mock_chunks) == 3

    items = await generate_dataset(limit=2, output_path=str(out_file), dry_run=True)
    assert len(items) == 2
    assert out_file.exists()

    # Verify file content
    lines = out_file.read_text(encoding="utf-8").strip().split("\n")
    assert len(lines) == 2
    first_item = lines[0]
    assert "question" in first_item
    assert "ground_truth" in first_item


def test_compute_context_hit() -> None:
    """Test source document citation hit matching."""
    assert compute_context_hit("remote_work_policy.md", ["remote_work_policy.md"]) == 1.0
    assert compute_context_hit("remote_work_policy.md", ["engineering_onboarding.md"]) == 0.0
    assert compute_context_hit("", [], category="negative_fallback") == 1.0


@pytest.mark.asyncio
async def test_llm_judge_sample_mocked() -> None:
    """Test LLM-as-a-Judge JSON parsing and negative_fallback handling."""
    mock_llm = MagicMock()
    mock_resp = MagicMock()
    mock_resp.text = '{"faithfulness": 0.95, "answer_relevance": 0.9, "answer_correctness": 0.88, "reasoning": "Accurate."}'
    mock_llm.generate_content_async = AsyncMock(return_value=mock_resp)

    scored = await llm_judge_sample(
        llm_client=mock_llm,
        question="What is the stipend?",
        answer="The stipend is $1,500 per year.",
        contexts=["Annual Equipment Allowance: $1,500 per calendar year."],
        ground_truth="The company provides a $1,500 annual equipment allowance.",
        category="policy",
    )
    assert scored["faithfulness"] == 0.95
    assert scored["answer_relevance"] == 0.9
    assert scored["answer_correctness"] == 0.88
    assert scored["reasoning"] == "Accurate."

    neg = await llm_judge_sample(
        llm_client=mock_llm,
        question="What is the cafeteria sauce?",
        answer="I don't have sufficient documentation to answer this.",
        contexts=[],
        ground_truth="I don't have sufficient documentation.",
        category="negative_fallback",
    )
    assert neg["faithfulness"] == 1.0


def test_evals_latest_endpoint() -> None:
    """Test GET /api/v1/evals/latest returns valid JSON structure."""
    test_app = FastAPI()
    test_app.include_router(evals_router, prefix="/api/v1")
    client = TestClient(test_app)
    resp = client.get("/api/v1/evals/latest")
    assert resp.status_code == 200
    data = resp.json()
    assert "has_results" in data
    assert "num_samples" in data


@pytest.mark.asyncio
async def test_batched_grade_relevance_node() -> None:
    """Test batched relevance grading parses multi-chunk JSON in a single call."""
    from backend.agent.nodes import grade_relevance_node
    from backend.models import DocumentChunk

    chunks = [
        DocumentChunk(
            chunk_id="c1",
            doc_id="d1",
            doc_title="policy.md",
            source_url="https://example.com/1",
            content="Home office stipend is $1500.",
            token_count=10,
            chunk_index=0,
        ),
        DocumentChunk(
            chunk_id="c2",
            doc_id="d2",
            doc_title="paper.pdf",
            source_url="https://example.com/2",
            content="Unrelated attention mechanism equation.",
            token_count=10,
            chunk_index=0,
        ),
    ]
    mock_llm = MagicMock()
    mock_resp = MagicMock()
    mock_resp.text = '{"grades": [{"index": 0, "relevant": true, "score": 0.92}, {"index": 1, "relevant": false, "score": 0.1}]}'
    mock_resp.usage_metadata = None
    mock_llm.generate_content_async = AsyncMock(return_value=mock_resp)

    out = await grade_relevance_node(
        state={"question": "What is the stipend?", "retrieved_docs": chunks},
        llm_client=mock_llm,
    )
    assert out["is_relevant"] is True
    assert len(out["relevant_docs"]) == 1
    assert out["relevant_docs"][0].chunk_id == "c1"
    assert mock_llm.generate_content_async.call_count == 1


@pytest.mark.asyncio
async def test_run_evaluation_logs_langfuse_scores(monkeypatch) -> None:
    """Verify run_evaluation attaches 4 metrics via Langfuse create_score()."""
    from backend.evals import run_benchmarks

    mock_lf = MagicMock()
    mock_lf.create_score = MagicMock()
    mock_lf.flush = MagicMock()
    monkeypatch.setattr(run_benchmarks, "Langfuse", MagicMock(return_value=mock_lf))

    mock_graph = MagicMock()
    mock_graph.run = AsyncMock(
        return_value={
            "answer": "The stipend is $1,500 per year.",
            "citations": [{"doc_title": "remote_work_policy.md", "excerpt": "$1,500 annual allowance"}],
            "token_usage": {"total_tokens": 50, "total_cost_usd": 0.0001},
            "trace_id": "otel-trace-1234",
            "trace_url": "https://cloud.langfuse.com/trace/otel-trace-1234",
        }
    )

    sample = [
        {
            "category": "policy",
            "doc_title": "remote_work_policy.md",
            "question": "What is the stipend?",
            "ground_truth": "The stipend is $1,500 per year.",
            "user_email": "eval@example.com",
        }
    ]
    metrics = await run_benchmarks.run_evaluation(
        dataset=sample,
        dry_run=False,
        rag_graph=mock_graph,
        judge_mode="heuristic",
        save_report=False,
    )
    assert metrics["num_samples"] == 1
    assert mock_lf.create_score.call_count == 4
    logged_names = {c.kwargs["name"] for c in mock_lf.create_score.call_args_list}
    assert logged_names == {"faithfulness", "answer_relevance", "answer_correctness", "context_hit"}
    assert all(c.kwargs["trace_id"] == "otel-trace-1234" for c in mock_lf.create_score.call_args_list)


