"""FastAPI router for RAG benchmark evaluations.

Exposes endpoints for the Web UI Evaluations tab to fetch the latest saved
benchmark report or trigger a live LLM-as-a-Judge evaluation run against the
current knowledge base.
"""

from __future__ import annotations

import json
from typing import Any

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel

from backend.core.config import get_settings
from backend.core.logging import get_logger
from backend.evals.run_benchmarks import (
    LATEST_RESULTS_PATH,
    load_evaluation_dataset,
    run_evaluation,
)

logger = get_logger(__name__)

router = APIRouter(prefix="/evals", tags=["Evaluations"])


class EvalRunRequest(BaseModel):
    """Optional parameters for triggering a live evaluation run."""

    user_email: str | None = None
    judge_mode: str = "llm"


@router.get(
    "/latest",
    summary="Get latest saved evaluation results",
    description=(
        "Returns the most recent saved benchmark scorecard and per-question "
        "breakdown, or dataset metadata if no live run has been saved yet."
    ),
)
async def get_latest_evals() -> dict[str, Any]:
    """Return the latest saved evaluation results or dataset summary."""
    settings = get_settings()
    dataset = load_evaluation_dataset()
    if LATEST_RESULTS_PATH.exists():
        try:
            data = json.loads(LATEST_RESULTS_PATH.read_text(encoding="utf-8"))
            data["has_results"] = True
            data["live_evals_enabled"] = settings.ENABLE_LIVE_EVALS_UI
            return data
        except Exception as exc:
            logger.warning("failed_to_read_latest_evals", error=str(exc))

    return {
        "has_results": False,
        "live_evals_enabled": settings.ENABLE_LIVE_EVALS_UI,
        "num_samples": len(dataset),
        "dataset": [
            {
                "category": item.get("category", "general"),
                "question": item.get("question", ""),
                "ground_truth": item.get("ground_truth", ""),
                "doc_title": item.get("doc_title", ""),
            }
            for item in dataset
        ],
    }


@router.post(
    "/run",
    summary="Run live evaluation benchmark",
    description=(
        "Executes the golden evaluation dataset against the live RAG graph "
        "using LLM-as-a-Judge scoring and persists the results."
    ),
)
async def trigger_eval_run(
    request: Request,
    body: EvalRunRequest | None = None,
) -> dict[str, Any]:
    """Run the full golden dataset evaluation against the live RAG pipeline."""
    if not get_settings().ENABLE_LIVE_EVALS_UI:
        raise HTTPException(
            status_code=403,
            detail="Live evaluation runs from the UI are disabled in this environment.",
        )
    rag_graph = getattr(request.app.state, "rag_graph", None)
    if rag_graph is None:
        raise HTTPException(status_code=503, detail="RAG graph is not initialized.")

    user_email = body.user_email if body else None
    judge_mode = body.judge_mode if body else "llm"

    logger.info("eval_api_run_started", user_email=user_email, judge_mode=judge_mode)
    metrics = await run_evaluation(
        rag_graph=rag_graph,
        user_email=user_email,
        judge_mode=judge_mode,
        save_report=True,
    )
    metrics["has_results"] = True
    return metrics
