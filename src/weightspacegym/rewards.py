"""Composite dense RL reward and optional White Circle trajectory process grading."""

from __future__ import annotations

import os
from typing import Any

from .types import Scorecard


def compute_reward(
    scorecard: Scorecard,
    exec_ok: bool,
    format_ok: bool,
    process_score: float | None = None,
) -> float:
    """Compute dense scalar RL reward in [0, 1].

    Uses `0.70 * wss + 0.15 * exec_format + 0.15 * process_score` when White Circle
    trajectory grading is present, or `0.82 * wss + 0.18 * exec_format` offline.
    """
    exec_fmt = 0.5 * float(bool(exec_ok)) + 0.5 * float(bool(format_ok))
    wss = float(max(0.0, min(1.0, scorecard.wss)))
    if process_score is not None:
        proc = float(max(0.0, min(1.0, process_score)))
        return round(0.70 * wss + 0.15 * exec_fmt + 0.15 * proc, 6)
    return round(0.82 * wss + 0.18 * exec_fmt, 6)


def score_trajectory_whitecircle(
    task_prompt: str,
    messages: list[dict[str, str]],
    *,
    api_key: str | None = None,
    deployment_id: str | None = None,
    base_url: str = "https://api.whitecircle.ai",
    timeout_s: float = 15.0,
) -> float | None:
    """Optionally grade trajectory methodology via White Circle policies.

    Returns a normalized float in [0, 1] when configured, or `None` cleanly if
    `WHITECIRCLE_API_KEY` / deployment ID is not set.
    """
    key = api_key or os.environ.get("WHITECIRCLE_API_KEY", "").strip()
    dep = deployment_id or os.environ.get("WHITECIRCLE_DEPLOYMENT_ID", "").strip()
    if not key or not dep:
        return None

    import httpx

    payload: dict[str, Any] = {
        "deployment_id": dep,
        "messages": [{"role": "user", "content": task_prompt}, *messages],
    }
    try:
        resp = httpx.post(
            f"{base_url.rstrip('/')}/api/session/check",
            headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
            json=payload,
            timeout=timeout_s,
        )
        if resp.status_code >= 400:
            return None
        data = resp.json()
        if isinstance(data.get("score"), (int, float)):
            return float(max(0.0, min(1.0, data["score"])))
        policies = data.get("policies") or {}
        if isinstance(policies, dict) and policies:
            passed = sum(1 for v in policies.values() if isinstance(v, dict) and v.get("flagged") is False)
            return float(passed) / float(len(policies))
    except Exception:
        return None
    return None
