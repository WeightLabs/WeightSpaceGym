"""Halo-compatible text-only SFT and Offline GRPO dataset exporters."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Iterable

from .types import EpisodeResult


def _sanitize_text_messages(messages: list[dict[str, str]]) -> list[dict[str, str]]:
    """Ensure every message has plain string role + content (required by Inkling text path)."""
    cleaned: list[dict[str, str]] = []
    for m in messages:
        role = str(m.get("role", "user"))
        content = m.get("content", "")
        if not isinstance(content, str):
            content = json.dumps(content)
        cleaned.append({"role": role, "content": content})
    return cleaned


def export_sft_jsonl(
    episodes: Iterable[EpisodeResult],
    out_path: Path,
    *,
    system_prompt: str | None = None,
    min_wss: float = 0.85,
) -> dict[str, int]:
    """Write Halo text-only SFT JSONL keeping verified high-WSS trajectories."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    kept = 0
    skipped = 0
    with out_path.open("w", encoding="utf-8") as fh:
        for ep in episodes:
            if not ep.exec_ok or not ep.format_ok or ep.scorecard.wss < min_wss:
                skipped += 1
                continue
            msgs = _sanitize_text_messages(ep.messages)
            if system_prompt and (not msgs or msgs[0]["role"] != "system"):
                msgs = [{"role": "system", "content": system_prompt}, *msgs]
            fh.write(
                json.dumps(
                    {
                        "task_id": ep.task_id,
                        "family": ep.family,
                        "wss": ep.scorecard.wss,
                        "messages": msgs,
                    }
                )
                + "\n"
            )
            kept += 1
    return {"written": kept, "skipped": skipped}


def export_offline_grpo_jsonl(
    grouped_episodes: Iterable[tuple[list[dict[str, str]], list[EpisodeResult]]],
    out_path: Path,
    *,
    drop_zero_std: bool = True,
    min_group_size: int = 2,
) -> dict[str, int]:
    """Write Halo Offline GRPO JSONL (`prompt`, `completions`, `rewards`).

    Follows Halo's Offline GRPO row format where each row contains one prompt
    plus G completions and G scalar rewards normalized within that group.
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    dropped_zero_std = 0
    dropped_small = 0

    with out_path.open("w", encoding="utf-8") as fh:
        for prompt_msgs, group in grouped_episodes:
            if len(group) < min_group_size:
                dropped_small += 1
                continue
            rewards = [float(ep.reward) for ep in group]
            mean_r = sum(rewards) / len(rewards)
            var_r = sum((r - mean_r) ** 2 for r in rewards) / len(rewards)
            if drop_zero_std and math.sqrt(var_r) < 1e-6:
                dropped_zero_std += 1
                continue

            prompt = _sanitize_text_messages(prompt_msgs)
            completions = [_sanitize_text_messages(ep.messages) for ep in group]
            fh.write(
                json.dumps(
                    {
                        "prompt": prompt,
                        "completions": completions,
                        "rewards": rewards,
                        "task_id": group[0].task_id,
                        "family": group[0].family,
                    }
                )
                + "\n"
            )
            written += 1

    return {
        "written": written,
        "dropped_zero_std": dropped_zero_std,
        "dropped_small_group": dropped_small,
    }
