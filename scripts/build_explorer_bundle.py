# Copyright 2026 WeightLabs. Licensed under the Apache License, Version 2.0.
"""Build the static JSON benchmark + trajectory bundle for the Trajectory Explorer UI."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any


def _extract_stage_metrics(payload: dict[str, Any], preferred_key: str = "sft") -> dict[str, Any]:
    if "variants" in payload:
        variants = payload["variants"]
        data = variants.get(preferred_key) or next(iter(variants.values()))
    else:
        data = payload
    return {
        "label": data.get("label", ""),
        "tasks": int(data.get("tasks", 0)),
        "solved_085": int(data.get("solved_085", 0)),
        "solve_rate": float(data.get("solve_rate", 0.0)),
        "mean_wss": float(data.get("mean_wss", 0.0)),
        "mean_reward": float(data.get("mean_reward", 0.0)),
        "exec_rate": float(data.get("exec_rate", 0.0)),
        "format_rate": float(data.get("format_rate", 0.0)),
        "per_family": data.get("per_family", {}),
    }


def _truncate_messages(messages: list[dict[str, Any]], max_chars: int = 2400) -> list[dict[str, str]]:
    out: list[dict[str, str]] = []
    for msg in messages:
        content = str(msg.get("content", ""))
        if len(content) > max_chars:
            content = content[:max_chars] + "\n... [truncated]"
        out.append({"role": str(msg.get("role", "user")), "content": content})
    return out


def _select_demo_trajectories(
    trace_sources: list[tuple[str, Path | None]],
    *,
    max_per_family: int = 2,
    max_msg_chars: int = 2400,
) -> list[dict[str, Any]]:
    by_family: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for stage_name, path in trace_sources:
        if path is None or not path.exists():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            sc = row.get("scorecard", {})
            by_family[str(row.get("family", "unknown"))].append(
                {
                    "stage": stage_name,
                    "task_id": row.get("task_id", ""),
                    "family": row.get("family", ""),
                    "seed": row.get("seed"),
                    "difficulty": row.get("difficulty"),
                    "wss": float(sc.get("wss", 0.0)),
                    "reward": float(row.get("reward", 0.0)),
                    "exec_ok": bool(row.get("exec_ok", False)),
                    "format_ok": bool(row.get("format_ok", False)),
                    "scorecard": sc,
                    "messages": _truncate_messages(row.get("messages", []), max_chars=max_msg_chars),
                }
            )

    selected: list[dict[str, Any]] = []
    for fam in sorted(by_family):
        # Prefer highest WSS, breaking ties by preferring later RL stages (grpo_r2 > grpo_r1 > sft)
        stage_rank = {"grpo_r2": 3, "grpo_r1": 2, "sft": 1, "base": 0}
        ranked = sorted(
            by_family[fam],
            key=lambda r: (round(r["wss"], 4), stage_rank.get(r["stage"], 0), r["reward"]),
            reverse=True,
        )
        seen_tasks: set[tuple[str, Any]] = set()
        for item in ranked:
            key = (item["stage"], item["task_id"])
            if key in seen_tasks:
                continue
            seen_tasks.add(key)
            selected.append(item)
            if len([x for x in selected if x["family"] == fam]) >= max_per_family:
                break
    return selected


def build_bundle(
    *,
    base_json: Path | None = None,
    sft_json: Path | None = None,
    grpo_r1_json: Path | None = None,
    grpo_r2_json: Path | None = None,
    modal_json: Path | None = None,
    sft_traces: Path | None = None,
    grpo_r1_traces: Path | None = None,
    grpo_r2_traces: Path | None = None,
    max_per_family: int = 2,
) -> dict[str, Any]:
    """Assemble verified WeightSpaceGym ladder metrics, Modal stats, and curated episodes."""
    stages: dict[str, Any] = {}
    stage_inputs = [
        ("base", base_json, "base"),
        ("sft", sft_json, "sft"),
        ("grpo_r1", grpo_r1_json, "sft"),
        ("grpo_r2", grpo_r2_json, "sft"),
    ]
    for name, path, vkey in stage_inputs:
        if path is not None and path.exists():
            payload = json.loads(path.read_text(encoding="utf-8"))
            stages[name] = _extract_stage_metrics(payload, preferred_key=vkey)

    modal_data = json.loads(modal_json.read_text(encoding="utf-8")) if (modal_json and modal_json.exists()) else None
    trajectories = _select_demo_trajectories(
        [
            ("grpo_r2", grpo_r2_traces),
            ("grpo_r1", grpo_r1_traces),
            ("sft", sft_traces),
        ],
        max_per_family=max_per_family,
    )

    return {
        "schema_version": 1,
        "model": "thinkingmachines/Inkling-2-Mini",
        "environment": "WeightLabs/WeightSpaceGym",
        "stages": stages,
        "modal_benchmark": modal_data,
        "trajectories": trajectories,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build static JSON bundle for WeightSpaceGym Trajectory Explorer.")
    ap.add_argument("--base-json", type=Path, default=Path("/tmp/eval_pull/gym_base_salvaged.json"))
    ap.add_argument("--sft-json", type=Path, default=Path("/tmp/eval_pull/sft_only_gym_r3/gym_eval_summary.json"))
    ap.add_argument("--grpo-r1-json", type=Path, default=Path("/tmp/eval_pull/grpo_r1_gym_r3/gym_eval_summary.json"))
    ap.add_argument("--grpo-r2-json", type=Path, default=Path("/tmp/eval_pull/grpo_r2_gym_r3/gym_eval_summary.json"))
    ap.add_argument("--modal-json", type=Path, default=Path("/tmp/eval_pull/modal_benchmark.json"))
    ap.add_argument("--sft-traces", type=Path, default=Path("/tmp/eval_pull/sft_only_gym_r3/gym_sft.jsonl"))
    ap.add_argument("--grpo-r1-traces", type=Path, default=Path("/tmp/eval_pull/grpo_r1_gym_r3/gym_sft.jsonl"))
    ap.add_argument("--grpo-r2-traces", type=Path, default=Path("/tmp/eval_pull/grpo_r2_gym_r3/gym_sft.jsonl"))
    ap.add_argument("--max-per-family", type=int, default=2)
    ap.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "explorer" / "data" / "benchmark_bundle.json",
    )
    args = ap.parse_args(argv)

    bundle = build_bundle(
        base_json=args.base_json,
        sft_json=args.sft_json,
        grpo_r1_json=args.grpo_r1_json,
        grpo_r2_json=args.grpo_r2_json,
        modal_json=args.modal_json,
        sft_traces=args.sft_traces,
        grpo_r1_traces=args.grpo_r1_traces,
        grpo_r2_traces=args.grpo_r2_traces,
        max_per_family=args.max_per_family,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(bundle, indent=2) + "\n", encoding="utf-8")
    print(
        f"Wrote {args.out}: stages={list(bundle['stages'])}, "
        f"modal={bundle['modal_benchmark'] is not None}, trajectories={len(bundle['trajectories'])}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
