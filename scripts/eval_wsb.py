# Copyright 2026 WeightLabs. Licensed under the Apache License, Version 2.0.
"""Evaluate an OpenAI-compatible served Inkling endpoint on held-out WeightSpaceBench V1.0."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any


def _load_wsb_runner(wsb_dir: Path):
    """Add `wsb_dir` to sys.path and load `scripts/run_v1_cloud.py` without module-name collision."""
    resolved = wsb_dir.resolve()
    if str(resolved) not in sys.path:
        sys.path.insert(0, str(resolved))
    runner_path = resolved / "scripts" / "run_v1_cloud.py"
    spec = importlib.util.spec_from_file_location("wsb_run_v1_cloud", runner_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load WSB runner from {runner_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def make_openai_compat_client(
    *,
    base_url: str,
    api_key: str,
    model: str,
    max_tokens: int,
    temperature: float,
    CompletionCls: Any,
    InfraErrorCls: Any,
):
    """Build a lightweight OpenAI-compatible client (omits reasoning_effort for vLLM/SGLang)."""
    import openai

    class OpenAICompatClient:
        """OpenAI-compatible client implementing WSB's LLMClient protocol."""

        def __init__(self) -> None:
            self.client = openai.OpenAI(base_url=base_url, api_key=api_key, max_retries=4)
            self.model = model
            self.max_tokens = max_tokens
            self.temperature = temperature

        def complete(self, system: str, messages: list[dict[str, str]]) -> Any:
            t0 = time.monotonic()
            try:
                resp = self.client.chat.completions.create(
                    model=self.model,
                    max_tokens=self.max_tokens,
                    temperature=self.temperature,
                    messages=[{"role": "system", "content": system}, *messages],
                )
            except (openai.RateLimitError, openai.APIConnectionError, openai.InternalServerError) as exc:
                raise InfraErrorCls(f"{type(exc).__name__}: {exc}") from exc
            except openai.APIStatusError as exc:
                if exc.status_code >= 500 or exc.status_code in (401, 402, 403, 429, 529):
                    raise InfraErrorCls(f"{type(exc).__name__}: {exc}") from exc
                raise

            choice = resp.choices[0]
            text = choice.message.content or ""
            usage = getattr(resp, "usage", None)
            tok_in = int(getattr(usage, "prompt_tokens", 0) or 0)
            tok_out = int(getattr(usage, "completion_tokens", 0) or 0)
            return CompletionCls(
                text=text,
                tokens_in=tok_in,
                tokens_out=tok_out,
                stop_reason=choice.finish_reason or "",
                model=getattr(resp, "model", None) or self.model,
                request_id=getattr(resp, "id", "") or "",
                latency_s=time.monotonic() - t0,
            )

    return OpenAICompatClient()


def summarize_results(jsonl_path: Path, *, model_label: str, mode: str) -> dict[str, Any]:
    """Compute per-suite and overall 5-axis Scorecard summary from WSB JSONL output."""
    latest: dict[tuple[str, str, str], dict[str, Any]] = {}
    if jsonl_path.exists():
        for line in jsonl_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if str(row.get("model")) == model_label and str(row.get("mode")) == mode:
                latest[(str(row["task_id"]), str(row["mode"]), str(row["model"]))] = row

    by_suite: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in latest.values():
        by_suite[str(row.get("bench", "unknown"))].append(row)

    def _agg(rows: list[dict[str, Any]]) -> dict[str, Any]:
        if not rows:
            return {"tasks": 0, "solved": 0, "solved_pct": 0.0, "mean_wss": 0.0}
        scs = [r.get("scorecard", {}) for r in rows]
        n = len(rows)
        solved = sum(1 for r in rows if r.get("solved"))
        effs = [float(s["efficacy"]) for s in scs if s.get("efficacy") is not None]
        return {
            "tasks": n,
            "solved": solved,
            "solved_pct": round(100.0 * solved / n, 2),
            "mean_wss": round(sum(float(s.get("wss", r.get("wss", 0.0))) for r, s in zip(rows, scs)) / n, 4),
            "mean_triage": round(sum(float(s.get("triage", 0.0)) for s in scs) / n, 4),
            "mean_localization": round(sum(float(s.get("localization", 0.0)) for s in scs) / n, 4),
            "mean_efficacy": round(sum(effs) / len(effs), 4) if effs else None,
            "mean_specificity": round(sum(float(s.get("specificity", 0.0)) for s in scs) / n, 4),
        }

    all_rows = list(latest.values())
    overall = _agg(all_rows)
    return {
        "model": model_label,
        "mode": mode,
        "total": overall["tasks"],
        "solved": overall["solved"],
        "solved_pct": overall["solved_pct"],
        "overall_mean_wss": overall["mean_wss"],
        "overall": overall,
        "per_suite": {suite: _agg(srows) for suite, srows in sorted(by_suite.items())},
    }


def main(argv: list[str] | None = None) -> int:
    default_wsb = Path(__file__).resolve().parents[2] / "WeightSpaceBench"
    ap = argparse.ArgumentParser(description="Evaluate an OpenAI-compatible served checkpoint on WeightSpaceBench V1.0.")
    ap.add_argument("--wsb-dir", type=Path, default=default_wsb, help="Path to WeightSpaceBench repo checkout.")
    ap.add_argument("--base-url", default=os.environ.get("OPENAI_BASE_URL", "http://127.0.0.1:8000/v1"))
    ap.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY", "EMPTY"))
    ap.add_argument("--model", required=True, help="Served model name/ID sent to the endpoint.")
    ap.add_argument("--bench", choices=("lm", "backdoor", "vision", "control", "compile", "all"), default="all")
    ap.add_argument("--mode", choices=("open", "interp", "weights"), default="open")
    ap.add_argument("--tracks", nargs="*", default=None)
    ap.add_argument("--tasks", nargs="*", default=None)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--out", type=Path, required=True, help="Output JSONL path for per-episode results.")
    ap.add_argument("--summary-out", type=Path, default=None, help="Optional compact summary JSON output path.")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--require-sandbox", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)

    if args.require_sandbox:
        os.environ["WSPB_REQUIRE_SANDBOX"] = "1"

    wsb_runner = _load_wsb_runner(args.wsb_dir)
    from wspb.harness.clients import Completion, InfraError

    entries = wsb_runner.resolve_tasks(args.bench, args.tracks, args.tasks)
    model_label = f"openai-compat:{args.model}"

    if args.dry_run:
        done = wsb_runner.load_completed(args.out) if args.resume else set()
        todo = [e for e in entries if (e[2], args.mode, model_label) not in done]
        print(f"Dry run: {len(todo)}/{len(entries)} WSB tasks queued (mode={args.mode}, model={model_label})")
        return 0

    wsb_runner.run_suite(
        entries,
        mode=args.mode,
        model_spec=model_label,
        out_path=args.out,
        workers=args.workers,
        resume=args.resume,
        stagger_s=0.1,
        client_factory=lambda: make_openai_compat_client(
            base_url=args.base_url,
            api_key=args.api_key,
            model=args.model,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            CompletionCls=Completion,
            InfraErrorCls=InfraError,
        ),
    )

    summary = summarize_results(args.out, model_label=model_label, mode=args.mode)
    if args.summary_out is not None:
        args.summary_out.parent.mkdir(parents=True, exist_ok=True)
        args.summary_out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
