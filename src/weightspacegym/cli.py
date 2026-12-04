"""Command-line interface for WeightSpaceGym."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
from pathlib import Path

from .halo_export import export_offline_grpo_jsonl, export_sft_jsonl
from .registry import generate_split, grade_submission, list_families, make_task, reference_solve
from .types import Submission


def _cmd_self_check(seeds: int, difficulty: int) -> int:
    ok = True
    for fam in list_families():
        ref_scores: list[float] = []
        noop_scores: list[float] = []
        for seed in range(seeds):
            spec, oracle = make_task(fam, seed=seed, difficulty=difficulty)
            ref_sub = reference_solve(spec, oracle)
            ref_sc = grade_submission(oracle, ref_sub)
            noop_sc = grade_submission(oracle, Submission(**spec.noop_submission))
            ref_scores.append(ref_sc.wss)
            noop_scores.append(noop_sc.wss)
            if ref_sc.wss < 0.90:
                ok = False
        avg_ref = sum(ref_scores) / len(ref_scores)
        avg_noop = sum(noop_scores) / len(noop_scores)
        print(f"{fam:24s} ref_wss={avg_ref:.3f} (min={min(ref_scores):.3f})  noop_wss={avg_noop:.3f}")
    return 0 if ok else 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="weightspacegym")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("list-families", help="List available procedural WSP task families.")

    sc = sub.add_parser("self-check", help="Run reference solvers and noop baselines across all families.")
    sc.add_argument("--seeds", type=int, default=4)
    sc.add_argument("--difficulty", type=int, default=2)

    gen = sub.add_parser("generate", help="Generate a deterministic JSONL split of task metadata.")
    gen.add_argument("--out", type=Path, required=True)
    gen.add_argument("--seeds-per-family", type=int, default=20)
    gen.add_argument("--difficulties", type=int, nargs="+", default=[1, 2, 3])
    gen.add_argument("--seed-offset", type=int, default=1000)

    ro = sub.add_parser("rollout", help="Collect grouped multi-turn trajectories from an OpenAI-compatible endpoint.")
    ro.add_argument("--model", required=True)
    ro.add_argument("--base-url", default=os.environ.get("OPENAI_BASE_URL", "https://openrouter.ai/api/v1"))
    ro.add_argument("--api-key-env", default="OPENROUTER_API_KEY")
    ro.add_argument("--family", default="all")
    ro.add_argument("--seeds", type=int, default=10)
    ro.add_argument("--difficulty", type=int, default=2)
    ro.add_argument("--group-size", type=int, default=8)
    ro.add_argument("--sft-out", type=Path, default=None)
    ro.add_argument("--grpo-out", type=Path, default=None)
    ro.add_argument("--whitecircle", action="store_true")

    args = ap.parse_args(argv)
    if args.cmd == "list-families":
        for name in list_families():
            print(name)
        return 0
    if args.cmd == "self-check":
        return _cmd_self_check(args.seeds, args.difficulty)
    if args.cmd == "generate":
        n = generate_split(None, args.seeds_per_family, args.difficulties, args.out, seed_offset=args.seed_offset)
        print(f"Wrote {n} task prompts to {args.out}")
        return 0
    if args.cmd == "rollout":
        from openai import AsyncOpenAI
        from .rollout import SYSTEM_PROMPT, run_rollout_group

        api_key = os.environ[args.api_key_env]
        fams = list_families() if args.family == "all" else [args.family]

        async def _run():
            client = AsyncOpenAI(base_url=args.base_url, api_key=api_key)
            grouped = []
            flat = []
            for fam in fams:
                for seed in range(args.seeds):
                    prompt_msgs, group = await run_rollout_group(
                        client,
                        args.model,
                        fam,
                        seed=seed,
                        difficulty=args.difficulty,
                        group_size=args.group_size,
                        use_whitecircle=args.whitecircle,
                    )
                    grouped.append((prompt_msgs, group))
                    flat.extend(group)
            if args.sft_out:
                print("SFT export:", json.dumps(export_sft_jsonl(flat, args.sft_out, system_prompt=SYSTEM_PROMPT)))
            if args.grpo_out:
                print("Offline GRPO export:", json.dumps(export_offline_grpo_jsonl(grouped, args.grpo_out)))

        asyncio.run(_run())
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
