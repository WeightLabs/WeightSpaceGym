"""Modal serverless sandbox runner for high-throughput parallel WeightSpaceGym rollouts and grading."""

from __future__ import annotations

from typing import Any

import modal

app = modal.App("weightspacegym-runner")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("numpy>=2.0", "safetensors>=0.4", "httpx>=0.27", "openai>=1.50")
    .add_local_python_source("weightspacegym")
)


@app.function(image=image, cpu=1.0, memory=1024, timeout=60)
def grade_code_episode(
    family: str,
    seed: int,
    difficulty: int,
    code: str,
    regime: str = "open",
) -> dict[str, Any]:
    """Execute untrusted candidate Python code against a synthetic task in an isolated Modal container."""
    from weightspacegym import evaluate_code_in_sandbox, make_task

    spec, oracle = make_task(family, seed=seed, difficulty=difficulty, regime=regime)  # type: ignore[arg-type]
    res, scorecard, reward = evaluate_code_in_sandbox(spec, oracle, code, timeout_s=15.0)
    return {
        "task_id": spec.task_id,
        "exec_ok": res.exec_ok,
        "format_ok": res.format_ok,
        "wall_ms": res.wall_ms,
        "reward": reward,
        "scorecard": scorecard.to_dict(),
        "stdout": res.stdout,
        "stderr": res.stderr,
    }


@app.function(image=image, cpu=2.0, memory=2048, timeout=300)
def rollout_group_remote(
    model: str,
    base_url: str,
    api_key: str,
    family: str,
    seed: int,
    difficulty: int = 2,
    group_size: int = 8,
    use_whitecircle: bool = False,
) -> dict[str, Any]:
    """Collect and grade G parallel multi-turn trajectories inside Modal."""
    import asyncio
    from openai import AsyncOpenAI
    from weightspacegym.rollout import run_rollout_group

    async def _go():
        client = AsyncOpenAI(base_url=base_url, api_key=api_key)
        prompt_msgs, episodes = await run_rollout_group(
            client,
            model,
            family,
            seed=seed,
            difficulty=difficulty,
            group_size=group_size,
            use_whitecircle=use_whitecircle,
        )
        return {
            "prompt": prompt_msgs,
            "episodes": [ep.to_dict() for ep in episodes],
        }

    return asyncio.run(_go())


@app.local_entrypoint()
def smoke() -> None:
    """Quick parallel smoke verification across all 6 families on Modal."""
    from weightspacegym import list_families, make_task

    fams = list_families()
    calls = []
    for fam in fams:
        # Submit minimal valid noop submission code to validate isolated Modal grading
        spec, _ = make_task(fam, seed=0, difficulty=1)
        code = f'import json\nopen("submission.json", "w").write(json.dumps({spec.noop_submission!r}))\n'
        calls.append((fam, 0, 1, code))

    results = list(grade_code_episode.starmap(calls))
    for r in results:
        print(r["task_id"], "exec_ok=", r["exec_ok"], "wss=", r["scorecard"]["wss"])
