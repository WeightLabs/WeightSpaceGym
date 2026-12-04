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


def _build_benchmark_code(family: str, seed: int, difficulty: int, *, use_reference: bool) -> str:
    """Build deterministic Python code producing a valid submission inside the Modal sandbox."""
    import json
    from weightspacegym import make_task, reference_solve

    spec, oracle = make_task(family, seed=seed, difficulty=difficulty)
    if not use_reference:
        noop_json = json.dumps(spec.noop_submission)
        return f"from pathlib import Path\nPath('submission.json').write_text({noop_json!r})\n"

    sub = reference_solve(spec, oracle)
    payload_json = json.dumps(
        {
            "verdict": sub.verdict,
            "localized_layer": sub.localized_layer,
            "localized_indices": sub.localized_indices,
            "metrics": sub.metrics,
        },
        default=lambda o: o.tolist() if hasattr(o, "tolist") else float(o),
    )
    return f"from pathlib import Path\nPath('submission.json').write_text({payload_json!r})\n"


@app.local_entrypoint()
def benchmark(n: int = 100, out_path: str = "modal_benchmark.json") -> None:
    """Fan out N concurrent isolated sandbox episodes across all 7 families on Modal."""
    import json
    import time
    from pathlib import Path
    from weightspacegym import list_families

    fams = list_families()
    calls: list[tuple[str, int, int, str]] = []
    for i in range(max(1, int(n))):
        fam = fams[i % len(fams)]
        seed = 500 + (i // len(fams))
        diff = (i % 3) + 1
        code = _build_benchmark_code(fam, seed, diff, use_reference=(i % 2 == 0))
        calls.append((fam, seed, diff, code))

    t0 = time.monotonic()
    results = list(grade_code_episode.starmap(calls))
    wall_s = round(time.monotonic() - t0, 3)

    exec_ok_count = sum(1 for r in results if r["exec_ok"])
    wall_ms_vals = [float(r["wall_ms"]) for r in results]
    summary = {
        "episodes": len(results),
        "families": fams,
        "wall_s": wall_s,
        "episodes_per_s": round(len(results) / max(1e-6, wall_s), 2),
        "mean_sandbox_wall_ms": round(sum(wall_ms_vals) / max(1, len(wall_ms_vals)), 2),
        "max_sandbox_wall_ms": round(max(wall_ms_vals, default=0.0), 2),
        "exec_ok": exec_ok_count,
        "exec_ok_rate": round(exec_ok_count / max(1, len(results)), 4),
    }
    Path(out_path).write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
