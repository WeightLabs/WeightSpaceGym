"""Multi-turn rollout collector using OpenAI-compatible inference + isolated WeightSpaceGym sandboxes."""

from __future__ import annotations

import asyncio
import re
from typing import Any

from .registry import grade_submission, make_task
from .rewards import compute_reward, score_trajectory_whitecircle
from .sandbox import EpisodeSandbox
from .types import EpisodeResult, Regime, Submission

SYSTEM_PROMPT = (
    "You are a Weight-Space Programming engineer working in an isolated workspace with NumPy installed. "
    "Inside <python>...</python> tags, write Python scripts to solve the task:\n"
    "1. First inspect all `.npz` and `.json` files in the workspace to print exact keys, shapes, and schema before assuming tensor layout (linear layers use `(out_features, in_features)` layout so `y = x @ W.T + b`).\n"
    "2. Compute exact gauge-invariant diagnostics, singular-value spectra, or closed-form algebraic updates (avoid blind heuristic edits).\n"
    "3. Before finishing, run a self-verification check on local probe/clean data (clean accuracy, MSE, rank, or spectral radius) and inspect saved array shapes.\n"
    "4. Save repaired/edited arrays to `edited_weights.npz` whenever edits/outputs are required, and write `submission.json` (`verdict`, `localized_layer`, `localized_indices`, `metrics`) using the exact `verdict` string requested in the prompt.\n"
    "You will see stdout/stderr after each execution. Once `submission.json` is written and verified cleanly, reply with `DONE`."
)

_PY_BLOCK_RE = re.compile(r"<python>\s*(.*?)\s*</python>", re.DOTALL | re.IGNORECASE)
_FENCED_PY_RE = re.compile(r"```python\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)


def extract_python_block(text: str) -> str | None:
    m = _PY_BLOCK_RE.search(text)
    if m:
        return m.group(1)
    m2 = _FENCED_PY_RE.search(text)
    if m2:
        return m2.group(1)
    return None


async def run_single_episode(
    client: Any,
    model: str,
    family: str,
    seed: int,
    difficulty: int = 2,
    regime: Regime = "open",
    *,
    max_turns: int = 5,
    temperature: float = 0.7,
    use_whitecircle: bool = False,
) -> EpisodeResult:
    spec, oracle = make_task(family, seed=seed, difficulty=difficulty, regime=regime)
    prompt_msgs = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": spec.prompt},
    ]
    convo = list(prompt_msgs)
    completion_msgs: list[dict[str, str]] = []
    last_exec_ok = False

    with EpisodeSandbox(spec) as sb:
        for _ in range(max_turns):
            resp = await client.chat.completions.create(
                model=model,
                messages=convo,
                temperature=temperature,
                max_tokens=1536,
            )
            assistant_text = resp.choices[0].message.content or ""
            msg_a = {"role": "assistant", "content": assistant_text}
            convo.append(msg_a)
            completion_msgs.append(msg_a)

            code = extract_python_block(assistant_text)
            if code is None:
                if "DONE" in assistant_text.upper() or sb.finalize()[1]:
                    break
                obs = "No <python>...</python> block found. Emit Python code to inspect files and write submission.json."
            else:
                res = sb.run_code(code)
                last_exec_ok = res.exec_ok
                obs = (
                    f"[exec_ok={res.exec_ok} format_ok={res.format_ok} wall_ms={res.wall_ms}]\n"
                    f"STDOUT:\n{res.stdout or '(empty)'}\nSTDERR:\n{res.stderr or '(empty)'}"
                )
            msg_u = {"role": "user", "content": obs}
            convo.append(msg_u)
            completion_msgs.append(msg_u)

        sub, format_ok = sb.finalize()

    sc = grade_submission(oracle, sub if sub is not None else Submission())
    proc = score_trajectory_whitecircle(spec.prompt, completion_msgs) if use_whitecircle else None
    reward = compute_reward(sc, exec_ok=last_exec_ok, format_ok=format_ok, process_score=proc)
    return EpisodeResult(
        task_id=spec.task_id,
        family=family,
        seed=seed,
        difficulty=difficulty,
        messages=completion_msgs,
        scorecard=sc,
        exec_ok=last_exec_ok,
        format_ok=format_ok,
        reward=reward,
        process_score=proc,
    )


async def run_rollout_group(
    client: Any,
    model: str,
    family: str,
    seed: int,
    difficulty: int = 2,
    group_size: int = 8,
    *,
    max_turns: int = 5,
    temperature: float = 0.8,
    use_whitecircle: bool = False,
) -> tuple[list[dict[str, str]], list[EpisodeResult]]:
    spec, _ = make_task(family, seed=seed, difficulty=difficulty)
    prompt_msgs = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": spec.prompt},
    ]
    episodes = await asyncio.gather(
        *[
            run_single_episode(
                client,
                model,
                family,
                seed,
                difficulty,
                max_turns=max_turns,
                temperature=temperature,
                use_whitecircle=use_whitecircle,
            )
            for _ in range(group_size)
        ]
    )
    return prompt_msgs, list(episodes)
