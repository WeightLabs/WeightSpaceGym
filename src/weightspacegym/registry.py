"""Task registry and split generators for WeightSpaceGym."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .base import BaseWSPFamily
from .families import (
    BlindTrojanSanitizeFamily,
    ClosedFormEditFamily,
    CompileAndProveFamily,
    DynamicsControlFamily,
    GaugeForensicsFamily,
    StitchAndCompressFamily,
    TransformerLoraEditFamily,
)
from .rewards import compute_reward
from .sandbox import SandboxRunResult, run_python_in_sandbox
from .types import HiddenOracle, Regime, Scorecard, Submission, TaskSpec

FAMILIES: dict[str, BaseWSPFamily] = {
    GaugeForensicsFamily.name: GaugeForensicsFamily(),
    ClosedFormEditFamily.name: ClosedFormEditFamily(),
    BlindTrojanSanitizeFamily.name: BlindTrojanSanitizeFamily(),
    StitchAndCompressFamily.name: StitchAndCompressFamily(),
    DynamicsControlFamily.name: DynamicsControlFamily(),
    CompileAndProveFamily.name: CompileAndProveFamily(),
    TransformerLoraEditFamily.name: TransformerLoraEditFamily(),
}


def list_families() -> list[str]:
    return sorted(FAMILIES.keys())


def get_family(name: str) -> BaseWSPFamily:
    if name not in FAMILIES:
        raise KeyError(f"Unknown WeightSpaceGym family {name!r}; available: {list_families()}")
    return FAMILIES[name]


def make_task(
    family: str,
    seed: int,
    difficulty: int = 2,
    regime: Regime = "open",
) -> tuple[TaskSpec, HiddenOracle]:
    return get_family(family).generate(seed=seed, difficulty=difficulty, regime=regime)


def grade_submission(oracle: HiddenOracle, submission: Submission) -> Scorecard:
    try:
        return get_family(oracle.family).grade(oracle, submission)
    except (ValueError, TypeError, IndexError, KeyError, ArithmeticError, np.linalg.LinAlgError) as exc:
        return Scorecard(0.0, 0.0, 0.0, 0.0, 0.0, {"error": f"grading_exception: {type(exc).__name__}: {exc}"})


def reference_solve(spec: TaskSpec, oracle: HiddenOracle) -> Submission:
    return get_family(oracle.family).reference_solve(spec, oracle)


def evaluate_code_in_sandbox(
    spec: TaskSpec,
    oracle: HiddenOracle,
    code: str,
    timeout_s: float = 15.0,
) -> tuple[SandboxRunResult, Scorecard, float]:
    res = run_python_in_sandbox(spec, code, timeout_s=timeout_s)
    sub = res.submission if res.submission is not None else Submission()
    sc = grade_submission(oracle, sub)
    reward = compute_reward(sc, exec_ok=res.exec_ok, format_ok=res.format_ok)
    return res, sc, reward


def generate_split(
    families: list[str] | None,
    seeds_per_family: int,
    difficulties: list[int],
    out_path: Path,
    seed_offset: int = 0,
) -> int:
    selected = families or list_families()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with out_path.open("w", encoding="utf-8") as fh:
        for fam in selected:
            for d in difficulties:
                for i in range(seeds_per_family):
                    seed = seed_offset + i
                    spec, _ = make_task(fam, seed=seed, difficulty=d)
                    fh.write(json.dumps(spec.to_public_dict()) + "\n")
                    count += 1
    return count
