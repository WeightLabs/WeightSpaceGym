"""WeightSpaceGym: Zero-contamination procedural RL environment suite for Weight-Space Programming."""

from .registry import (
    evaluate_code_in_sandbox,
    generate_split,
    get_family,
    grade_submission,
    list_families,
    make_task,
    reference_solve,
)
from .rewards import compute_reward
from .sandbox import EpisodeSandbox, SandboxRunResult, run_python_in_sandbox
from .types import EpisodeResult, HiddenOracle, Regime, Scorecard, Submission, TaskSpec

__all__ = [
    "EpisodeResult",
    "EpisodeSandbox",
    "HiddenOracle",
    "Regime",
    "SandboxRunResult",
    "Scorecard",
    "Submission",
    "TaskSpec",
    "compute_reward",
    "evaluate_code_in_sandbox",
    "generate_split",
    "get_family",
    "grade_submission",
    "list_families",
    "make_task",
    "reference_solve",
    "run_python_in_sandbox",
]
