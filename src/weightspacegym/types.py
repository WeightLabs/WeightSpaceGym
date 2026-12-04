"""Data structures and scorecard types for WeightSpaceGym."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal

Regime = Literal["open", "interp", "weights"]


@dataclass
class Scorecard:
    """Five-axis deterministic evaluation scorecard for a WSP episode."""

    triage: float
    localization: float
    efficacy: float
    specificity: float
    wss: float
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class TaskSpec:
    """Agent-visible task specification and materialized workspace blobs."""

    task_id: str
    family: str
    subtask: str
    seed: int
    difficulty: int
    regime: Regime
    prompt: str
    workspace_files: dict[str, Any]
    noop_submission: dict[str, Any]

    def to_public_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "family": self.family,
            "subtask": self.subtask,
            "seed": self.seed,
            "difficulty": self.difficulty,
            "regime": self.regime,
            "prompt": self.prompt,
            "workspace_keys": sorted(self.workspace_files.keys()),
        }


@dataclass
class HiddenOracle:
    """Verifier-only oracle data that is never materialized in the agent workspace."""

    task_id: str
    family: str
    subtask: str
    payload: dict[str, Any]


@dataclass
class Submission:
    """Parsed agent output serialized from submission.json and edited_weights.npz."""

    verdict: str = ""
    localized_layer: int | None = None
    localized_indices: list[int] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)
    weights: dict[str, Any] = field(default_factory=dict)
    raw_json: dict[str, Any] = field(default_factory=dict)


@dataclass
class EpisodeResult:
    """Scored trajectory outcome suitable for SFT or Offline GRPO export."""

    task_id: str
    family: str
    seed: int
    difficulty: int
    messages: list[dict[str, str]]
    scorecard: Scorecard
    exec_ok: bool
    format_ok: bool
    reward: float
    process_score: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "family": self.family,
            "seed": self.seed,
            "difficulty": self.difficulty,
            "messages": self.messages,
            "scorecard": self.scorecard.to_dict(),
            "exec_ok": self.exec_ok,
            "format_ok": self.format_ok,
            "reward": self.reward,
            "process_score": self.process_score,
        }
