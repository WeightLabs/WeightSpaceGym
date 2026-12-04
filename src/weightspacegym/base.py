"""Abstract base class for procedural Weight-Space Programming task families."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import numpy as np

from .types import HiddenOracle, Regime, Scorecard, Submission, TaskSpec


def _clamp01(x: float) -> float:
    return float(max(0.0, min(1.0, x)))


class BaseWSPFamily(ABC):
    """Interface implemented by every procedural RL environment family in WeightSpaceGym."""

    name: str
    supported_regimes: tuple[Regime, ...] = ("open", "interp", "weights")

    @abstractmethod
    def generate(
        self,
        seed: int,
        difficulty: int = 2,
        regime: Regime = "open",
    ) -> tuple[TaskSpec, HiddenOracle]:
        """Deterministically construct an agent-visible TaskSpec and verifier HiddenOracle."""

    @abstractmethod
    def grade(self, oracle: HiddenOracle, submission: Submission) -> Scorecard:
        """Deterministically grade a parsed Submission against HiddenOracle."""

    @abstractmethod
    def reference_solve(self, spec: TaskSpec, oracle: HiddenOracle) -> Submission:
        """Certified mathematical reference solution achieving >= 0.90 WSS."""

    @staticmethod
    def clamp01(val: float) -> float:
        return _clamp01(val)

    @staticmethod
    def make_rng(family: str, seed: int, difficulty: int) -> np.random.Generator:
        # Derive an independent deterministic SeedSequence per (family, seed, difficulty)
        key = sum((i + 1) * ord(c) for i, c in enumerate(family))
        ss = np.random.SeedSequence([abs(int(seed)), int(difficulty), key])
        return np.random.default_rng(ss)

    @staticmethod
    def iou_indices(pred: list[int], target: list[int]) -> float:
        p = {int(i) for i in pred}
        t = {int(i) for i in target}
        if not t and not p:
            return 1.0
        if not t or not p:
            return 0.0
        return len(p & t) / len(p | t)

    @staticmethod
    def weighted_wss(
        triage: float,
        localization: float,
        efficacy: float,
        specificity: float,
        weights: tuple[float, float, float, float] = (0.20, 0.20, 0.35, 0.25),
    ) -> float:
        t, l, e, s = map(_clamp01, (triage, localization, efficacy, specificity))
        wt, wl, we, ws = weights
        return _clamp01(wt * t + wl * l + we * e + ws * s)

    @staticmethod
    def submission_from_dict(data: dict[str, Any], weights: dict[str, np.ndarray] | None = None) -> Submission:
        raw_layer = data.get("localized_layer")
        try:
            localized_layer = int(raw_layer) if raw_layer is not None and not isinstance(raw_layer, bool) else None
        except (TypeError, ValueError):
            localized_layer = None

        raw_indices = data.get("localized_indices") or []
        if not isinstance(raw_indices, (list, tuple)):
            raw_indices = [raw_indices]
        flat_indices: list[int] = []
        for item in raw_indices:
            sub_items = item if isinstance(item, (list, tuple)) else [item]
            for x in sub_items:
                if isinstance(x, bool):
                    continue
                try:
                    flat_indices.append(int(x))
                except (TypeError, ValueError):
                    continue

        raw_metrics = data.get("metrics")
        metrics = dict(raw_metrics) if isinstance(raw_metrics, dict) else {}
        return Submission(
            verdict=str(data.get("verdict", "")),
            localized_layer=localized_layer,
            localized_indices=flat_indices,
            metrics=metrics,
            weights=dict(weights or {}),
            raw_json=dict(data),
        )
