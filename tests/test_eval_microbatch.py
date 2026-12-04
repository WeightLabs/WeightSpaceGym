# Copyright 2026 WeightLabs. Licensed under the Apache License, Version 2.0.
"""CPU unit tests for MicroBatchedClient in scripts/eval_inkling_hf.py."""

from __future__ import annotations

import concurrent.futures
import importlib.util
from pathlib import Path
import threading

import pytest


def _load_eval_module():
    import sys

    script_path = Path(__file__).resolve().parents[1] / "scripts" / "eval_inkling_hf.py"
    spec = importlib.util.spec_from_file_location("eval_inkling_hf_test", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["eval_inkling_hf_test"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_microbatched_client_coalesces_concurrent_calls() -> None:
    mod = _load_eval_module()
    lock = threading.Lock()
    batch_sizes: list[int] = []

    class FakeBase:
        model = "fake-inkling"

        def complete_batch(self, requests, *, max_tokens=None, temperature=None):
            with lock:
                batch_sizes.append(len(requests))
            return [
                mod.LocalCompletion(
                    text=f"reply:{msgs[0]['content']}",
                    tokens_in=10,
                    tokens_out=5,
                    stop_reason="stop",
                    model=self.model,
                )
                for _sys, msgs in requests
            ]

    barrier = threading.Barrier(6)

    with mod.MicroBatchedClient(FakeBase(), max_batch=6, wait_s=0.2) as batched:
        assert batched.model == "fake-inkling"

        def run_worker(idx: int) -> str:
            barrier.wait(timeout=2.0)
            comp = batched.complete("sys", [{"role": "user", "content": f"task-{idx}"}])
            batched.end()
            return comp.text

        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
            outputs = list(pool.map(run_worker, range(6)))

        # end() from workers must not close the shared batcher
        extra = batched.complete("sys", [{"role": "user", "content": "after-end"}])
        assert extra.text == "reply:after-end"

    assert outputs == [f"reply:task-{i}" for i in range(6)]
    assert max(batch_sizes[:-1]) == 6


def test_microbatched_client_propagates_exceptions() -> None:
    mod = _load_eval_module()

    class FailingBase:
        model = "failing"

        def complete_batch(self, requests, *, max_tokens=None, temperature=None):
            raise ValueError("boom")

    with mod.MicroBatchedClient(FailingBase(), max_batch=4, wait_s=0.05) as batched:
        with pytest.raises(ValueError, match="boom"):
            batched.complete("sys", [{"role": "user", "content": "x"}])


def test_select_variants_filtering() -> None:
    mod = _load_eval_module()
    assert mod._select_variants(True, "base_m", "sft_m", None) == [
        ("base", "base_m", False),
        ("sft", "sft_m", True),
    ]
    assert mod._select_variants(True, "base_m", "sft_m", ["sft"]) == [("sft", "sft_m", True)]
    assert mod._select_variants(False, "base_m", "sft_m", ["base", "sft"]) == [("base", "base_m", False)]
    with pytest.raises(ValueError, match="No matching variants"):
        mod._select_variants(False, "base_m", "sft_m", ["sft"])


def test_stitch_and_compress_invalid_shape_grades_zero() -> None:
    import numpy as np
    from weightspacegym.registry import grade_submission, make_task
    from weightspacegym.types import Submission

    # difficulty=2 -> stitch subtask (verify oracle.subtask == "stitch")
    spec, oracle = make_task("stitch_and_compress", seed=12000, difficulty=2)
    if oracle.subtask != "stitch":
        spec, oracle = make_task("stitch_and_compress", seed=12001, difficulty=2)
    assert oracle.subtask == "stitch"
    t = oracle.payload["true"]
    bad = Submission(
        verdict="stitched",
        weights={
            "W1": np.zeros_like(t["W1"]),
            "b1": np.zeros_like(t["b1"]),
            "W2": np.zeros((t["W2"].shape[0], t["W2"].shape[1] + 2)),
            "b2": np.zeros(t["b2"].shape[0] + 4),
        },
    )
    sc = grade_submission(oracle, bad)
    assert sc.wss == 0.0
    assert sc.details.get("error") == "invalid_stitched_weight_shape"
