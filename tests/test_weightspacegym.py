"""Comprehensive end-to-end tests for WeightSpaceGym procedural environments, sandbox, and Halo exporters."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from weightspacegym import (
    EpisodeResult,
    EpisodeSandbox,
    Scorecard,
    Submission,
    compute_reward,
    evaluate_code_in_sandbox,
    generate_split,
    grade_submission,
    list_families,
    make_task,
    reference_solve,
    run_python_in_sandbox,
)
from weightspacegym.halo_export import export_offline_grpo_jsonl, export_sft_jsonl


def test_list_families_and_deterministic_generation():
    fams = list_families()
    assert fams == [
        "blind_trojan_sanitize",
        "closed_form_edit",
        "compile_and_prove",
        "dynamics_control",
        "gauge_forensics",
        "stitch_and_compress",
        "transformer_lora_edit",
    ]
    for fam in fams:
        s1, o1 = make_task(fam, seed=7, difficulty=2)
        s2, o2 = make_task(fam, seed=7, difficulty=2)
        assert s1.task_id == s2.task_id
        assert s1.prompt == s2.prompt
        assert sorted(s1.workspace_files.keys()) == sorted(s2.workspace_files.keys())
        assert o1.subtask == o2.subtask


@pytest.mark.parametrize("family", list_families())
@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_reference_solve_vs_noop_separation(family: str, seed: int):
    spec, oracle = make_task(family, seed=seed, difficulty=2)
    ref_sub = reference_solve(spec, oracle)
    ref_sc = grade_submission(oracle, ref_sub)
    assert ref_sc.wss >= 0.90, f"{family} seed={seed} ({oracle.subtask}) got ref wss={ref_sc.wss}: {ref_sc.details}"

    noop_sc = grade_submission(oracle, Submission(**spec.noop_submission))
    if family == "gauge_forensics" and oracle.subtask == "clean_gauge":
        assert noop_sc.wss == 1.0
    else:
        assert noop_sc.wss < 0.60, f"{family} seed={seed} ({oracle.subtask}) noop too high: {noop_sc.wss}"


def test_sandbox_isolation_and_execution():
    spec, oracle = make_task("closed_form_edit", seed=5, difficulty=1)
    code = """
import json
import numpy as np

w0 = np.load("model_base.npz")["W0"].astype(np.float64)
g = np.load("cov.npz")["G"].astype(np.float64)
ed = np.load("edits.npz")
k_edit = ed["K_edit"].astype(np.float64)
v_tgt = ed["V_target"].astype(np.float64)

lam = 1e-2 * (float(np.trace(g)) / g.shape[0] + 1e-6)
c_mat = np.linalg.inv(g + lam * np.eye(g.shape[0]))
res = v_tgt - k_edit @ w0.T
dual = np.linalg.solve(k_edit @ c_mat @ k_edit.T + 1e-6 * np.eye(k_edit.shape[0]), res)
w_new = (w0 + (c_mat @ k_edit.T @ dual).T).astype(np.float32)

np.savez("edited_weights.npz", W=w_new)
with open("submission.json", "w") as f:
    json.dump({"verdict": "edited", "localized_layer": 0, "localized_indices": []}, f)
print("solved_ok")
"""
    res, sc, reward = evaluate_code_in_sandbox(spec, oracle, code)
    assert res.exec_ok is True
    assert res.format_ok is True
    assert "solved_ok" in res.stdout
    assert sc.wss >= 0.90
    assert reward >= 0.90


def test_sandbox_error_and_timeout_handling():
    spec, _ = make_task("compile_and_prove", seed=0, difficulty=1)
    bad = run_python_in_sandbox(spec, "raise RuntimeError('boom')")
    assert bad.exec_ok is False
    assert bad.format_ok is False
    assert "boom" in bad.stderr

    slow = run_python_in_sandbox(spec, "import time; time.sleep(2)", timeout_s=0.3)
    assert slow.exec_ok is False
    assert "timeout" in slow.stderr.lower()

    with EpisodeSandbox(spec) as sb:
        assert not (sb.workdir / "hidden_oracle.json").exists()
        assert (sb.workdir / "rule.json").exists()


def test_halo_sft_and_offline_grpo_export_and_split(tmp_path: Path):
    good_ep = EpisodeResult(
        task_id="t1",
        family="gauge_forensics",
        seed=0,
        difficulty=1,
        messages=[{"role": "assistant", "content": "ok"}, {"role": "user", "content": "stdout"}],
        scorecard=Scorecard(1.0, 1.0, 1.0, 1.0, 1.0),
        exec_ok=True,
        format_ok=True,
        reward=1.0,
    )
    mid_ep = EpisodeResult(
        task_id="t1",
        family="gauge_forensics",
        seed=0,
        difficulty=1,
        messages=[{"role": "assistant", "content": "partial"}],
        scorecard=Scorecard(0.5, 0.0, 0.2, 0.5, 0.3),
        exec_ok=True,
        format_ok=True,
        reward=compute_reward(Scorecard(0.5, 0.0, 0.2, 0.5, 0.3), True, True),
    )

    sft_path = tmp_path / "sft.jsonl"
    sft_stats = export_sft_jsonl([good_ep, mid_ep], sft_path, min_wss=0.85)
    assert sft_stats == {"written": 1, "skipped": 1}
    rows = [json.loads(line) for line in sft_path.read_text().splitlines()]
    assert len(rows) == 1 and all(isinstance(m["content"], str) for m in rows[0]["messages"])

    grpo_path = tmp_path / "grpo.jsonl"
    prompt = [{"role": "user", "content": "solve"}]
    grpo_stats = export_offline_grpo_jsonl(
        [
            (prompt, [good_ep, mid_ep]),
            (prompt, [good_ep, good_ep]),  # zero std -> should be dropped
        ],
        grpo_path,
        drop_zero_std=True,
    )
    assert grpo_stats == {"written": 1, "dropped_zero_std": 1, "dropped_small_group": 0}
    g_rows = [json.loads(line) for line in grpo_path.read_text().splitlines()]
    assert len(g_rows) == 1
    assert len(g_rows[0]["completions"]) == 2
    assert len(g_rows[0]["rewards"]) == 2

    split_path = tmp_path / "split.jsonl"
    count = generate_split(["gauge_forensics", "dynamics_control"], seeds_per_family=2, difficulties=[1], out_path=split_path)
    assert count == 4


def test_zero_contamination_script():
    root = Path(__file__).resolve().parents[1]
    proc = subprocess.run([sys.executable, str(root / "scripts" / "verify_zero_contamination.py")], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stdout + proc.stderr


def test_curriculum_selection_from_raw_jsonl(tmp_path: Path):
    import importlib.util

    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("collect_modal", root / "scripts" / "collect_modal.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    raw_path = tmp_path / "raw.jsonl"
    raw_rows = [
        {"family": "gauge_forensics", "seed": 1, "difficulty": 2, "episodes": [{"reward": 0.95}, {"reward": 0.99}]},  # too easy
        {"family": "transformer_lora_edit", "seed": 3, "difficulty": 2, "episodes": [{"reward": 0.25}, {"reward": 0.80}]},  # informative
        {"family": "closed_form_edit", "seed": 5, "difficulty": 3, "episodes": [{"reward": 0.05}, {"reward": 0.10}]},  # too hard
    ]
    raw_path.write_text("\n".join(json.dumps(r) for r in raw_rows) + "\n", encoding="utf-8")

    selected = mod.select_curriculum_tasks(raw_path)
    assert selected == [("transformer_lora_edit", 3, 2)]

    bumped = mod.select_curriculum_tasks(raw_path, bump_difficulty=True)
    assert bumped == [("transformer_lora_edit", 3, 3)]


def test_malformed_submission_parsing_does_not_crash(tmp_path: Path):
    from weightspacegym.base import BaseWSPFamily
    from weightspacegym.sandbox import read_submission_from_dir

    parsed = BaseWSPFamily.submission_from_dict(
        {
            "verdict": "defective",
            "localized_layer": "1",
            "localized_indices": [[0, 3], "bad", 5],
            "metrics": ["unexpected_list"],
        }
    )
    assert parsed.localized_layer == 1
    assert parsed.localized_indices == [0, 3, 5]
    assert parsed.metrics == {}

    (tmp_path / "submission.json").write_text("{not valid json", encoding="utf-8")
    sub, fmt_ok = read_submission_from_dir(tmp_path)
    assert sub is None and fmt_ok is False
