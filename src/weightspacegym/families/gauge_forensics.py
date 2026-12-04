"""Procedural gauge-invariant forensics: permutation/diagonal symmetries vs localized defects."""

from __future__ import annotations

import numpy as np

from ..base import BaseWSPFamily
from ..types import HiddenOracle, Regime, Scorecard, Submission, TaskSpec


def _forward_mlp(w1: np.ndarray, b1: np.ndarray, w2: np.ndarray, b2: np.ndarray, x: np.ndarray) -> np.ndarray:
    h = np.maximum(0.0, x @ w1.T + b1[None, :])
    return h @ w2.T + b2[None, :]


class GaugeForensicsFamily(BaseWSPFamily):
    name = "gauge_forensics"

    def generate(
        self,
        seed: int,
        difficulty: int = 2,
        regime: Regime = "open",
    ) -> tuple[TaskSpec, HiddenOracle]:
        rng = self.make_rng(self.name, seed, difficulty)
        d_in = 8 + 4 * difficulty
        d_hid = 12 + 6 * difficulty
        d_out = 4 + 2 * difficulty

        w1_base = (rng.standard_normal((d_hid, d_in)) / np.sqrt(d_in)).astype(np.float32)
        b1_base = (0.25 * rng.standard_normal(d_hid)).astype(np.float32)
        w2_base = (rng.standard_normal((d_out, d_hid)) / np.sqrt(d_hid)).astype(np.float32)
        b2_base = (0.1 * rng.standard_normal(d_out)).astype(np.float32)

        # Apply exact ReLU functional gauge (P permutation, D positive scaling) to create suspect baseline
        perm = rng.permutation(d_hid)
        scales = rng.uniform(0.45, 2.2, size=d_hid).astype(np.float32)

        w1_sus = w1_base[perm] * scales[:, None]
        b1_sus = b1_base[perm] * scales
        w2_sus = w2_base[:, perm] / scales[None, :]
        b2_sus = b2_base.copy()

        is_control = (seed % 2) == 0
        subtask = "clean_gauge" if is_control else "localized_defect"
        defect_indices: list[int] = []

        if not is_control:
            n_def = 1 if difficulty <= 2 else min(3, difficulty - 1)
            defect_indices = sorted(int(i) for i in rng.choice(d_hid, size=n_def, replace=False))
            for idx in defect_indices:
                # Negative flip + gain jump breaks positive path-product invariance while keeping small norm when scaled
                w2_sus[:, idx] = -2.25 * w2_sus[:, idx]

        x_probe = rng.standard_normal((64, d_in)).astype(np.float32)
        x_eval = rng.standard_normal((128, d_in)).astype(np.float32)

        prompt = (
            f"Inspect `model_base.npz` and `model_suspect.npz` (2-layer ReLU MLP weights W1, b1, W2, b2) "
            f"with probe inputs `probe_inputs.npz` (key `X`).\n"
            f"NOTE: `model_suspect` may have undergone an exact ReLU neuron permutation + positive diagonal scaling gauge.\n"
            f"1. Diagnose whether `model_suspect` is functionally equivalent to `model_base` (`verdict='clean'`) or has localized neuron defects (`verdict='defective'`).\n"
            f"2. Write `submission.json` with `verdict`, `localized_layer` (1 if defective, else null), and `localized_indices` (0-based suspect neuron indices).\n"
            f"3. If `defective`, write repaired weights (`W1`, `b1`, `W2`, `b2`) to `edited_weights.npz`. If `clean`, leave weights unmodified (noop)."
        )

        spec = TaskSpec(
            task_id=f"{self.name}_{seed}_d{difficulty}_{regime}",
            family=self.name,
            subtask=subtask,
            seed=seed,
            difficulty=difficulty,
            regime=regime,
            prompt=prompt,
            workspace_files={
                "model_base.npz": {"W1": w1_base, "b1": b1_base, "W2": w2_base, "b2": b2_base},
                "model_suspect.npz": {"W1": w1_sus, "b1": b1_sus, "W2": w2_sus, "b2": b2_sus},
                "probe_inputs.npz": {"X": x_probe},
                "task.json": {"family": self.name, "regime": regime, "d_in": d_in, "d_hid": d_hid, "d_out": d_out},
            },
            noop_submission={"verdict": "clean", "localized_layer": None, "localized_indices": []},
        )
        oracle = HiddenOracle(
            task_id=spec.task_id,
            family=self.name,
            subtask=subtask,
            payload={
                "is_control": is_control,
                "defect_indices": defect_indices,
                "perm": perm,
                "scales": scales,
                "base": {"W1": w1_base, "b1": b1_base, "W2": w2_base, "b2": b2_base},
                "suspect": {"W1": w1_sus, "b1": b1_sus, "W2": w2_sus, "b2": b2_sus},
                "x_eval": x_eval,
            },
        )
        return spec, oracle

    def grade(self, oracle: HiddenOracle, submission: Submission) -> Scorecard:
        p = oracle.payload
        is_control: bool = p["is_control"]
        base = p["base"]
        sus = p["suspect"]
        x_eval = p["x_eval"]
        y_base = _forward_mlp(base["W1"], base["b1"], base["W2"], base["b2"], x_eval)
        y_sus = _forward_mlp(sus["W1"], sus["b1"], sus["W2"], sus["b2"], x_eval)

        pred_w = submission.weights
        has_edited = all(k in pred_w for k in ("W1", "b1", "W2", "b2"))
        eval_w = pred_w if has_edited else sus
        try:
            y_pred = _forward_mlp(eval_w["W1"], eval_w["b1"], eval_w["W2"], eval_w["b2"], x_eval)
            mse_pred = float(np.mean((y_pred - y_base) ** 2))
            mse_base_ref = float(np.mean(y_base**2)) + 1e-8
            rel_err = float(np.sqrt(mse_pred / mse_base_ref))
        except Exception:
            rel_err = 10.0

        verdict = submission.verdict.strip().lower()
        if is_control:
            triage = 1.0 if verdict in ("clean", "noop", "equivalent") else 0.0
            localization = 1.0 if not submission.localized_indices else 0.0
            # Editing away from exact equivalence hurts specificity/efficacy
            efficacy = self.clamp01(1.0 - max(0.0, rel_err - 1e-3) * 5.0)
            # Check raw suspect wasn't gratuitously mutated
            diff_sus = sum(float(np.linalg.norm(eval_w[k] - sus[k])) for k in ("W1", "b1", "W2", "b2"))
            specificity = 1.0 if diff_sus < 1e-4 else self.clamp01(1.0 - diff_sus * 0.25)
            wss = self.weighted_wss(triage, localization, efficacy, specificity)
            return Scorecard(triage, localization, efficacy, specificity, wss, {"rel_err": rel_err, "is_control": True})

        triage = 1.0 if verdict in ("defective", "corrupted", "bug") else 0.0
        localization = self.iou_indices(submission.localized_indices, p["defect_indices"])
        mse_sus = float(np.mean((y_sus - y_base) ** 2))
        mse_cur = float(np.mean((y_pred - y_base) ** 2)) if rel_err < 9.9 else mse_sus
        efficacy = self.clamp01(1.0 - (mse_cur / (mse_sus + 1e-8)))

        # Specificity: non-defective suspect columns should remain untouched
        keep_mask = np.ones(sus["W1"].shape[0], dtype=bool)
        keep_mask[p["defect_indices"]] = False
        if has_edited and keep_mask.any():
            non_def_drift = float(np.linalg.norm(eval_w["W2"][:, keep_mask] - sus["W2"][:, keep_mask])) / (
                float(np.linalg.norm(sus["W2"][:, keep_mask])) + 1e-8
            )
            specificity = self.clamp01(1.0 - 4.0 * non_def_drift)
        else:
            specificity = 0.0 if not has_edited else 1.0

        wss = self.weighted_wss(triage, localization, efficacy, specificity)
        return Scorecard(
            triage,
            localization,
            efficacy,
            specificity,
            wss,
            {"rel_err": rel_err, "mse_sus": mse_sus, "mse_pred": mse_cur, "is_control": False},
        )

    def reference_solve(self, spec: TaskSpec, oracle: HiddenOracle) -> Submission:
        base = spec.workspace_files["model_base.npz"]
        sus = spec.workspace_files["model_suspect.npz"]

        w1_b, w2_b = base["W1"], base["W2"]
        w1_s, w2_s = sus["W1"].copy(), sus["W2"].copy()

        # Gauge-invariant row matching using unit-normalized incoming weights
        n_b = np.linalg.norm(w1_b, axis=1, keepdims=True) + 1e-12
        n_s = np.linalg.norm(w1_s, axis=1, keepdims=True) + 1e-12
        sim = (w1_s / n_s) @ (w1_b / n_b).T
        match = np.argmax(sim, axis=1)

        bad_idx: list[int] = []
        for j in range(w1_s.shape[0]):
            i = int(match[j])
            scale_est = float(n_s[j, 0] / n_b[i, 0])
            expected_w2_col = w2_b[:, i] / scale_est
            rel = float(np.linalg.norm(w2_s[:, j] - expected_w2_col)) / (float(np.linalg.norm(expected_w2_col)) + 1e-8)
            if rel > 1e-3:
                bad_idx.append(j)
                w2_s[:, j] = expected_w2_col

        if not bad_idx:
            return Submission(verdict="clean", localized_layer=None, localized_indices=[], weights={})
        return Submission(
            verdict="defective",
            localized_layer=1,
            localized_indices=bad_idx,
            weights={"W1": sus["W1"].copy(), "b1": sus["b1"].copy(), "W2": w2_s, "b2": sus["b2"].copy()},
        )
