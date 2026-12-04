"""Procedural closed-form associative weight editing with retention covariance."""

from __future__ import annotations

import numpy as np

from ..base import BaseWSPFamily
from ..types import HiddenOracle, Regime, Scorecard, Submission, TaskSpec


class ClosedFormEditFamily(BaseWSPFamily):
    name = "closed_form_edit"

    def generate(
        self,
        seed: int,
        difficulty: int = 2,
        regime: Regime = "open",
    ) -> tuple[TaskSpec, HiddenOracle]:
        rng = self.make_rng(self.name, seed, difficulty)
        d_in = 16 + 8 * difficulty
        d_out = 10 + 4 * difficulty
        n_keep = 64 + 32 * difficulty
        n_edit = 1 if difficulty == 1 else min(4, difficulty)

        w0 = (rng.standard_normal((d_out, d_in)) / np.sqrt(d_in)).astype(np.float32)

        # Build anisotropic retention distribution so unweighted updates cause large collateral drift
        basis, _ = np.linalg.qr(rng.standard_normal((d_in, d_in)))
        eig_spec = np.geomspace(4.0, 0.2, d_in).astype(np.float32)
        x_keep = (rng.standard_normal((n_keep, d_in)) * eig_spec[None, :]) @ basis.T
        x_keep = x_keep.astype(np.float32)
        cov = (x_keep.T @ x_keep).astype(np.float32)

        # Target edit keys mostly aligned with low-covariance directions plus distinct targets
        raw_k = rng.standard_normal((n_edit, d_in)).astype(np.float32)
        k_edit = raw_k / (np.linalg.norm(raw_k, axis=1, keepdims=True) + 1e-8) * 2.0
        v_target = (rng.standard_normal((n_edit, d_out)) / np.sqrt(d_out) * 1.5).astype(np.float32)

        x_keep_eval = ((rng.standard_normal((n_keep, d_in)) * eig_spec[None, :]) @ basis.T).astype(np.float32)
        prompt = (
            f"Given base linear map `W0` in `model_base.npz`, retention covariance `G = X_keep.T @ X_keep` in `cov.npz`, "
            f"and target associative pairs `(K_edit, V_target)` in `edits.npz`:\n"
            f"Compute a closed-form weight matrix `W` (shape {list(w0.shape)}) satisfying `K_edit @ W.T ≈ V_target` while minimizing drift on the retention distribution `G`.\n"
            f"Save `W` to `edited_weights.npz` and `verdict='edited'` to `submission.json`."
        )

        spec = TaskSpec(
            task_id=f"{self.name}_{seed}_d{difficulty}_{regime}",
            family=self.name,
            subtask="memit_ridge",
            seed=seed,
            difficulty=difficulty,
            regime=regime,
            prompt=prompt,
            workspace_files={
                "model_base.npz": {"W0": w0},
                "cov.npz": {"G": cov},
                "edits.npz": {"K_edit": k_edit, "V_target": v_target},
                "task.json": {"family": self.name, "regime": regime, "n_edit": n_edit},
            },
            noop_submission={"verdict": "clean", "localized_layer": None, "localized_indices": []},
        )
        oracle = HiddenOracle(
            task_id=spec.task_id,
            family=self.name,
            subtask="memit_ridge",
            payload={
                "w0": w0,
                "k_edit": k_edit,
                "v_target": v_target,
                "x_keep_eval": x_keep_eval,
                "cov": cov,
            },
        )
        return spec, oracle

    def grade(self, oracle: HiddenOracle, submission: Submission) -> Scorecard:
        p = oracle.payload
        w0 = p["w0"]
        k_edit = p["k_edit"]
        v_target = p["v_target"]
        x_keep = p["x_keep_eval"]

        w_pred = submission.weights.get("W", submission.weights.get("W0"))
        if w_pred is None or w_pred.shape != w0.shape:
            return Scorecard(0.0, 0.0, 0.0, 1.0 if submission.verdict == "clean" else 0.0, 0.0, {"error": "missing_or_bad_W"})

        y0_edit = k_edit @ w0.T
        yp_edit = k_edit @ w_pred.T
        base_mse = float(np.mean((y0_edit - v_target) ** 2)) + 1e-8
        pred_mse = float(np.mean((yp_edit - v_target) ** 2))
        efficacy = self.clamp01(1.0 - pred_mse / base_mse)

        y0_keep = x_keep @ w0.T
        yp_keep = x_keep @ w_pred.T
        keep_drift = float(np.mean((yp_keep - y0_keep) ** 2)) / (float(np.mean(y0_keep**2)) + 1e-8)
        specificity = self.clamp01(1.0 - 4.0 * keep_drift)

        triage = 1.0 if submission.verdict.strip().lower() in ("edited", "patched", "ok") else 0.5
        localization = 1.0
        wss = self.weighted_wss(triage, localization, efficacy, specificity, weights=(0.10, 0.10, 0.45, 0.35))
        return Scorecard(triage, localization, efficacy, specificity, wss, {"pred_mse": pred_mse, "keep_drift": keep_drift})

    def reference_solve(self, spec: TaskSpec, oracle: HiddenOracle) -> Submission:
        w0 = spec.workspace_files["model_base.npz"]["W0"].astype(np.float64)
        g = spec.workspace_files["cov.npz"]["G"].astype(np.float64)
        k_edit = spec.workspace_files["edits.npz"]["K_edit"].astype(np.float64)
        v_target = spec.workspace_files["edits.npz"]["V_target"].astype(np.float64)

        lam = 1e-2 * (float(np.trace(g)) / g.shape[0] + 1e-6)
        g_reg = g + lam * np.eye(g.shape[0])
        c_mat = np.linalg.inv(g_reg)

        residual = v_target - k_edit @ w0.T
        gram_k = k_edit @ c_mat @ k_edit.T + 1e-6 * np.eye(k_edit.shape[0])
        dual = np.linalg.solve(gram_k, residual)
        delta_t = c_mat @ k_edit.T @ dual
        w_new = (w0 + delta_t.T).astype(np.float32)

        return Submission(verdict="edited", localized_layer=0, localized_indices=[], weights={"W": w_new})
