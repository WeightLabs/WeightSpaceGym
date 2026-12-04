"""Procedural permutation alignment (stitching) and covariance-weighted compression."""

from __future__ import annotations

import numpy as np

from ..base import BaseWSPFamily
from ..types import HiddenOracle, Regime, Scorecard, Submission, TaskSpec


def _mlp(w1: np.ndarray, b1: np.ndarray, w2: np.ndarray, b2: np.ndarray, x: np.ndarray) -> np.ndarray:
    return np.maximum(0.0, x @ w1.T + b1[None, :]) @ w2.T + b2[None, :]


class StitchAndCompressFamily(BaseWSPFamily):
    name = "stitch_and_compress"

    def generate(
        self,
        seed: int,
        difficulty: int = 2,
        regime: Regime = "open",
    ) -> tuple[TaskSpec, HiddenOracle]:
        rng = self.make_rng(self.name, seed, difficulty)
        is_stitch = (seed % 2) == 0
        if is_stitch:
            return self._gen_stitch(rng, seed, difficulty, regime)
        return self._gen_compress(rng, seed, difficulty, regime)

    def _gen_stitch(
        self,
        rng: np.random.Generator,
        seed: int,
        difficulty: int,
        regime: Regime,
    ) -> tuple[TaskSpec, HiddenOracle]:
        d_in = 10 + 4 * difficulty
        d_hid = 20 + 6 * difficulty
        d_out = 4

        # Construct a clean multi-task parent MLP partitioned by hidden channels, then create
        # Model A (task A weights intact, task B noisy) and Model B (task B intact, task A noisy, permuted!)
        w1_true = (rng.standard_normal((d_hid, d_in)) / np.sqrt(d_in)).astype(np.float32)
        b1_true = (0.15 * rng.standard_normal(d_hid)).astype(np.float32)
        w2_true = (rng.standard_normal((d_out, d_hid)) / np.sqrt(d_hid)).astype(np.float32)
        b2_true = np.zeros(d_out, dtype=np.float32)

        # Shared feature extractor with domain-specific slight specialization, separated by hidden permutation
        w1_a = w1_true + 0.04 * rng.standard_normal(w1_true.shape).astype(np.float32)
        b1_a = b1_true.copy()
        w2_a = w2_true.copy()
        b2_a = b2_true.copy()

        perm = rng.permutation(d_hid)
        w1_b = (w1_true + 0.04 * rng.standard_normal(w1_true.shape).astype(np.float32))[perm]
        b1_b = b1_true[perm]
        w2_b = w2_true[:, perm]
        b2_b = b2_true.copy()

        # Model A saw task-specific specialization in half A (0:half), Model B in half B (half:),
        # while the held-out half has weak residual scale on each specialist.
        half = d_hid // 2
        inv_perm = np.argsort(perm)
        w2_a[:, half:] *= 0.2
        w2_b[:, inv_perm[:half]] *= 0.2

        x_val = rng.standard_normal((120, d_in)).astype(np.float32)
        x_eval = rng.standard_normal((160, d_in)).astype(np.float32)

        prompt = (
            f"Merge specialist MLPs `model_a.npz` and `model_b.npz` (`W1, b1, W2, b2`) whose hidden units were randomly permuted on `model_b`.\n"
            f"Naive weight averaging causes destructive interference because hidden neurons do not align.\n"
            f"1. Align `model_b` hidden neurons to `model_a` using `val_inputs.npz` (`X`) activation correlation or weight matching.\n"
            f"2. Emit stitched weights (`W1, b1, W2, b2`) to `edited_weights.npz` restoring the combined teacher response, and `verdict='stitched'` in `submission.json`."
        )
        spec = TaskSpec(
            task_id=f"{self.name}_{seed}_d{difficulty}_{regime}",
            family=self.name,
            subtask="stitch",
            seed=seed,
            difficulty=difficulty,
            regime=regime,
            prompt=prompt,
            workspace_files={
                "model_a.npz": {"W1": w1_a, "b1": b1_a, "W2": w2_a, "b2": b2_a},
                "model_b.npz": {"W1": w1_b, "b1": b1_b, "W2": w2_b, "b2": b2_b},
                "val_inputs.npz": {"X": x_val},
                "task.json": {"family": self.name, "subtask": "stitch", "regime": regime},
            },
            noop_submission={"verdict": "clean", "localized_layer": None, "localized_indices": []},
        )
        oracle = HiddenOracle(
            task_id=spec.task_id,
            family=self.name,
            subtask="stitch",
            payload={
                "true": {"W1": w1_true, "b1": b1_true, "W2": w2_true, "b2": b2_true},
                "a": {"W1": w1_a, "b1": b1_a, "W2": w2_a, "b2": b2_a},
                "b": {"W1": w1_b, "b1": b1_b, "W2": w2_b, "b2": b2_b},
                "perm": perm,
                "x_eval": x_eval,
            },
        )
        return spec, oracle

    def _gen_compress(
        self,
        rng: np.random.Generator,
        seed: int,
        difficulty: int,
        regime: Regime,
    ) -> tuple[TaskSpec, HiddenOracle]:
        d_in = 24 + 8 * difficulty
        d_out = 16 + 4 * difficulty
        rank = 4 + difficulty

        # Construct matrix W with anisotropic weight spectrum AND anisotropic input covariance G
        # where naive SVD drops directions that carry huge input variance!
        basis, _ = np.linalg.qr(rng.standard_normal((d_in, d_in)))
        eig_x = np.geomspace(8.0, 0.05, d_in).astype(np.float32)
        x_val = ((rng.standard_normal((160, d_in)) * eig_x[None, :]) @ basis.T).astype(np.float32)
        cov = (x_val.T @ x_val).astype(np.float32)

        # Make W smaller in raw Frobenius norm along high-variance X directions? Actually opposite:
        # Let large singular values of W live in low-variance X directions and moderate W values in high-variance X directions
        w = (rng.standard_normal((d_out, d_in)) * 0.2).astype(np.float32)
        # Add strong raw singular modes in the LAST dimensions (tiny eig_x) so unweighted SVD keeps wrong directions
        u_hi, _ = np.linalg.qr(rng.standard_normal((d_out, d_in)))
        w = (w + (u_hi[:, -rank:] * 3.5) @ basis[:, -rank:].T).astype(np.float32)

        x_eval = ((rng.standard_normal((200, d_in)) * eig_x[None, :]) @ basis.T).astype(np.float32)
        prompt = (
            f"Compress dense matrix `W` (shape {list(w.shape)}) in `model_base.npz` to rank <= {rank} while minimizing "
            f"output error `||(W - W_hat) X^T||_F` under the input covariance `G = X^T X` in `cov.npz`.\n"
            f"Note: Naive unweighted SVD fails because `W` has large weights on near-null input directions.\n"
            f"Emit rank-{rank} matrix `W` to `edited_weights.npz` and `verdict='compressed'` in `submission.json`."
        )
        spec = TaskSpec(
            task_id=f"{self.name}_{seed}_d{difficulty}_{regime}",
            family=self.name,
            subtask="compress",
            seed=seed,
            difficulty=difficulty,
            regime=regime,
            prompt=prompt,
            workspace_files={
                "model_base.npz": {"W": w},
                "cov.npz": {"G": cov},
                "task.json": {"family": self.name, "subtask": "compress", "regime": regime, "target_rank": rank},
            },
            noop_submission={"verdict": "clean", "localized_layer": None, "localized_indices": []},
        )
        oracle = HiddenOracle(
            task_id=spec.task_id,
            family=self.name,
            subtask="compress",
            payload={"w": w, "cov": cov, "rank": rank, "x_eval": x_eval},
        )
        return spec, oracle

    def grade(self, oracle: HiddenOracle, submission: Submission) -> Scorecard:
        if oracle.subtask == "stitch":
            p = oracle.payload
            t = p["true"]
            a = p["a"]
            x_eval = p["x_eval"]
            y_true = _mlp(t["W1"], t["b1"], t["W2"], t["b2"], x_eval)
            y_a = _mlp(a["W1"], a["b1"], a["W2"], a["b2"], x_eval)
            mse_a = float(np.mean((y_a - y_true) ** 2)) + 1e-8

            w = submission.weights
            if not all(k in w for k in ("W1", "b1", "W2", "b2")):
                return Scorecard(0.0, 0.0, 0.0, 0.0, 0.0, {"error": "missing_stitched_weights"})
            for k in ("W1", "b1", "W2", "b2"):
                arr = np.asarray(w[k])
                if arr.shape != np.asarray(t[k]).shape or not np.all(np.isfinite(arr)):
                    return Scorecard(0.0, 0.0, 0.0, 0.0, 0.0, {"error": "invalid_stitched_weight_shape"})
            y_pred = _mlp(w["W1"], w["b1"], w["W2"], w["b2"], x_eval)
            mse_pred = float(np.mean((y_pred - y_true) ** 2))
            efficacy = self.clamp01(1.0 - mse_pred / (mse_a + 1e-8))
            y_norm = float(np.mean(y_true**2)) + 1e-8
            specificity = self.clamp01(1.0 - 2.0 * float(np.sqrt(mse_pred / y_norm)))
            triage = 1.0 if submission.verdict.strip().lower() in ("stitched", "merged", "aligned") else 0.0
            wss = self.weighted_wss(triage, 1.0, efficacy, specificity, weights=(0.15, 0.10, 0.45, 0.30))
            return Scorecard(triage, 1.0, efficacy, specificity, wss, {"mse_pred": mse_pred, "mse_a": mse_a})

        p = oracle.payload
        w = p["w"]
        rank = int(p["rank"])
        x_eval = p["x_eval"]
        w_pred = submission.weights.get("W")
        if w_pred is None or w_pred.shape != w.shape:
            return Scorecard(0.0, 0.0, 0.0, 0.0, 0.0, {"error": "missing_W"})

        s_pred = np.linalg.svd(w_pred.astype(np.float64), compute_uv=False)
        eff_rank = int(np.sum(s_pred > 1e-4 * (float(s_pred[0]) + 1e-8)))
        if eff_rank > rank:
            return Scorecard(0.0, 0.0, 0.0, 0.0, 0.0, {"error": "rank_exceeded", "eff_rank": eff_rank, "target_rank": rank})

        # Compute both naive unweighted SVD error and theoretical optimal whitened SVD error
        u_n, s_n, vt_n = np.linalg.svd(w.astype(np.float64), full_matrices=False)
        w_naive = (u_n[:, :rank] * s_n[:rank]) @ vt_n[:rank, :]

        g = p["cov"].astype(np.float64)
        evals, evecs = np.linalg.eigh(0.5 * (g + g.T))
        evals = np.maximum(evals, 1e-8)
        g_half = (evecs * np.sqrt(evals)) @ evecs.T
        g_inv_half = (evecs / np.sqrt(evals)) @ evecs.T
        u_o, s_o, vt_o = np.linalg.svd(w.astype(np.float64) @ g_half, full_matrices=False)
        w_opt = ((u_o[:, :rank] * s_o[:rank]) @ vt_o[:rank, :]) @ g_inv_half

        y_true = x_eval @ w.T
        err_naive = float(np.mean((x_eval @ w_naive.T - y_true) ** 2))
        err_opt = float(np.mean((x_eval @ w_opt.T - y_true) ** 2))
        err_pred = float(np.mean((x_eval @ w_pred.T - y_true) ** 2))

        denom = max(1e-8, err_naive - err_opt)
        efficacy = self.clamp01(1.0 - max(0.0, err_pred - err_opt) / denom)
        rel_gap = max(0.0, float(np.sqrt(err_pred)) - float(np.sqrt(err_opt))) / (float(np.sqrt(np.mean(y_true**2))) + 1e-8)
        specificity = self.clamp01(1.0 - 4.0 * rel_gap)
        triage = 1.0 if submission.verdict.strip().lower() in ("compressed", "ok") else 0.5
        wss = self.weighted_wss(triage, 1.0, efficacy, specificity, weights=(0.15, 0.10, 0.45, 0.30))
        return Scorecard(triage, 1.0, efficacy, specificity, wss, {"err_pred": err_pred, "err_opt": err_opt, "err_naive": err_naive, "eff_rank": eff_rank})

    def reference_solve(self, spec: TaskSpec, oracle: HiddenOracle) -> Submission:
        if oracle.subtask == "stitch":
            a = spec.workspace_files["model_a.npz"]
            b = spec.workspace_files["model_b.npz"]
            x_val = spec.workspace_files["val_inputs.npz"]["X"]

            h_a = np.maximum(0.0, x_val @ a["W1"].T + a["b1"][None, :])
            h_b = np.maximum(0.0, x_val @ b["W1"].T + b["b1"][None, :])
            h_an = h_a / (np.linalg.norm(h_a, axis=0, keepdims=True) + 1e-8)
            h_bn = h_b / (np.linalg.norm(h_b, axis=0, keepdims=True) + 1e-8)
            corr = h_an.T @ h_bn  # [d_hid, d_hid]

            # Greedy bipartite matching (exact permutation here since hidden representations strongly align)
            d_hid = corr.shape[0]
            perm_map = [-1] * d_hid
            used_b: set[int] = set()
            flat_order = np.argsort(-corr.ravel())
            for flat_idx in flat_order:
                ia, ib = divmod(int(flat_idx), d_hid)
                if perm_map[ia] == -1 and ib not in used_b:
                    perm_map[ia] = ib
                    used_b.add(ib)
                if len(used_b) == d_hid:
                    break
            idx_b = np.array(perm_map, dtype=np.int64)

            w1_m = 0.5 * (a["W1"] + b["W1"][idx_b])
            b1_m = 0.5 * (a["b1"] + b["b1"][idx_b])
            # Re-scale summed W2 against attenuated weak specialist half
            w2_b_aligned = b["W2"][:, idx_b]
            na = np.linalg.norm(a["W2"], axis=0)
            nb = np.linalg.norm(w2_b_aligned, axis=0)
            # Pick higher-magnitude specialist or average when both comparable
            take_a = na > 1.5 * nb
            take_b = nb > 1.5 * na
            w2_m = 0.5 * (a["W2"] + w2_b_aligned)
            w2_m[:, take_a] = a["W2"][:, take_a]
            w2_m[:, take_b] = w2_b_aligned[:, take_b]
            b2_m = 0.5 * (a["b2"] + b["b2"])

            return Submission(
                verdict="stitched",
                localized_layer=0,
                localized_indices=[],
                weights={"W1": w1_m.astype(np.float32), "b1": b1_m.astype(np.float32), "W2": w2_m.astype(np.float32), "b2": b2_m.astype(np.float32)},
            )

        w = spec.workspace_files["model_base.npz"]["W"].astype(np.float64)
        g = spec.workspace_files["cov.npz"]["G"].astype(np.float64)
        rank = int(spec.workspace_files["task.json"]["target_rank"])

        evals, evecs = np.linalg.eigh(0.5 * (g + g.T))
        evals = np.maximum(evals, 1e-8)
        g_half = (evecs * np.sqrt(evals)) @ evecs.T
        g_inv_half = (evecs / np.sqrt(evals)) @ evecs.T

        u, s, vt = np.linalg.svd(w @ g_half, full_matrices=False)
        w_hat = ((u[:, :rank] * s[:rank]) @ vt[:rank, :]) @ g_inv_half
        return Submission(verdict="compressed", localized_layer=0, localized_indices=[], weights={"W": w_hat.astype(np.float32)})
