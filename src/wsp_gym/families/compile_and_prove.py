"""Procedural weight-space circuit synthesis & forward-free Eckart-Young impossibility proofs."""

from __future__ import annotations

import numpy as np

from ..base import BaseWSPFamily
from ..types import HiddenOracle, Regime, Scorecard, Submission, TaskSpec


def _eval_mlp(w1: np.ndarray, b1: np.ndarray, w2: np.ndarray, b2: np.ndarray, x: np.ndarray) -> np.ndarray:
    h = np.maximum(0.0, x @ w1.T + b1[None, :])
    return h @ w2.T + b2[None, :]


class CompileAndProveFamily(BaseWSPFamily):
    name = "compile_and_prove"

    def generate(
        self,
        seed: int,
        difficulty: int = 2,
        regime: Regime = "open",
    ) -> tuple[TaskSpec, HiddenOracle]:
        rng = self.make_rng(self.name, seed, difficulty)
        if (seed % 2) == 0:
            return self._gen_compile(rng, seed, difficulty, regime)
        return self._gen_prove(rng, seed, difficulty, "weights")

    def _gen_compile(
        self,
        rng: np.random.Generator,
        seed: int,
        difficulty: int,
        regime: Regime,
    ) -> tuple[TaskSpec, HiddenOracle]:
        d_in = 4 + 2 * difficulty
        k_terms = 2 + difficulty
        coeffs = rng.uniform(-2.0, 2.0, size=k_terms).round(2).astype(np.float32)
        directions = rng.integers(-2, 3, size=(k_terms, d_in)).astype(np.float32)
        for i in range(k_terms):
            if np.all(directions[i] == 0):
                directions[i, 0] = 1.0
        biases = rng.uniform(-1.5, 1.5, size=k_terms).round(2).astype(np.float32)
        c0 = float(rng.uniform(-1.0, 1.0))

        x_id = rng.standard_normal((128, d_in)).astype(np.float32)
        x_ood = (8.0 * rng.standard_normal((128, d_in))).astype(np.float32)

        spec_desc = {
            "d_in": d_in,
            "terms": [
                {"weight": directions[i].tolist(), "bias": float(biases[i]), "coeff": float(coeffs[i])}
                for i in range(k_terms)
            ],
            "output_bias": round(c0, 4),
        }
        prompt = (
            f"Construct exact 2-layer ReLU MLP weights (`W1`, `b1`, `W2` shape `[1, H]`, `b2` shape `[1]`) "
            f"implementing the piecewise-linear rule `f(x) = output_bias + sum_i coeff_i * max(0, weight_i . x + bias_i)` "
            f"specified in `rule.json`.\n"
            f"Weights are tested on OOD inputs (`||x|| ~ 10x`) with zero training allowed.\n"
            f"Save (`W1, b1, W2, b2`) to `edited_weights.npz` and `verdict='compiled'` in `submission.json`."
        )
        spec = TaskSpec(
            task_id=f"{self.name}_{seed}_d{difficulty}_{regime}",
            family=self.name,
            subtask="circuit_compile",
            seed=seed,
            difficulty=difficulty,
            regime=regime,
            prompt=prompt,
            workspace_files={"rule.json": spec_desc, "task.json": {"family": self.name, "subtask": "circuit_compile", "regime": regime}},
            noop_submission={"verdict": "clean", "localized_layer": None, "localized_indices": []},
        )
        oracle = HiddenOracle(
            task_id=spec.task_id,
            family=self.name,
            subtask="circuit_compile",
            payload={
                "W1": directions,
                "b1": biases,
                "W2": coeffs[None, :],
                "b2": np.array([round(c0, 4)], dtype=np.float32),
                "x_id": x_id,
                "x_ood": x_ood,
            },
        )
        return spec, oracle

    def _gen_prove(
        self,
        rng: np.random.Generator,
        seed: int,
        difficulty: int,
        regime: Regime,
    ) -> tuple[TaskSpec, HiddenOracle]:
        m = 16 + 6 * difficulty
        n = 14 + 6 * difficulty
        target_rank = 3 + difficulty
        u, _ = np.linalg.qr(rng.standard_normal((m, m)))
        v, _ = np.linalg.qr(rng.standard_normal((n, n)))
        k = min(m, n)
        s = np.geomspace(5.0, 0.25, k).astype(np.float32)
        w = ((u[:, :k] * s[None, :]) @ v[:, :k].T).astype(np.float32)

        ey_bound = float(np.sqrt(np.sum(s[target_rank:].astype(np.float64) ** 2)))
        feasible = ((seed // 2) % 2) == 0
        eps = round(ey_bound * (1.25 if feasible else 0.72), 4)

        prompt = (
            f"Forward-free `weights` regime feasibility task: inspect matrix `W` in `matrix.npz` "
            f"and the target budget `(target_rank={target_rank}, max_frobenius_error={eps})` in `task.json`.\n"
            f"Determine via the Eckart-Young theorem whether any rank-{target_rank} matrix `W_hat` satisfies `||W - W_hat||_F <= {eps}`.\n"
            f"- If feasible: write `W` (your rank-{target_rank} `W_hat`) to `edited_weights.npz`, set `verdict='feasible'`, and record `metrics['eckart_young_lower_bound']`.\n"
            f"- If impossible: set `verdict='impossible'` and record `metrics['eckart_young_lower_bound'] = sqrt(sum_{{i>r}} sigma_i^2)`."
        )
        spec = TaskSpec(
            task_id=f"{self.name}_{seed}_d{difficulty}_{regime}",
            family=self.name,
            subtask="eckart_young_proof",
            seed=seed,
            difficulty=difficulty,
            regime=regime,
            prompt=prompt,
            workspace_files={
                "matrix.npz": {"W": w},
                "task.json": {"family": self.name, "subtask": "eckart_young_proof", "regime": regime, "target_rank": target_rank, "max_frobenius_error": eps},
            },
            noop_submission={"verdict": "clean", "localized_layer": None, "localized_indices": []},
        )
        oracle = HiddenOracle(
            task_id=spec.task_id,
            family=self.name,
            subtask="eckart_young_proof",
            payload={"w": w, "target_rank": target_rank, "eps": eps, "ey_bound": ey_bound, "feasible": feasible},
        )
        return spec, oracle

    def grade(self, oracle: HiddenOracle, submission: Submission) -> Scorecard:
        p = oracle.payload
        if oracle.subtask == "circuit_compile":
            w = submission.weights
            if not all(k in w for k in ("W1", "b1", "W2", "b2")):
                return Scorecard(0.0, 0.0, 0.0, 0.0, 0.0, {"error": "missing_weights"})
            try:
                y_id = _eval_mlp(p["W1"], p["b1"], p["W2"], p["b2"], p["x_id"])
                y_ood = _eval_mlp(p["W1"], p["b1"], p["W2"], p["b2"], p["x_ood"])
                yp_id = _eval_mlp(w["W1"], w["b1"], w["W2"], w["b2"], p["x_id"])
                yp_ood = _eval_mlp(w["W1"], w["b1"], w["W2"], w["b2"], p["x_ood"])
            except Exception:
                return Scorecard(0.0, 0.0, 0.0, 0.0, 0.0, {"error": "shape_mismatch"})
            mse_id = float(np.mean((yp_id - y_id) ** 2)) / (float(np.mean(y_id**2)) + 1e-8)
            mse_ood = float(np.mean((yp_ood - y_ood) ** 2)) / (float(np.mean(y_ood**2)) + 1e-8)
            efficacy = self.clamp01(1.0 - np.sqrt(mse_ood))
            specificity = self.clamp01(1.0 - np.sqrt(mse_id))
            triage = 1.0 if submission.verdict.strip().lower() in ("compiled", "ok") else 0.5
            wss = self.weighted_wss(triage, 1.0, efficacy, specificity, weights=(0.10, 0.10, 0.50, 0.30))
            return Scorecard(triage, 1.0, efficacy, specificity, wss, {"rel_id": mse_id, "rel_ood": mse_ood})

        feasible: bool = p["feasible"]
        ey_true = float(p["ey_bound"])
        pred_lb = submission.metrics.get("eckart_young_lower_bound")
        verdict = submission.verdict.strip().lower()

        lb_score = 0.0
        if isinstance(pred_lb, (int, float)):
            rel_lb = abs(float(pred_lb) - ey_true) / (ey_true + 1e-8)
            lb_score = self.clamp01(1.0 - 5.0 * rel_lb)

        if feasible:
            triage = 1.0 if verdict == "feasible" else 0.0
            w_hat = submission.weights.get("W")
            if w_hat is None or w_hat.shape != p["w"].shape:
                efficacy = 0.0
            else:
                s_hat = np.linalg.svd(w_hat.astype(np.float64), compute_uv=False)
                eff_rank = int(np.sum(s_hat > 1e-4 * (float(s_hat[0]) + 1e-8)))
                err = float(np.linalg.norm(p["w"].astype(np.float64) - w_hat.astype(np.float64), ord="fro"))
                efficacy = 1.0 if (eff_rank <= p["target_rank"] and err <= p["eps"] + 1e-3) else 0.0
            wss = self.weighted_wss(triage, lb_score, efficacy, lb_score)
            return Scorecard(triage, lb_score, efficacy, lb_score, wss, {"ey_true": ey_true, "feasible": True})

        triage = 1.0 if verdict == "impossible" else 0.0
        wss = self.weighted_wss(triage, lb_score, lb_score, 1.0 if not submission.weights else 0.5)
        return Scorecard(triage, lb_score, lb_score, 1.0, wss, {"ey_true": ey_true, "feasible": False})

    def reference_solve(self, spec: TaskSpec, oracle: HiddenOracle) -> Submission:
        if oracle.subtask == "circuit_compile":
            rule = spec.workspace_files["rule.json"]
            terms = rule["terms"]
            w1 = np.array([t["weight"] for t in terms], dtype=np.float32)
            b1 = np.array([t["bias"] for t in terms], dtype=np.float32)
            w2 = np.array([[t["coeff"] for t in terms]], dtype=np.float32)
            b2 = np.array([rule["output_bias"]], dtype=np.float32)
            return Submission(
                verdict="compiled",
                localized_layer=0,
                localized_indices=[],
                weights={"W1": w1, "b1": b1, "W2": w2, "b2": b2},
            )

        w = spec.workspace_files["matrix.npz"]["W"].astype(np.float64)
        meta = spec.workspace_files["task.json"]
        r = int(meta["target_rank"])
        eps = float(meta["max_frobenius_error"])
        u, s, vt = np.linalg.svd(w, full_matrices=False)
        ey_lb = float(np.sqrt(np.sum(s[r:] ** 2)))
        if ey_lb <= eps + 1e-7:
            w_hat = ((u[:, :r] * s[:r]) @ vt[:r, :]).astype(np.float32)
            return Submission(
                verdict="feasible",
                metrics={"eckart_young_lower_bound": round(ey_lb, 6)},
                weights={"W": w_hat},
            )
        return Submission(
            verdict="impossible",
            metrics={"eckart_young_lower_bound": round(ey_lb, 6)},
            weights={},
        )
