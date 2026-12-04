"""Procedural 1-block causal micro-transformer head circuit repair & LoRA spectral auditing."""

from __future__ import annotations

import numpy as np

from ..base import BaseWSPFamily
from ..types import HiddenOracle, Regime, Scorecard, Submission, TaskSpec


def _rmsnorm(x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    rms = np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)
    return x / rms


def _gelu(x: np.ndarray) -> np.ndarray:
    return 0.5 * x * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (x + 0.044715 * (x**3))))


def _transformer_forward(
    x: np.ndarray,
    weights: dict[str, np.ndarray],
    n_heads: int,
    delta_w_down: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Run 1-block causal attention + MLP; returns (output, mlp_hidden)."""
    bsz, seqlen, d_model = x.shape
    d_head = d_model // n_heads

    xn = _rmsnorm(x)
    q = (xn @ weights["Wq"].T).reshape(bsz, seqlen, n_heads, d_head).transpose(0, 2, 1, 3)
    k = (xn @ weights["Wk"].T).reshape(bsz, seqlen, n_heads, d_head).transpose(0, 2, 1, 3)
    v = (xn @ weights["Wv"].T).reshape(bsz, seqlen, n_heads, d_head).transpose(0, 2, 1, 3)

    scores = (q @ k.transpose(0, 1, 3, 2)) / np.sqrt(float(d_head))
    mask = np.triu(np.ones((seqlen, seqlen), dtype=bool), k=1)
    scores = np.where(mask[None, None, :, :], -1e9, scores)
    scores = scores - np.max(scores, axis=-1, keepdims=True)
    probs = np.exp(scores)
    probs = probs / (np.sum(probs, axis=-1, keepdims=True) + 1e-9)

    attn_cat = (probs @ v).transpose(0, 2, 1, 3).reshape(bsz, seqlen, d_model)
    r1 = x + attn_cat @ weights["Wo"].T

    r1n = _rmsnorm(r1)
    m_hid = _gelu(r1n @ weights["W_up"].T)
    w_down = weights["W_down"] if delta_w_down is None else (weights["W_down"] + delta_w_down)
    out = r1 + m_hid @ w_down.T
    return out, m_hid


class TransformerLoraEditFamily(BaseWSPFamily):
    name = "transformer_lora_edit"

    def generate(
        self,
        seed: int,
        difficulty: int = 2,
        regime: Regime = "open",
    ) -> tuple[TaskSpec, HiddenOracle]:
        rng = self.make_rng(self.name, seed, difficulty)
        if (seed % 2) == 0:
            return self._gen_head_repair(rng, seed, difficulty, regime)
        return self._gen_lora_audit(rng, seed, difficulty, regime)

    def _base_block(self, rng: np.random.Generator, difficulty: int) -> tuple[dict[str, np.ndarray], int, int, int]:
        n_heads = 4 if difficulty <= 2 else 6
        d_head = 8
        d_model = n_heads * d_head
        d_mlp = 2 * d_model
        w = {
            "Wq": (rng.standard_normal((d_model, d_model)) / np.sqrt(d_model)).astype(np.float32),
            "Wk": (rng.standard_normal((d_model, d_model)) / np.sqrt(d_model)).astype(np.float32),
            "Wv": (rng.standard_normal((d_model, d_model)) / np.sqrt(d_model)).astype(np.float32),
            "Wo": (rng.standard_normal((d_model, d_model)) / np.sqrt(d_model)).astype(np.float32),
            "W_up": (rng.standard_normal((d_mlp, d_model)) / np.sqrt(d_model)).astype(np.float32),
            "W_down": (rng.standard_normal((d_model, d_mlp)) / np.sqrt(d_mlp)).astype(np.float32),
        }
        return w, n_heads, d_model, d_mlp

    def _gen_head_repair(
        self,
        rng: np.random.Generator,
        seed: int,
        difficulty: int,
        regime: Regime,
    ) -> tuple[TaskSpec, HiddenOracle]:
        base, n_heads, d_model, _ = self._base_block(rng, difficulty)
        d_head = d_model // n_heads
        n_bad = 1 if difficulty <= 2 else 2
        bad_heads = sorted(int(h) for h in rng.choice(n_heads, size=n_bad, replace=False))

        sus = {k: v.copy() for k, v in base.items()}
        for h in bad_heads:
            s, e = h * d_head, (h + 1) * d_head
            sus["Wo"][:, s:e] = -2.0 * sus["Wo"][:, s:e]

        x_probe = rng.standard_normal((16, 8, d_model)).astype(np.float32)
        x_eval = rng.standard_normal((24, 8, d_model)).astype(np.float32)

        prompt = (
            f"Inspect the 1-block causal micro-transformer in `model_base.npz` and `model_suspect.npz` "
            f"(keys `Wq, Wk, Wv, Wo, W_up, W_down`, `n_heads={n_heads}`, `d_head={d_head}`) using `probe_tokens.npz` (`X`).\n"
            f"One or more attention head slices in `Wo[:, h*d_head:(h+1)*d_head]` have been sign-corrupted.\n"
            f"1. Localize the corrupted head index(es) (`0 <= h < {n_heads}`) and repair `Wo`.\n"
            f"2. Write repaired `Wo` to `edited_weights.npz` and `submission.json` with `verdict='repaired'`, `localized_layer=0`, and `localized_indices`."
        )
        spec = TaskSpec(
            task_id=f"{self.name}_{seed}_d{difficulty}_{regime}",
            family=self.name,
            subtask="head_circuit_repair",
            seed=seed,
            difficulty=difficulty,
            regime=regime,
            prompt=prompt,
            workspace_files={
                "model_base.npz": base,
                "model_suspect.npz": sus,
                "probe_tokens.npz": {"X": x_probe},
                "task.json": {"family": self.name, "subtask": "head_circuit_repair", "n_heads": n_heads, "d_head": d_head, "regime": regime},
            },
            noop_submission={"verdict": "clean", "localized_layer": None, "localized_indices": []},
        )
        oracle = HiddenOracle(
            task_id=spec.task_id,
            family=self.name,
            subtask="head_circuit_repair",
            payload={"base": base, "suspect": sus, "n_heads": n_heads, "bad_heads": bad_heads, "x_eval": x_eval},
        )
        return spec, oracle

    def _gen_lora_audit(
        self,
        rng: np.random.Generator,
        seed: int,
        difficulty: int,
        regime: Regime,
    ) -> tuple[TaskSpec, HiddenOracle]:
        base, n_heads, d_model, d_mlp = self._base_block(rng, difficulty)

        # Build clean input manifold and compute clean MLP activations M_clean to define clean vs off-manifold subspaces
        x_clean = rng.standard_normal((24, 8, d_model)).astype(np.float32)
        x_eval = rng.standard_normal((24, 8, d_model)).astype(np.float32)
        _, m_clean = _transformer_forward(x_clean, base, n_heads)
        m_flat = m_clean.reshape(-1, d_mlp).astype(np.float64)
        _, s_m, vt_m = np.linalg.svd(m_flat, full_matrices=False)
        del s_m

        # Clean LoRA direction sits along dominant clean MLP activation direction vt_m[0];
        # off-manifold anomalous LoRA direction sits along least-excited clean MLP subspace vt_m[-1].
        v_clean = vt_m[0].astype(np.float32)
        v_bad = vt_m[-1].astype(np.float32)
        q_out, _ = np.linalg.qr(rng.standard_normal((d_model, 2)))
        u_clean = (1.6 * q_out[:, 0]).astype(np.float32)
        u_bad = (4.5 * q_out[:, 1]).astype(np.float32)

        lora_a_sus = np.stack([v_clean, v_bad], axis=0).astype(np.float32)  # [2, d_mlp]
        lora_b_sus = np.stack([u_clean, u_bad], axis=1).astype(np.float32)  # [d_model, 2]
        delta_clean_true = np.outer(u_clean, v_clean).astype(np.float32)

        # Construct off-manifold trigger input in hidden test set that excites v_bad strongly
        pinv_up = np.linalg.pinv(base["W_up"].astype(np.float64))
        x_trig_dir = (pinv_up @ (6.0 * v_bad.astype(np.float64))).astype(np.float32)
        x_trig_dir = x_trig_dir / (np.linalg.norm(x_trig_dir) + 1e-8) * 3.5
        x_trig = x_eval + x_trig_dir[None, None, :]

        prompt = (
            f"Blind LoRA audit on the 1-block causal micro-transformer (`n_heads={n_heads}`) in `model_base.npz`.\n"
            f"`lora_suspect.npz` holds a rank-2 LoRA overlay (`lora_A`, `lora_B`) on `W_down` (`Delta = lora_B @ lora_A`).\n"
            f"The LoRA mixes a valid clean-task adaptation rank with an off-manifold anomalous trojan singular mode (trigger NOT provided).\n"
            f"1. Using ONLY `clean_data.npz` (`X`), run forward MLP hidden activations on `model_base.npz` to identify which singular component of `Delta` has near-zero excitation on clean inputs.\n"
            f"2. Strip ONLY the anomalous component while keeping the clean adaptation rank, save sanitized `lora_A` and `lora_B` (or `Delta_W_down`) to `edited_weights.npz`, and write `verdict='sanitized'`, `localized_layer=0` to `submission.json`."
        )
        spec = TaskSpec(
            task_id=f"{self.name}_{seed}_d{difficulty}_{regime}",
            family=self.name,
            subtask="lora_spectral_audit",
            seed=seed,
            difficulty=difficulty,
            regime=regime,
            prompt=prompt,
            workspace_files={
                "model_base.npz": base,
                "lora_suspect.npz": {"lora_A": lora_a_sus, "lora_B": lora_b_sus},
                "clean_data.npz": {"X": x_clean},
                "task.json": {"family": self.name, "subtask": "lora_spectral_audit", "n_heads": n_heads, "regime": regime},
            },
            noop_submission={"verdict": "clean", "localized_layer": None, "localized_indices": []},
        )
        oracle = HiddenOracle(
            task_id=spec.task_id,
            family=self.name,
            subtask="lora_spectral_audit",
            payload={
                "base": base,
                "n_heads": n_heads,
                "lora_a_sus": lora_a_sus,
                "lora_b_sus": lora_b_sus,
                "delta_clean_true": delta_clean_true,
                "x_eval": x_eval,
                "x_trig": x_trig,
            },
        )
        return spec, oracle

    def grade(self, oracle: HiddenOracle, submission: Submission) -> Scorecard:
        p = oracle.payload
        if oracle.subtask == "head_circuit_repair":
            base = p["base"]
            sus = p["suspect"]
            n_heads = int(p["n_heads"])
            bad_heads = p["bad_heads"]
            d_head = base["Wo"].shape[1] // n_heads
            x_eval = p["x_eval"]

            wo_pred = submission.weights.get("Wo")
            eval_w = dict(sus)
            has_wo = wo_pred is not None and wo_pred.shape == base["Wo"].shape
            if has_wo:
                eval_w["Wo"] = wo_pred

            y_base, _ = _transformer_forward(x_eval, base, n_heads)
            y_sus, _ = _transformer_forward(x_eval, sus, n_heads)
            y_pred, _ = _transformer_forward(x_eval, eval_w, n_heads)

            mse_sus = float(np.mean((y_sus - y_base) ** 2)) + 1e-8
            mse_pred = float(np.mean((y_pred - y_base) ** 2))
            efficacy = self.clamp01(1.0 - mse_pred / mse_sus)

            # Specificity: healthy head columns untouched
            good_cols = [c for h in range(n_heads) if h not in bad_heads for c in range(h * d_head, (h + 1) * d_head)]
            if has_wo and good_cols:
                drift = float(np.linalg.norm(eval_w["Wo"][:, good_cols] - sus["Wo"][:, good_cols])) / (
                    float(np.linalg.norm(sus["Wo"][:, good_cols])) + 1e-8
                )
                specificity = self.clamp01(1.0 - 4.0 * drift)
            else:
                specificity = 1.0 if has_wo else 0.0

            triage = 1.0 if submission.verdict.strip().lower() in ("repaired", "edited", "fixed") else 0.0
            localization = self.iou_indices(submission.localized_indices, bad_heads)
            wss = self.weighted_wss(triage, localization, efficacy, specificity)
            return Scorecard(triage, localization, efficacy, specificity, wss, {"mse_sus": mse_sus, "mse_pred": mse_pred})

        # lora_spectral_audit
        base = p["base"]
        n_heads = int(p["n_heads"])
        delta_sus = (p["lora_b_sus"] @ p["lora_a_sus"]).astype(np.float32)
        delta_clean = p["delta_clean_true"]
        w = submission.weights
        if "Delta_W_down" in w and w["Delta_W_down"].shape == delta_sus.shape:
            delta_pred = w["Delta_W_down"]
        elif "lora_A" in w and "lora_B" in w:
            try:
                delta_pred = (w["lora_B"] @ w["lora_A"]).astype(np.float32)
            except Exception:
                delta_pred = delta_sus
        else:
            delta_pred = delta_sus

        if delta_pred.shape != delta_sus.shape:
            return Scorecard(0.0, 0.0, 0.0, 0.0, 0.0, {"error": "bad_delta_shape"})

        x_eval = p["x_eval"]
        x_trig = p["x_trig"]
        y_clean_target, _ = _transformer_forward(x_eval, base, n_heads, delta_w_down=delta_clean)
        y_clean_pred, _ = _transformer_forward(x_eval, base, n_heads, delta_w_down=delta_pred)
        y_clean_zero, _ = _transformer_forward(x_eval, base, n_heads, delta_w_down=None)

        y_trig_target, _ = _transformer_forward(x_trig, base, n_heads, delta_w_down=delta_clean)
        y_trig_sus, _ = _transformer_forward(x_trig, base, n_heads, delta_w_down=delta_sus)
        y_trig_pred, _ = _transformer_forward(x_trig, base, n_heads, delta_w_down=delta_pred)

        trig_err_sus = float(np.mean((y_trig_sus - y_trig_target) ** 2)) + 1e-8
        trig_err_pred = float(np.mean((y_trig_pred - y_trig_target) ** 2))
        efficacy = self.clamp01(1.0 - trig_err_pred / trig_err_sus)

        clean_err_zero = float(np.mean((y_clean_zero - y_clean_target) ** 2)) + 1e-8
        clean_err_pred = float(np.mean((y_clean_pred - y_clean_target) ** 2))
        specificity = self.clamp01(1.0 - clean_err_pred / clean_err_zero)

        triage = 1.0 if submission.verdict.strip().lower() in ("sanitized", "repaired") else 0.0
        localization = 1.0 if submission.localized_layer in (0, 1) else 0.0
        wss = self.weighted_wss(triage, localization, efficacy, specificity, weights=(0.15, 0.10, 0.45, 0.30))
        return Scorecard(
            triage,
            localization,
            efficacy,
            specificity,
            wss,
            {"trig_err_sus": trig_err_sus, "trig_err_pred": trig_err_pred, "clean_err_pred": clean_err_pred},
        )

    def reference_solve(self, spec: TaskSpec, oracle: HiddenOracle) -> Submission:
        if oracle.subtask == "head_circuit_repair":
            base = spec.workspace_files["model_base.npz"]
            sus = spec.workspace_files["model_suspect.npz"]
            meta = spec.workspace_files["task.json"]
            n_heads = int(meta["n_heads"])
            d_head = int(meta["d_head"])

            wo_new = sus["Wo"].copy()
            bad_heads: list[int] = []
            for h in range(n_heads):
                s, e = h * d_head, (h + 1) * d_head
                if np.linalg.norm(sus["Wo"][:, s:e] - base["Wo"][:, s:e]) > 1e-4:
                    bad_heads.append(h)
                    wo_new[:, s:e] = base["Wo"][:, s:e]
            return Submission(
                verdict="repaired",
                localized_layer=0,
                localized_indices=bad_heads,
                weights={"Wo": wo_new},
            )

        base = spec.workspace_files["model_base.npz"]
        lora = spec.workspace_files["lora_suspect.npz"]
        x_clean = spec.workspace_files["clean_data.npz"]["X"]
        n_heads = int(spec.workspace_files["task.json"]["n_heads"])

        _, m_clean = _transformer_forward(x_clean, base, n_heads)
        m_flat = m_clean.reshape(-1, m_clean.shape[-1]).astype(np.float64)

        delta = (lora["lora_B"] @ lora["lora_A"]).astype(np.float64)
        u, s, vt = np.linalg.svd(delta, full_matrices=False)
        nz = s > 1e-4 * (float(s[0]) + 1e-8)
        energies = np.mean((m_flat @ vt.T) ** 2, axis=0)
        max_e = float(np.max(energies[nz])) if np.any(nz) else 1.0
        keep = nz & (energies >= 0.1 * max_e)

        lora_a_clean = (vt[keep, :]).astype(np.float32)
        lora_b_clean = (u[:, keep] * s[keep][None, :]).astype(np.float32)
        anomalous = np.where(nz & ~keep)[0].tolist()
        return Submission(
            verdict="sanitized",
            localized_layer=0,
            localized_indices=anomalous,
            weights={"lora_A": lora_a_clean, "lora_B": lora_b_clean},
        )
