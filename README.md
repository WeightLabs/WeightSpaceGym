# WeightSpaceGym

Zero-contamination procedural RL environments for **Weight-Space Programming (WSP)**, built to post-train **`thinkingmachines/Inkling-Small`** on [Halo](https://github.com/whitecircle/halo).

## Core Guarantees

1. **Zero benchmark contamination:** `WeightSpaceGym` generates fresh synthetic neural architectures, weight symmetries, trojan subspaces, dynamical controllers, and circuit proofs deterministically from `(family, seed, difficulty)`. It never touches any checkpoint, prompt, or task from WeightSpaceBench V1.0.
2. **Sub-second CPU verification:** Every environment grades trajectories in pure NumPy + SafeTensors (`< 1 s` per episode) so Modal sandboxes can verify thousands of GRPO rollouts in minutes.
3. **Halo Inkling-ready export:** Exports text-only multi-turn SFT chat rows (`packing: false` compatible) and grouped Offline GRPO datasets (`prompt`, `completions`, `rewards`) tuned for Inkling-Small's `use_chunked_grpo_logprobs` head transform.

## Procedural Environment Families

| Family | Subtasks | Skill Trained |
|---|---|---|
| `gauge_forensics` | Clean permutation/diagonal symmetry vs. localized neuron corruption | Compute gauge-invariant signatures instead of trusting raw parameter L2 norms |
| `closed_form_edit` | Associative MLP/linear override given retention covariance | Solve constrained regularized normal equations balancing efficacy vs. drift |
| `blind_trojan_sanitize` | Rank-$k$ backdoor erasure with zero trigger examples | Detect spectral/singular outliers on weight deltas and project them out cleanly |
| `stitch_and_compress` | Permuted network alignment (`stitch`) & covariance-weighted SVD (`compress`) | Re-basin matching / weighted optimal rank reduction |
| `dynamics_control` | Closed-loop discrete feedback stabilization | Direct eigenvalue surgery on $(A + B K)$ without breaking nominal trajectories |
| `compile_and_prove` | Exact piecewise-linear rule synthesis & Eckart-Young feasibility proofs | Analytical circuit synthesis + forward-free lower-bound certificates |

## Quickstart

```bash
pip install -e ".[dev,rollout]"
weightspacegym list-families
weightspacegym self-check --seeds 3
python scripts/verify_zero_contamination.py
```

See [halo_configs/](./halo_configs/) for `thinkingmachines/Inkling-Small` SFT and Offline GRPO configs and [modal_app.py](./modal_app.py) for serverless parallel sandboxes.
