#!/usr/bin/env bash
# Copyright 2026 WeightLabs. Licensed under the Apache License, Version 2.0.
# Launch Base vs. SFT Inkling-2-Mini evaluation or Offline GRPO rollouts on Hugging Face Jobs (NVIDIA H200).
set -euo pipefail

FLAVOR="${HF_FLAVOR:-h200}"
TIMEOUT="${HF_TIMEOUT:-90m}"
IMAGE="${HALO_IMAGE:-public.ecr.aws/whitecircle/halo:hopper-1.3.0}"
MODE="${EVAL_MODE:-eval-gym}"
UPLOAD_PREFIX="${UPLOAD_PREFIX:-base_vs_sft_r1}"
WSB_HF_REPO="${WSB_HF_REPO:-WeightLabs/WeightSpaceGym-EvalLogs}"
EXTRA_ARGS="${EVAL_EXTRA_ARGS:-}"

REMOTE_SCRIPT=$(cat <<EOF
set -euo pipefail
nvidia-smi
rm -rf /tmp/WeightSpaceGym /tmp/WeightSpaceBench /tmp/wsg_eval_out
git clone --depth 1 https://github.com/WeightLabs/WeightSpaceGym.git /tmp/WeightSpaceGym
if [[ "${MODE}" == "eval-wsb" || "${MODE}" == "eval-all" ]]; then
  python -c 'import os, tarfile; from huggingface_hub import hf_hub_download; p = hf_hub_download("${WSB_HF_REPO}", "harness/wsb_v1_code.tar.gz", repo_type="dataset", token=os.environ["HF_TOKEN"]); tarfile.open(p, "r:gz").extractall("/tmp")'
  PYTHONPATH=/tmp/WeightSpaceBench python /tmp/WeightSpaceBench/scripts/fetch_assets.py --suite compile
  PYTHONPATH=/tmp/WeightSpaceBench python /tmp/WeightSpaceBench/scripts/fetch_assets.py --suite control
fi
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PYTHONPATH=/tmp/WeightSpaceGym/src python /tmp/WeightSpaceGym/scripts/eval_inkling_hf.py \
  --mode "${MODE}" \
  --wsb-dir /tmp/WeightSpaceBench \
  --out-dir /tmp/wsg_eval_out \
  --upload-prefix "${UPLOAD_PREFIX}" \
  ${EXTRA_ARGS}
EOF
)

hf jobs run \
  --flavor "${FLAVOR}" \
  --timeout "${TIMEOUT}" \
  --secrets HF_TOKEN \
  -d \
  "${IMAGE}" \
  bash -lc "${REMOTE_SCRIPT}"
