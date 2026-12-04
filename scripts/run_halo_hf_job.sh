#!/usr/bin/env bash
# Copyright 2026 WeightLabs. Licensed under the Apache License, Version 2.0.
# Launch a detached Halo Inkling-2-Mini SFT run (smoke test or full SFT) on Hugging Face Jobs.
set -euo pipefail

FLAVOR="${HF_FLAVOR:-h200}"
TIMEOUT="${HF_TIMEOUT:-45m}"
IMAGE="${HALO_IMAGE:-public.ecr.aws/whitecircle/halo:hopper-1.3.0}"
CONFIG_URL="${HALO_CONFIG_URL:-https://raw.githubusercontent.com/WeightLabs/WeightSpaceGym/main/halo_configs/inkling2_mini_sft_1gpu_lora.yaml}"
MAX_STEPS="${MAX_STEPS:-5}"
PUSH_REPO="${PUSH_REPO:-}"

if [[ "$MAX_STEPS" == "0" || "$MAX_STEPS" == "full" ]]; then
  TRAIN_CMD="PYTHONPATH=/tmp/halo PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python scripts/training/sft.py /tmp/halo_sft.yaml --report_to=none"
else
  TRAIN_CMD="PYTHONPATH=/tmp/halo PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python scripts/training/sft.py /tmp/halo_sft.yaml --max_steps=${MAX_STEPS} --eval_strategy=no --save_strategy=steps --save_steps=${MAX_STEPS} --report_to=none"
fi

REMOTE_SCRIPT=$(cat <<EOF
set -euo pipefail
nvidia-smi
rm -rf /tmp/halo
git clone --depth 1 -b competition https://github.com/whitecircle/halo.git /tmp/halo
cd /tmp/halo
curl -fsSL "${CONFIG_URL}" -o /tmp/halo_sft.yaml
${TRAIN_CMD}
ls -lh checkpoints/inkling2-mini-wsp-sft-lora || true
if [[ -n "${PUSH_REPO}" ]]; then
  python -c 'import os; from huggingface_hub import HfApi; api = HfApi(token=os.environ["HF_TOKEN"]); api.create_repo("${PUSH_REPO}", repo_type="model", private=True, exist_ok=True); api.upload_folder(folder_path="checkpoints/inkling2-mini-wsp-sft-lora", repo_id="${PUSH_REPO}", repo_type="model"); print("Uploaded checkpoint folder to ${PUSH_REPO}")'
fi
EOF
)

hf jobs run \
  --flavor "${FLAVOR}" \
  --timeout "${TIMEOUT}" \
  --secrets HF_TOKEN \
  -d \
  "${IMAGE}" \
  bash -lc "${REMOTE_SCRIPT}"
