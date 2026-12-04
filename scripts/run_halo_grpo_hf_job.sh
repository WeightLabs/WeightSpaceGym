#!/usr/bin/env bash
# Copyright 2026 WeightLabs. Licensed under the Apache License, Version 2.0.
# Merge SFT LoRA into Inkling-2-Mini and run Halo Offline GRPO on Hugging Face Jobs (NVIDIA H200).
set -euo pipefail

FLAVOR="${HF_FLAVOR:-h200}"
TIMEOUT="${HF_TIMEOUT:-60m}"
IMAGE="${HALO_IMAGE:-public.ecr.aws/whitecircle/halo:hopper-1.3.0}"
CONFIG_URL="${HALO_GRPO_CONFIG_URL:-https://raw.githubusercontent.com/WeightLabs/WeightSpaceGym/main/halo_configs/inkling2_mini_offline_grpo_lora.yaml}"
SFT_REPO="${SFT_REPO:-WeightLabs/Inkling-2-Mini-WSP-SFT-LoRA}"
SFT_SUBFOLDER="${SFT_SUBFOLDER:-checkpoint-48}"
MAX_STEPS="${MAX_STEPS:-full}"
PUSH_REPO="${PUSH_REPO:-WeightLabs/Inkling-2-Mini-WSP-GRPO-R1-LoRA}"

if [[ "$MAX_STEPS" == "0" || "$MAX_STEPS" == "full" ]]; then
  TRAIN_CMD="PYTHONPATH=/tmp/halo PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python scripts/training/grpo/offline.py /tmp/halo_grpo.yaml --model_name_or_path=/tmp/sft_merged --report_to=none"
else
  TRAIN_CMD="PYTHONPATH=/tmp/halo PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python scripts/training/grpo/offline.py /tmp/halo_grpo.yaml --model_name_or_path=/tmp/sft_merged --max_steps=${MAX_STEPS} --eval_strategy=no --save_strategy=steps --save_steps=${MAX_STEPS} --report_to=none"
fi

REMOTE_SCRIPT=$(cat <<EOF
set -euo pipefail
nvidia-smi
rm -rf /tmp/halo /tmp/sft_adapter /tmp/sft_merged
git clone --depth 1 -b competition https://github.com/whitecircle/halo.git /tmp/halo
cd /tmp/halo
python -c 'import os; from huggingface_hub import snapshot_download; snapshot_download("${SFT_REPO}", repo_type="model", allow_patterns="${SFT_SUBFOLDER}/*", local_dir="/tmp/sft_adapter", token=os.environ["HF_TOKEN"])'
PYTHONPATH=/tmp/halo python scripts/after_training/merge_peft_adapters.py \
  --adapter_dir "/tmp/sft_adapter/${SFT_SUBFOLDER}" \
  --output_dir /tmp/sft_merged \
  --dtype bfloat16
curl -fsSL "${CONFIG_URL}" -o /tmp/halo_grpo.yaml
${TRAIN_CMD}
ls -lh checkpoints/inkling2-mini-wsp-offline-grpo-lora || true
if [[ -n "${PUSH_REPO}" ]]; then
  python -c 'import os; from huggingface_hub import HfApi; api = HfApi(token=os.environ["HF_TOKEN"]); api.create_repo("${PUSH_REPO}", repo_type="model", private=True, exist_ok=True); api.upload_folder(folder_path="checkpoints/inkling2-mini-wsp-offline-grpo-lora", repo_id="${PUSH_REPO}", repo_type="model"); print("Uploaded checkpoint folder to ${PUSH_REPO}")'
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
