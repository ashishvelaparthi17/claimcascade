#!/usr/bin/env bash
# Fine-tune the small model with LoRA on Apple Silicon, then fuse the adapter.
# Usage: scripts/train.sh [config]   (default: configs/lora_qwen1.5b.yaml)
set -euo pipefail
CONFIG="${1:-configs/lora_qwen1.5b.yaml}"
MODEL=$(awk -F'"' '/^model:/{print $2}' "$CONFIG")
ADAPTER=$(awk -F'"' '/^adapter_path:/{print $2}' "$CONFIG")

claimcascade train prepare                          # data/processed -> data/sft (chat format)
python -m mlx_lm lora -c "$CONFIG"                   # train; checkpoints every save_every steps
python -m mlx_lm fuse --model "$MODEL" --adapter-path "$ADAPTER" \
  --save-path "${ADAPTER}-fused"                     # single deployable model directory
echo "Done. Serve it with: scripts/serve_models.sh"
