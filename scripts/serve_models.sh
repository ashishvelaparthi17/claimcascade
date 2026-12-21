#!/usr/bin/env bash
# Start both local model tiers (free, Apple Silicon). Ctrl-C stops both.
#   small (fine-tuned) on :8080   large (open 7B) on :8081
set -euo pipefail
SMALL="${SMALL_MODEL:-checkpoints/qwen1.5b-lora-fused}"
LARGE="${LARGE_MODEL:-mlx-community/Qwen2.5-7B-Instruct-4bit}"
trap 'kill 0' EXIT
if [ -d "$SMALL" ]; then
  python -m mlx_lm server --model "$SMALL" --port 8080 &
else
  echo "No fine-tuned model at $SMALL yet; starting the large model only."
fi
python -m mlx_lm server --model "$LARGE" --port 8081 &
wait
