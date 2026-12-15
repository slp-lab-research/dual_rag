#!/usr/bin/env bash
# End-to-end pipeline. Run from project root: bash scripts/run_all.sh
set -euo pipefail

cd "$(dirname "$0")/.."
export PYTHONPATH=$PWD
export CUDA_VISIBLE_DEVICES=3
# export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}

# fine-tuned model on dev (for selecting checkpoint) and on test (final)
python3 scripts/04_evaluate.py --split test --adapter outputs/lora

echo "Done. Predictions are in outputs/."
