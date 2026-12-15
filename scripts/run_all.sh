#!/usr/bin/env bash
# End-to-end pipeline. Run from project root: bash scripts/run_all.sh
set -euo pipefail

cd "$(dirname "$0")/.."
export PYTHONPATH=$PWD
export CUDA_VISIBLE_DEVICES=3

# echo "==== [1/4] Building retrieval indexes ===="
# python3 scripts/01_build_indexes.py

# echo "==== [2/4] Building RAG-enriched prompt JSONLs ===="
# python3 scripts/02_prepare_data.py

# echo "==== [3/4] LoRA SFT on train; dev for early stopping ===="
# python3 scripts/03_train_lora.py

echo "==== [4/4] Evaluating ===="
# fine-tuned model on test (final)
python3 scripts/04_evaluate.py --split test --adapter outputs/lora_5class

# zero-shot baseline (no adapter)
python3 scripts/04_evaluate.py --split test

echo "Done. Predictions are in outputs/."
