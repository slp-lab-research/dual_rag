#!/usr/bin/env bash
# Binary classification end-to-end pipeline.
# Uses configs/binary.yaml and writes to data/binary/ + outputs/lora_binary/.
# The 6-class pipeline (scripts/run_all.sh) is NOT touched by this script.

set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=$PWD
export CUDA_VISIBLE_DEVICES=0

CFG=configs/binary.yaml

# echo "==== [1/3] Building BINARY RAG-enriched prompt JSONLs ===="
# python3 scripts/02b_prepare_binary.py --config "$CFG"

echo "==== [2/3] LoRA SFT on BINARY task ===="
python3 scripts/03_train_lora.py --config "$CFG"

echo "==== [3/3] Evaluating BINARY ===="
python3 scripts/04b_evaluate_binary.py --config "$CFG" --split test --adapter outputs/lora_binary_v2

python3 scripts/04b_evaluate_binary.py --config "$CFG" --split test

echo "Done. Binary predictions are in outputs/binary/."
