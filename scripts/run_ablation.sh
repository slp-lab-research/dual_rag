#!/usr/bin/env bash
# Run one ablation end-to-end.
#
# Usage:
#   bash scripts/run_ablation.sh <config_name> <cuda_device>
# Example:
#   bash scripts/run_ablation.sh no_codebook 0
#   bash scripts/run_ablation.sh no_exemplars 2
#   bash scripts/run_ablation.sh no_codebook_no_exemplars 3
set -euo pipefail

NAME="${1:?usage: run_ablation.sh <name> <cuda>}"
CUDA="${2:?usage: run_ablation.sh <name> <cuda>}"

cd "$(dirname "$0")/.."
export PYTHONPATH=$PWD
export CUDA_VISIBLE_DEVICES=$CUDA

CONFIG="configs/${NAME}.yaml"
DATA_DIR="data/${NAME}"

if [[ ! -f "$CONFIG" ]]; then
  echo "config not found: $CONFIG"; exit 1
fi

# 1) data dir + symlink FAISS index (shared with default data dir)
mkdir -p "$DATA_DIR"
if [[ ! -e "$DATA_DIR/index" ]]; then
  ln -s ../index "$DATA_DIR/index"
  echo "Linked $DATA_DIR/index -> ../index"
fi

# 2) re-build prompt JSONLs with this ablation's retrieval settings
echo "==== [1/3] Prepare prompts (config=$CONFIG) ===="
python3 scripts/02_prepare_data.py --config "$CONFIG"

# 3) build stratified dev subset for generation eval
echo "==== [2/3] Build gen-eval subset ===="
python3 scripts/05_build_gen_eval_subset.py \
  --in_file "$DATA_DIR/sft_dev.jsonl" \
  --out_file "$DATA_DIR/sft_dev_gen_eval.jsonl"

# 4) train
echo "==== [3/3] Train LoRA ===="
python3 scripts/03_train_lora.py --config "$CONFIG"

echo "Done. Adapter saved under outputs/lora_5class_${NAME}/"
