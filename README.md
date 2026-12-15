# Moderating by the Rules: Dual-Evidence Retrieval for Annotation-Guideline-Grounded Abuse Classification

**Accepted at AAAI 2027**

## Run

Place the CAD codebook, split TSVs, and thread graphs at the paths in [configs/default.yaml](configs/default.yaml). Run from the repository root on a CUDA GPU.

```bash
python -m pip install -r requirements.txt datasets "transformers>=4.46,<5"
export PYTHONPATH="$PWD" CUDA_VISIBLE_DEVICES=0

python scripts/01_build_indexes.py
python scripts/02_prepare_data.py
python scripts/05_build_gen_eval_subset.py
python scripts/03_train_lora.py --class-weighted-loss --cw-scheme sqrt
python scripts/04_evaluate.py --split test --adapter outputs/lora_5class
```
