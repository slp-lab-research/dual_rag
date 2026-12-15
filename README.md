# Moderating by the Rules: Dual-Evidence Retrieval for Annotation-Guideline-Grounded Abuse Classification

**Accepted at AAAI 2027**

This repository provides the five-class training and evaluation recipe for the Contextual Abuse Dataset (CAD). It fine-tunes Qwen2.5-7B-Instruct with LoRA using conversation context, retrieved annotation rules, and labeled training examples.

The dataset, precomputed thread graphs, model weights, and experiment outputs are excluded.

## Repository layout

```text
.
├── configs/default.yaml              # five-class configuration
├── scripts/
│   ├── 01_build_indexes.py           # index rules and training examples
│   ├── 02_prepare_data.py            # build prompts for each split
│   ├── 05_build_gen_eval_subset.py   # select validation threads
│   ├── 03_train_lora.py              # fine-tune the adapter
│   └── 04_evaluate.py                # generate predictions and score them
├── src/
│   ├── data/
│   ├── retrieval/
│   ├── prompt/
│   ├── training/
│   └── inference/
└── requirements.txt
```

## Environment

Run the commands from the repository root. The default configuration uses 4-bit quantization and requires a CUDA GPU with BF16 support.

```bash
conda create -n moderating python=3.10 -y
conda activate moderating

python -m pip install -r requirements.txt datasets "transformers>=4.46,<5"
export PYTHONPATH="$PWD"
export CUDA_VISIBLE_DEVICES=0
```

## Prepare data

Download the [CAD release](https://doi.org/10.5281/zenodo.4881008) and prepare the thread graphs separately. For each split (`train`, `dev`, `test`), use the paths in [configs/default.yaml](configs/default.yaml).

```text
external/cad_naacl2021/data/
├── cad_codebook_april2021.pdf
└── graph/
    ├── cad_<split>.tsv
    └── cad_graph_<split>.jsonl
```

Build the retrieval indexes and prompts, then run step 05 **before training** to create the validation subset.

```bash
python scripts/01_build_indexes.py
python scripts/02_prepare_data.py
python scripts/05_build_gen_eval_subset.py
```

## Train

Enable Label-Decision Reweighted Loss (LDRL) with square-root class weights.

```bash
python scripts/03_train_lora.py --class-weighted-loss --cw-scheme sqrt
```

The trainer saves the best adapter to `outputs/lora_5class/`.

## Evaluate

```bash
python scripts/04_evaluate.py --split test --adapter outputs/lora_5class
```

The evaluator prints classification metrics and writes predictions to `outputs/predictions_test_lora.jsonl`. Omit `--adapter outputs/lora_5class` to evaluate the base model on the same prompts.

## Acknowledgements

We use the [Contextual Abuse Dataset and annotation codebook](https://github.com/dongpng/cad_naacl2021) from Vidgen et al. (NAACL 2021), [BGE-base-en-v1.5](https://huggingface.co/BAAI/bge-base-en-v1.5) for retrieval, and [Qwen2.5-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct) for classification.
