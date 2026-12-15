"""Run inference on the Qwen3.5-9B + LoRA adapter at outputs/lora and evaluate.

Why a separate script:
  - configs/default.yaml's llm.model is Qwen2.5-7B-Instruct, but outputs/lora was
    actually trained on Qwen/Qwen3.5-9B (per its adapter_config.json).
  - Qwen3.5-9B is a multimodal architecture (Qwen3_5ForConditionalGeneration),
    so it must be loaded with AutoModelForImageTextToText, not AutoModelForCausalLM.
  - Requires `transformers` from main (>= the commit adding `qwen3_5`).

Usage:
  CUDA_VISIBLE_DEVICES=3 PYTHONPATH=. python3 scripts/04d_evaluate_qwen35.py

Optional flags:
  --adapter outputs/lora/checkpoint-2547
  --base-model Qwen/Qwen3.5-9B
  --split test           (uses data/eval_test.jsonl; "dev" uses data/sft_dev.jsonl)
  --batch-size 2
  --limit 20             (small smoke test)
  --no-4bit              (load in bf16 instead of nf4)
  --out outputs/predictions_test_lora_qwen35.jsonl
"""
from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import pandas as pd
import torch
from peft import PeftModel
from sklearn.metrics import classification_report, f1_score
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForImageTextToText, BitsAndBytesConfig

from src.utils.io import read_jsonl, ensure_dir
from src.prompt.builder import PRIMARY_LABELS, derive_is_abuse


def fold_slur(label: str | None) -> str | None:
    if label == "Slur":
        return "Neutral"
    return label


def load_gold_multilabels(tsv_path: str) -> dict[str, set[str]]:
    """info_id -> set of primary labels from all annotators (Slur folded to Neutral)."""
    df = pd.read_csv(tsv_path, sep="\t", dtype=str, keep_default_na=False)
    out: dict[str, set[str]] = defaultdict(set)
    for _, r in df.iterrows():
        p = r["annotation_Primary"]
        if not p or p in ("NA", ""):
            continue
        if p == "Slur":
            p = "Neutral"
        out[r["info_id"]].add(p)
    return dict(out)


class RunningMetrics:
    """Live accuracy + macro F1 with multi-label any-match credit.

    A prediction is correct if pred ∈ gold_set. Per-class:
      TP[c] = pred == c and c in gold_set
      FP[c] = pred == c and c not in gold_set
      FN[c] = c in gold_set and pred not in gold_set
    """
    def __init__(self, labels: list[str]):
        self.labels = labels
        self.tp = {c: 0 for c in labels}
        self.fp = {c: 0 for c in labels}
        self.fn = {c: 0 for c in labels}
        self.n = 0
        self.hits = 0

    def update(self, gold_set: set[str], pred: str):
        self.n += 1
        if pred in gold_set:
            self.hits += 1
        for c in self.labels:
            if pred == c:
                if c in gold_set:
                    self.tp[c] += 1
                else:
                    self.fp[c] += 1
            else:
                if c in gold_set and pred not in gold_set:
                    self.fn[c] += 1

    def snapshot(self) -> dict[str, float]:
        acc = self.hits / self.n if self.n else 0.0
        f1s = []
        for c in self.labels:
            tp, fp, fn = self.tp[c], self.fp[c], self.fn[c]
            p = tp / (tp + fp) if (tp + fp) else 0.0
            r = tp / (tp + fn) if (tp + fn) else 0.0
            f1s.append(2 * p * r / (p + r) if (p + r) else 0.0)
        macro_f1 = sum(f1s) / len(f1s)
        return {"acc": acc, "macroF1": macro_f1, "n": self.n}


# ---------- output parsing (mirrors src/inference/predict.py) ----------

def parse_json_response(text: str) -> dict:
    """Parse model output as JSON, with fallbacks for truncated JSON.

    Qwen3.5 emits long rationales that often run past max_new_tokens, so the
    closing brace gets cut. We still want to recover `primary` (and any other
    fields the model managed to emit) via regex on the raw text.
    """
    # 1) clean JSON
    try:
        return json.loads(text)
    except Exception:
        pass
    # 2) first complete {...} block
    m = re.search(r"\{[\s\S]*?\}", text)
    if m:
        try:
            return json.loads(m.group(0))
        except Exception:
            pass
    # 3) field-by-field regex fallback (handles truncated JSON)
    out = {}
    m = re.search(r'"primary"\s*:\s*"([^"]+)"', text)
    if m:
        out["primary"] = m.group(1)
    m = re.search(r'"target_group"\s*:\s*(?:"([^"]+)"|null)', text)
    if m and m.group(1):
        out["target_group"] = m.group(1)
    m = re.search(r'"context_needed"\s*:\s*(?:"([^"]+)"|null)', text)
    if m and m.group(1):
        out["context_needed"] = m.group(1)
    return out


def canonicalize_label(label: str | None) -> str:
    if not label:
        return "Neutral"
    l = label.strip().replace(" ", "").lower()
    aliases = {
        "neutral": "Neutral",
        "identitydirectedabuse": "IdentityDirectedAbuse",
        "id-abu": "IdentityDirectedAbuse",
        "affiliationdirectedabuse": "AffiliationDirectedAbuse",
        "aff-abu": "AffiliationDirectedAbuse",
        "persondirectedabuse": "PersonDirectedAbuse",
        "per-abu": "PersonDirectedAbuse",
        "counterspeech": "CounterSpeech",
        "ctr-spch": "CounterSpeech",
        "slur": "Neutral",
    }
    if l in aliases:
        return aliases[l]
    for L in PRIMARY_LABELS:
        if L.lower() == l:
            return L
    return "Neutral"


# ---------- model load ----------

def load_model(base_model: str, adapter_dir: str, use_4bit: bool):
    # Tokenizer from the adapter dir: it carries the exact chat template used at training.
    tokenizer = AutoTokenizer.from_pretrained(adapter_dir, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    kwargs = dict(
        device_map={"": 0},          # bind to the single visible GPU
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
    )
    if use_4bit:
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
        )

    print(f"Loading base model: {base_model}  (4bit={use_4bit})")
    model = AutoModelForImageTextToText.from_pretrained(base_model, **kwargs)

    print(f"Loading LoRA adapter: {adapter_dir}")
    model = PeftModel.from_pretrained(model, adapter_dir)
    model.eval()
    return model, tokenizer


# ---------- generation ----------

@torch.inference_mode()
def generate_batch(model, tokenizer, prompts: list[str], max_new_tokens: int) -> list[str]:
    enc = tokenizer(
        prompts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=4096,
    ).to(model.device)
    out = model.generate(
        **enc,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        pad_token_id=tokenizer.pad_token_id,
    )
    new_tokens = out[:, enc.input_ids.shape[1]:]
    return tokenizer.batch_decode(new_tokens, skip_special_tokens=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-model", default="Qwen/Qwen3.5-9B")
    ap.add_argument("--adapter", default="./outputs/lora")
    ap.add_argument("--split", choices=["dev", "test"], default="test")
    ap.add_argument("--data-dir", default="./data")
    ap.add_argument("--out-dir", default="./outputs")
    ap.add_argument("--out", default=None)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--no-4bit", action="store_true")
    ap.add_argument("--test-tsv", default="./external/cad_naacl2021/data/graph/cad_test.tsv",
                    help="Raw CAD TSV for recovering multi-label gold sets per info_id")
    args = ap.parse_args()

    input_path = Path(args.data_dir) / ("sft_dev.jsonl" if args.split == "dev" else "eval_test.jsonl")
    out_dir = ensure_dir(args.out_dir)
    out_path = Path(args.out) if args.out else (Path(out_dir) / f"predictions_{args.split}_lora_qwen35.jsonl")

    print(f"Loading prompts from {input_path}")
    records = read_jsonl(input_path)
    if args.limit:
        records = records[: args.limit]
    print(f"  {len(records)} prompts")

    print(f"Loading gold multi-label sets from {args.test_tsv}")
    gold_sets_by_id = load_gold_multilabels(args.test_tsv)
    n_multi = sum(1 for s in gold_sets_by_id.values() if len(s) > 1)
    print(f"  {len(gold_sets_by_id)} info_ids, {n_multi} multi-label ({n_multi/max(len(gold_sets_by_id),1):.1%})")

    model, tokenizer = load_model(args.base_model, args.adapter, use_4bit=not args.no_4bit)

    rendered = []
    for r in records:
        messages = [
            {"role": "system", "content": r["system"]},
            {"role": "user",   "content": r["user"]},
        ]
        # Empirically: enable_thinking=False is the only setting where the LoRA produces JSON.
        # The default (thinking enabled) yields base reasoning prose with no JSON.
        # Likely cause: the transformers version used at training time rendered the chat
        # template differently than the current version's default; disabling thinking
        # reproduces the format the LoRA was actually trained against.
        text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False,
        )
        rendered.append(text)

    results = []
    metrics = RunningMetrics(PRIMARY_LABELS)
    # Stream predictions to disk so a crash doesn't lose progress.
    out_fp = open(out_path, "w", encoding="utf-8")

    pbar = tqdm(range(0, len(rendered), args.batch_size))
    for i in pbar:
        batch = rendered[i: i + args.batch_size]
        outputs = generate_batch(model, tokenizer, batch, max_new_tokens=args.max_new_tokens)
        for r, o in zip(records[i: i + args.batch_size], outputs):
            parsed = parse_json_response(o)
            pred_label = canonicalize_label(parsed.get("primary"))
            gold_is_abuse = r.get("gold_is_abuse")
            if gold_is_abuse is None:
                gold_is_abuse = derive_is_abuse(r["gold_primary"])
            # Multi-label gold set (5-class, Slur folded). Fall back to single canonical.
            gold_set = gold_sets_by_id.get(r["id"]) or {fold_slur(r["gold_primary"])}
            metrics.update(gold_set, pred_label)
            row = {
                "id": r["id"],
                "gold_primary": r["gold_primary"],
                "gold_primary_set": sorted(gold_set),
                "pred_primary": pred_label,
                "any_match_correct": pred_label in gold_set,
                "gold_is_abuse": bool(gold_is_abuse),
                "pred_is_abuse": pred_label in {"IdentityDirectedAbuse", "AffiliationDirectedAbuse", "PersonDirectedAbuse"},
                "gold_context_needed": r.get("gold_context_needed"),
                "pred_target_group": parsed.get("target_group"),
                "pred_context_needed": parsed.get("context_needed"),
                "raw_output": o,
            }
            results.append(row)
            out_fp.write(json.dumps(row, ensure_ascii=False) + "\n")
        out_fp.flush()
        snap = metrics.snapshot()
        pbar.set_postfix(acc=f"{snap['acc']:.4f}", macroF1=f"{snap['macroF1']:.4f}", n=snap["n"])

    out_fp.close()
    print(f"Predictions → {out_path}")

    # ===== Final report =====
    y_pred = [r["pred_primary"] for r in results]

    # Single-label canonical (for reference, using the prediction file's gold_primary)
    y_true_canon = [fold_slur(r["gold_primary"]) for r in results]
    print("\n=== 5-class metrics — single-label canonical (reference) ===")
    print(classification_report(y_true_canon, y_pred, labels=PRIMARY_LABELS, zero_division=0))
    print(f"macro F1: {f1_score(y_true_canon, y_pred, labels=PRIMARY_LABELS, average='macro', zero_division=0):.4f}")
    print(f"micro F1: {f1_score(y_true_canon, y_pred, labels=PRIMARY_LABELS, average='micro', zero_division=0):.4f}")

    # Multi-label any-match
    snap = metrics.snapshot()
    print("\n=== 5-class metrics — multi-label any-match ===")
    print(f"  {'label':<28}{'P':>8}{'R':>8}{'F1':>8}{'sup':>8}")
    for c in PRIMARY_LABELS:
        tp, fp, fn = metrics.tp[c], metrics.fp[c], metrics.fn[c]
        p = tp / (tp + fp) if (tp + fp) else 0.0
        r = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * p * r / (p + r) if (p + r) else 0.0
        print(f"  {c:<28}{p:>8.4f}{r:>8.4f}{f1:>8.4f}{tp+fn:>8d}")
    print(f"  accuracy (any-match): {snap['acc']:.4f}")
    print(f"  macro F1 (any-match): {snap['macroF1']:.4f}")


if __name__ == "__main__":
    main()
