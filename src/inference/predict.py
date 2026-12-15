"""
Inference & evaluation pipeline.

Runs the trained LoRA model over a prompt JSONL (sft_dev.jsonl or eval_test.jsonl),
parses the JSON response, and computes per-label F1 plus a context-needed breakdown
(CurrentContent vs PreviousContent — the unique angle of CAD).
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd
import torch
from peft import PeftModel
from sklearn.metrics import classification_report, f1_score
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from src.utils.io import load_config, read_jsonl, ensure_dir
from src.prompt.builder import PRIMARY_LABELS, ABUSE_POSITIVE_LABELS, derive_is_abuse


# ---------- multi-label any-match helpers ----------

def fold_slur(label):
    """CAD convention: Slur-only posts collapse to Neutral (5-class)."""
    return "Neutral" if label == "Slur" else label


def load_gold_multilabels(tsv_path: str) -> dict[str, set[str]]:
    """info_id -> set of primary labels from all annotators (Slur folded to Neutral)."""
    df = pd.read_csv(tsv_path, sep="\t", dtype=str, keep_default_na=False)
    out: dict[str, set[str]] = defaultdict(set)
    for _, r in df.iterrows():
        p = r["annotation_Primary"]
        if not p or p in ("NA", ""):
            continue
        out[r["info_id"]].add(fold_slur(p))
    return dict(out)


class RunningMetrics:
    """Live any-match accuracy + per-class macro F1."""
    def __init__(self, labels):
        self.labels = labels
        self.tp = {c: 0 for c in labels}
        self.fp = {c: 0 for c in labels}
        self.fn = {c: 0 for c in labels}
        self.n = 0
        self.hits = 0

    def update(self, gold_set, pred):
        self.n += 1
        if pred in gold_set:
            self.hits += 1
        for c in self.labels:
            if pred == c:
                if c in gold_set:
                    self.tp[c] += 1
                else:
                    self.fp[c] += 1
            elif c in gold_set and pred not in gold_set:
                self.fn[c] += 1

    def snapshot(self):
        acc = self.hits / self.n if self.n else 0.0
        f1s = []
        for c in self.labels:
            tp, fp, fn = self.tp[c], self.fp[c], self.fn[c]
            p = tp / (tp + fp) if (tp + fp) else 0.0
            r = tp / (tp + fn) if (tp + fn) else 0.0
            f1s.append(2 * p * r / (p + r) if (p + r) else 0.0)
        return {"acc": acc, "macroF1": sum(f1s) / len(f1s), "n": self.n}


def parse_json_response(text: str) -> dict:
    """Extract the first JSON object from the model output. Robust to extra prose."""
    # try whole text first
    try:
        return json.loads(text)
    except Exception:
        pass
    m = re.search(r"\{[\s\S]*?\}", text)
    if m:
        try:
            return json.loads(m.group(0))
        except Exception:
            pass
    return {}


def canonicalize_label(label: str | None) -> str:
    if not label:
        return "Neutral"
    # Strip whitespace, accept variations
    l = label.strip().replace(" ", "")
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
        "slur": "Neutral",   # 5-class: Slur outputs collapse to Neutral
    }
    canon = aliases.get(l.lower())
    if canon:
        return canon
    for L in PRIMARY_LABELS:
        if L.lower() == l.lower():
            return L
    return "Neutral"


def canonicalize_is_abuse(value, fallback_primary: str) -> bool:
    """Parse `is_abuse` from model output. Accepts bool, "true"/"false", 1/0.
    Falls back to deriving from `fallback_primary` if missing/invalid.
    """
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        v = value.strip().lower()
        if v in ("true", "yes", "1", "abuse"):
            return True
        if v in ("false", "no", "0", "not_abuse", "not-abuse", "neutral"):
            return False
    # fallback: derive from primary
    return derive_is_abuse(fallback_primary)


def load_model(cfg, adapter_dir: str | None):
    bnb = BitsAndBytesConfig(
        load_in_4bit=cfg["llm"]["load_in_4bit"],
        bnb_4bit_compute_dtype=getattr(torch, cfg["llm"]["bnb_4bit_compute_dtype"]),
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
    )
    tokenizer = AutoTokenizer.from_pretrained(cfg["llm"]["model"], use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"  # for batched generation
    model = AutoModelForCausalLM.from_pretrained(
        cfg["llm"]["model"],
        quantization_config=bnb,
        device_map="auto",
        torch_dtype=getattr(torch, cfg["llm"]["bnb_4bit_compute_dtype"]),
        attn_implementation="sdpa",
    )
    if adapter_dir:
        print(f"Loading LoRA adapter: {adapter_dir}")
        model = PeftModel.from_pretrained(model, adapter_dir)
    model.eval()
    return model, tokenizer


@torch.inference_mode()
def generate_batch(model, tokenizer, prompts: list[str], max_new_tokens: int) -> list[str]:
    enc = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True, max_length=4096).to(model.device)
    out = model.generate(
        **enc,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        temperature=1.0,
        pad_token_id=tokenizer.pad_token_id,
    )
    new_tokens = out[:, enc.input_ids.shape[1]:]
    return tokenizer.batch_decode(new_tokens, skip_special_tokens=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=None)
    parser.add_argument("--split", choices=["dev", "test"], required=True)
    parser.add_argument("--adapter", default=None,
                        help="Path to LoRA adapter; omit for zero-shot baseline")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--out", default=None, help="Override predictions output path")
    args = parser.parse_args()

    cfg = load_config(args.config)
    data_dir = cfg["paths"]["data_dir"]
    input_path = Path(data_dir) / ("sft_dev.jsonl" if args.split == "dev" else "eval_test.jsonl")
    out_dir = ensure_dir(cfg["paths"]["out_dir"])
    tag = "lora" if args.adapter else "zeroshot"
    out_path = Path(args.out) if args.out else (out_dir / f"predictions_{args.split}_{tag}.jsonl")

    print(f"Loading prompts from {input_path}")
    records = read_jsonl(input_path)
    if args.limit:
        records = records[: args.limit]
    print(f"  {len(records)} prompts")

    # Multi-label gold sets recovered from the raw CAD TSV (one row per annotator).
    tsv_path = cfg["paths"]["test_tsv"] if args.split == "test" else cfg["paths"]["dev_tsv"]
    print(f"Loading multi-label gold from {tsv_path}")
    gold_sets_by_id = load_gold_multilabels(tsv_path)
    n_multi = sum(1 for s in gold_sets_by_id.values() if len(s) > 1)
    print(f"  {len(gold_sets_by_id)} info_ids, {n_multi} multi-label ({n_multi/max(len(gold_sets_by_id),1):.1%})")

    print("Loading model…")
    model, tokenizer = load_model(cfg, args.adapter)

    # Render chat prompts
    rendered = []
    for r in records:
        sys_text = r.get("system") or ""
        messages = []
        if sys_text.strip():
            messages.append({"role": "system", "content": sys_text})
        messages.append({"role": "user", "content": r["user"]})
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        rendered.append(text)

    # Generate in batches
    max_new = cfg["inference"]["max_new_tokens"]
    results = []
    metrics = RunningMetrics(PRIMARY_LABELS)
    pbar = tqdm(range(0, len(rendered), args.batch_size))
    for i in pbar:
        batch = rendered[i: i + args.batch_size]
        outputs = generate_batch(model, tokenizer, batch, max_new_tokens=max_new)
        for r, o in zip(records[i: i + args.batch_size], outputs):
            parsed = parse_json_response(o)
            pred_label = canonicalize_label(parsed.get("primary"))
            # gold binary: prefer pre-computed field (new prepare_data), else derive
            gold_is_abuse = r.get("gold_is_abuse")
            if gold_is_abuse is None:
                gold_is_abuse = derive_is_abuse(r["gold_primary"])
            # pred binary: prefer model-output field, else derive from predicted primary
            pred_is_abuse = canonicalize_is_abuse(parsed.get("is_abuse"), pred_label)
            # Multi-label gold set (5-class). Fall back to single canonical if id missing.
            gold_set = gold_sets_by_id.get(r["id"]) or {fold_slur(r["gold_primary"])}
            metrics.update(gold_set, pred_label)
            results.append({
                "id": r["id"],
                "gold_primary": r["gold_primary"],
                "gold_primary_set": sorted(gold_set),
                "pred_primary": pred_label,
                "any_match_correct": pred_label in gold_set,
                "gold_is_abuse": bool(gold_is_abuse),
                "pred_is_abuse": bool(pred_is_abuse),
                "gold_context_needed": r.get("gold_context_needed"),
                "pred_target_group": parsed.get("target_group"),
                "pred_context_needed": parsed.get("context_needed"),
                "raw_output": o,
            })
        snap = metrics.snapshot()
        pbar.set_postfix(acc=f"{snap['acc']:.4f}", macroF1=f"{snap['macroF1']:.4f}", n=snap["n"])

    # save predictions
    with open(out_path, "w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"Predictions → {out_path}")

    # ====== 5-class single-label metrics (canonical gold) ======
    y_true = [r["gold_primary"] for r in results]
    y_pred = [r["pred_primary"] for r in results]
    print("\n=== 5-class metrics — single-label (canonical gold) ===")
    print(classification_report(y_true, y_pred, labels=PRIMARY_LABELS, zero_division=0))
    print(f"macro F1: {f1_score(y_true, y_pred, labels=PRIMARY_LABELS, average='macro', zero_division=0):.4f}")
    print(f"micro F1: {f1_score(y_true, y_pred, labels=PRIMARY_LABELS, average='micro', zero_division=0):.4f}")

    # ====== 5-class multi-label any-match metrics ======
    # A prediction is correct if it matches ANY label in the gold set for that info_id.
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

    # ====== Binary metrics (abuse vs not-abuse) ======
    y_true_bin = [r["gold_is_abuse"] for r in results]
    y_pred_bin = [r["pred_is_abuse"] for r in results]
    print("\n=== Binary metrics (abuse vs not-abuse) ===")
    bin_labels = [False, True]
    bin_names = ["not_abuse", "abuse"]
    print(classification_report(
        y_true_bin, y_pred_bin,
        labels=bin_labels, target_names=bin_names, zero_division=0,
    ))
    n_pos = sum(y_true_bin)
    print(f"  positives (abuse) in gold:  {n_pos}/{len(y_true_bin)}  ({n_pos/max(len(y_true_bin),1):.1%})")
    print(f"  macro F1: {f1_score(y_true_bin, y_pred_bin, average='macro', zero_division=0):.4f}")
    print(f"  binary F1 (positive=abuse): {f1_score(y_true_bin, y_pred_bin, pos_label=True, zero_division=0):.4f}")

    # Agreement check: how often does pred_is_abuse match what we'd derive from pred_primary
    # (useful to see if the model is internally consistent when it outputs is_abuse separately)
    derived = [derive_is_abuse(r["pred_primary"]) for r in results]
    agree = sum(1 for a, b in zip(y_pred_bin, derived) if a == b)
    print(f"  pred_is_abuse vs derived(pred_primary) agreement: {agree}/{len(results)} "
          f"({agree/max(len(results),1):.1%})")

    # ====== Context-needed breakdown ======
    print("\n=== Context-needed breakdown (6-class macro F1) ===")
    for ctx in ("CurrentContent", "PreviousContent"):
        sub = [(r["gold_primary"], r["pred_primary"]) for r in results if r.get("gold_context_needed") == ctx]
        if not sub:
            continue
        yt, yp = zip(*sub)
        macro = f1_score(yt, yp, labels=PRIMARY_LABELS, average="macro", zero_division=0)
        print(f"  {ctx:<16}  n={len(sub):>5}  macro F1 = {macro:.4f}")

    print("\n=== Context-needed breakdown (binary F1) ===")
    for ctx in ("CurrentContent", "PreviousContent"):
        sub = [(r["gold_is_abuse"], r["pred_is_abuse"]) for r in results if r.get("gold_context_needed") == ctx]
        if not sub:
            continue
        yt, yp = zip(*sub)
        f1 = f1_score(yt, yp, pos_label=True, zero_division=0)
        print(f"  {ctx:<16}  n={len(sub):>5}  binary F1 = {f1:.4f}")


if __name__ == "__main__":
    main()
