"""
Inference + evaluation for the BINARY (abuse vs not-abuse) pipeline.

Reads binary-prep JSONL (data/binary/{sft_dev,eval_test}.jsonl), generates with the
trained LoRA adapter, parses `is_abuse` from each JSON output, and computes:
  - binary precision/recall/F1 (positive class = abuse)
  - macro F1 over {not_abuse, abuse}
  - PreviousContent vs CurrentContent breakdown for the abusive subset
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import torch
from peft import PeftModel
from sklearn.metrics import classification_report, f1_score
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from src.utils.io import load_config, read_jsonl, ensure_dir


def parse_json_response(text: str) -> dict:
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


def parse_is_abuse(parsed: dict, raw_text: str) -> bool:
    v = parsed.get("is_abuse")
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)):
        return bool(v)
    if isinstance(v, str):
        v = v.strip().lower()
        if v in ("true", "yes", "1", "abuse"):
            return True
        if v in ("false", "no", "0", "not_abuse", "not-abuse", "neutral"):
            return False
    # last-resort heuristic from raw text
    lowered = (raw_text or "").lower()
    if "is_abuse" in lowered:
        if re.search(r'"is_abuse"\s*:\s*true', lowered):
            return True
        if re.search(r'"is_abuse"\s*:\s*false', lowered):
            return False
    # default to not_abuse on parse failure (less harmful than false positives)
    return False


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
    tokenizer.padding_side = "left"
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
def generate_batch(model, tokenizer, prompts, max_new_tokens):
    enc = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True, max_length=4096).to(model.device)
    out = model.generate(
        **enc,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        pad_token_id=tokenizer.pad_token_id,
    )
    new_tokens = out[:, enc.input_ids.shape[1]:]
    return tokenizer.batch_decode(new_tokens, skip_special_tokens=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/binary.yaml")
    parser.add_argument("--split", choices=["dev", "test"], required=True)
    parser.add_argument("--adapter", default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    data_dir = cfg["paths"]["data_dir"]
    input_path = Path(data_dir) / ("sft_dev.jsonl" if args.split == "dev" else "eval_test.jsonl")
    out_dir = ensure_dir(cfg["paths"]["out_dir"])
    tag = "lora" if args.adapter else "zeroshot"
    out_path = Path(args.out) if args.out else (out_dir / f"predictions_binary_{args.split}_{tag}.jsonl")

    print(f"Loading prompts from {input_path}")
    records = read_jsonl(input_path)
    if args.limit:
        records = records[: args.limit]
    print(f"  {len(records)} prompts")

    model, tokenizer = load_model(cfg, args.adapter)

    rendered = []
    for r in records:
        messages = [
            {"role": "system", "content": r["system"]},
            {"role": "user", "content": r["user"]},
        ]
        rendered.append(tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True))

    max_new = cfg["inference"]["max_new_tokens"]
    results = []
    for i in tqdm(range(0, len(rendered), args.batch_size)):
        batch = rendered[i: i + args.batch_size]
        outputs = generate_batch(model, tokenizer, batch, max_new_tokens=max_new)
        for r, o in zip(records[i: i + args.batch_size], outputs):
            parsed = parse_json_response(o)
            pred = parse_is_abuse(parsed, o)
            results.append({
                "id": r["id"],
                "gold_is_abuse": bool(r.get("gold_is_abuse", False)),
                "pred_is_abuse": bool(pred),
                "gold_context_needed": r.get("gold_context_needed"),
                "pred_target_group": parsed.get("target_group"),
                "pred_context_needed": parsed.get("context_needed"),
                "raw_output": o,
            })

    with open(out_path, "w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"Predictions → {out_path}")

    y_true = [r["gold_is_abuse"] for r in results]
    y_pred = [r["pred_is_abuse"] for r in results]
    print("\n=== Binary metrics (abuse vs not-abuse) ===")
    print(classification_report(
        y_true, y_pred,
        labels=[False, True], target_names=["not_abuse", "abuse"],
        zero_division=0,
    ))
    print(f"  macro F1:                {f1_score(y_true, y_pred, average='macro', zero_division=0):.4f}")
    print(f"  binary F1 (pos=abuse):   {f1_score(y_true, y_pred, pos_label=True, zero_division=0):.4f}")
    n_pos = sum(y_true)
    print(f"  gold positive ratio:     {n_pos}/{len(y_true)}  ({n_pos/max(len(y_true),1):.1%})")

    print("\n=== Context-needed breakdown (binary F1) ===")
    for ctx in ("CurrentContent", "PreviousContent"):
        sub = [(r["gold_is_abuse"], r["pred_is_abuse"]) for r in results if r.get("gold_context_needed") == ctx]
        if not sub:
            continue
        yt, yp = zip(*sub)
        print(f"  {ctx:<16}  n={len(sub):>5}  binary F1 = {f1_score(yt, yp, pos_label=True, zero_division=0):.4f}")


if __name__ == "__main__":
    main()
