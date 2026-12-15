"""
LoRA SFT for open-source instruction LLMs (Llama 3.1, Qwen 2.5, Mistral) on
the CAD RAG-enriched prompts produced by scripts/02_prepare_data.py.

Loads:
  data/sft_train.jsonl   (training data: prompt + gold JSON response)
  data/sft_dev.jsonl     (dev set for eval_loss / early stopping)

Each record's `system` + `user` is rendered via the tokenizer's chat template,
then concatenated with `gold_response` as the assistant turn. We mask the
prompt tokens out of the loss so only the answer contributes.

Uses 4-bit quantization (bitsandbytes) + LoRA adapters to fit ~7-8B models
into a single 32GB GPU.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    DataCollatorForSeq2Seq,
    Trainer,
    TrainingArguments,
)

from src.utils.io import load_config, ensure_dir, read_jsonl
from src.prompt.builder import PRIMARY_LABELS
from src.inference.predict import (
    parse_json_response, canonicalize_label, generate_batch,
    load_gold_multilabels, fold_slur, RunningMetrics,
)
import math
from collections import Counter


def compute_class_weights(records, labels, scheme="balanced", manual=None):
    """Return {label: weight}. Used to weight per-sample training loss.

    - "balanced": sklearn-style w_c = N / (K * n_c)        ← strongest for rare classes
    - "sqrt":     w_c = sqrt(N / (K * n_c))                ← gentler
    - "manual":   read weights from `manual` dict
    Missing classes get weight 1.0 by convention; classes with 0 examples also 1.0.
    """
    if scheme == "manual":
        return {c: float((manual or {}).get(c, 1.0)) for c in labels}

    counts = Counter(r["gold_primary"] for r in records)
    n_total = sum(counts.get(c, 0) for c in labels)
    k = len(labels)
    out = {}
    for c in labels:
        n_c = counts.get(c, 0)
        if n_c == 0:
            out[c] = 1.0
            continue
        w = n_total / (k * n_c)
        if scheme == "sqrt":
            w = math.sqrt(w)
        out[c] = float(w)
    return out


class WeightedDataCollator(DataCollatorForSeq2Seq):
    """Pass per-token loss_weight_mask through collation, padded to label length."""
    def __call__(self, features, return_tensors=None):
        masks = [list(f.pop("loss_weight_mask")) for f in features]
        batch = super().__call__(features, return_tensors=return_tensors)
        target_len = batch["labels"].shape[1]
        padding_side = self.tokenizer.padding_side  # "right" during training
        padded = []
        for m in masks:
            pad_len = target_len - len(m)
            if pad_len > 0:
                pad = [1.0] * pad_len
                m = (m + pad) if padding_side == "right" else (pad + m)
            elif pad_len < 0:
                m = m[-target_len:] if padding_side == "right" else m[:target_len]
            padded.append(m)
        batch["loss_weight_mask"] = torch.tensor(padded, dtype=torch.float32)
        return batch


class GenerativeTrainer(Trainer):
    """Trainer that also runs actual generation on a dev subset each eval, so
    best-checkpoint selection can use any-match macro F1 instead of eval_loss.

    Also supports per-sample class-weighted loss (via the `loss_weight` field on
    each example) when `use_class_weighted_loss=True`.
    """

    def __init__(self, *args, gen_records=None, gen_gold_sets=None,
                 gen_prompts=None, gen_batch_size=8, gen_max_new_tokens=64,
                 use_class_weighted_loss=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.gen_records = gen_records or []
        self.gen_gold_sets = gen_gold_sets or {}
        self.gen_prompts = gen_prompts or []
        self.gen_batch_size = gen_batch_size
        self.gen_max_new_tokens = gen_max_new_tokens
        self.use_class_weighted_loss = use_class_weighted_loss

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        """Token-level class-weighted CE loss.

        Each token in the label sequence gets its own weight (1.0 by default,
        class_weight at the positions of the `"primary": "<label>"` value tokens).
        If class weighting is disabled or no mask was provided, fall back to the
        default HF behavior.
        """
        weight_mask = inputs.pop("loss_weight_mask", None)
        if not self.use_class_weighted_loss or weight_mask is None:
            return super().compute_loss(model, inputs, return_outputs=return_outputs,
                                        num_items_in_batch=num_items_in_batch)

        labels = inputs["labels"]
        outputs = model(**inputs)
        logits = outputs.logits  # (B, T, V)

        shift_logits = logits[..., :-1, :].contiguous()
        shift_labels = labels[..., 1:].contiguous()
        shift_weights = weight_mask[..., 1:].contiguous().to(shift_logits.device)

        loss_fct = torch.nn.CrossEntropyLoss(reduction="none", ignore_index=-100)
        flat_loss = loss_fct(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1),
        ).view(shift_labels.size())  # (B, T-1)

        active = (shift_labels != -100).float()
        weighted = flat_loss * active * shift_weights
        denom = (active * shift_weights).sum().clamp(min=1e-8)
        loss = weighted.sum() / denom
        return (loss, outputs) if return_outputs else loss

    def evaluate(self, eval_dataset=None, ignore_keys=None, metric_key_prefix="eval"):
        # 1) standard loss-based eval
        metrics = super().evaluate(eval_dataset, ignore_keys, metric_key_prefix)
        if not self.gen_records:
            return metrics

        # 2) real generation on dev subset → any-match metrics
        was_training = self.model.training
        self.model.eval()
        orig_padding = self.processing_class.padding_side
        self.processing_class.padding_side = "left"  # generation needs left padding

        runner = RunningMetrics(PRIMARY_LABELS)
        try:
            for i in range(0, len(self.gen_prompts), self.gen_batch_size):
                batch_prompts = self.gen_prompts[i: i + self.gen_batch_size]
                batch_records = self.gen_records[i: i + self.gen_batch_size]
                outputs = generate_batch(
                    self.model, self.processing_class, batch_prompts,
                    max_new_tokens=self.gen_max_new_tokens,
                )
                for rec, out in zip(batch_records, outputs):
                    parsed = parse_json_response(out)
                    pred = canonicalize_label(parsed.get("primary"))
                    gold_set = self.gen_gold_sets.get(rec["id"]) or {fold_slur(rec["gold_primary"])}
                    runner.update(gold_set, pred)
        finally:
            self.processing_class.padding_side = orig_padding
            if was_training:
                self.model.train()

        snap = runner.snapshot()
        metrics[f"{metric_key_prefix}_any_match_acc"] = snap["acc"]
        metrics[f"{metric_key_prefix}_any_match_macroF1"] = snap["macroF1"]
        self.log(metrics)
        print(f"  [GenEval] n={snap['n']}  any-match acc={snap['acc']:.4f}  macroF1={snap['macroF1']:.4f}")
        return metrics


def find_label_token_positions(answer: str, offsets, label: str) -> list[int]:
    """Return token indices (in the tokenized answer) that overlap the label substring.

    Looks for the structured pattern `"primary": "<label>"`; falls back to a
    standalone `"<label>"` match. Returns [] if not found (mask reverts to all-1).
    """
    needle = f'"primary": "{label}"'
    pos = answer.find(needle)
    if pos >= 0:
        char_start = pos + len('"primary": "')
        char_end = char_start + len(label)
    else:
        pos = answer.find(f'"{label}"')
        if pos < 0:
            return []
        char_start = pos + 1
        char_end = char_start + len(label)

    out = []
    for i, (s, e) in enumerate(offsets):
        if e > char_start and s < char_end:
            out.append(i)
    return out


def render(record: dict, tokenizer, class_weight: float = 1.0) -> dict:
    """Apply chat template; build input_ids + labels + per-token loss_weight_mask.

    The mask is 1.0 everywhere except at the tokens that spell out the label
    value inside the JSON (`"primary": "<label>"`), which get `class_weight`.
    Prompt positions are masked out by `labels == -100` so their weight is moot.
    """
    sys_text = record.get("system") or ""
    messages = []
    if sys_text.strip():
        messages.append({"role": "system", "content": sys_text})
    messages.append({"role": "user", "content": record["user"]})
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    answer = record["gold_response"]

    prompt_ids = tokenizer(prompt, add_special_tokens=False).input_ids

    answer_enc = tokenizer(answer, add_special_tokens=False, return_offsets_mapping=True)
    answer_ids = list(answer_enc["input_ids"])
    answer_offsets = list(answer_enc["offset_mapping"])

    label_positions = set(find_label_token_positions(answer, answer_offsets, record["gold_primary"]))

    # Append EOS as the last answer token (no offset for it; weight = 1.0)
    eos_id = tokenizer.eos_token_id
    answer_ids.append(eos_id)

    answer_weights = [
        class_weight if i in label_positions else 1.0
        for i in range(len(answer_ids))
    ]

    input_ids = prompt_ids + answer_ids
    labels = [-100] * len(prompt_ids) + answer_ids   # mask prompt loss
    loss_weight_mask = [1.0] * len(prompt_ids) + answer_weights
    return {
        "input_ids": input_ids,
        "labels": labels,
        "attention_mask": [1] * len(input_ids),
        "loss_weight_mask": loss_weight_mask,
    }


def truncate_record(rec: dict, max_len: int) -> dict:
    if len(rec["input_ids"]) <= max_len:
        return rec
    # keep tail (where the answer lives)
    keep = max_len
    return {k: v[-keep:] for k, v in rec.items()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=None)
    # Class-weighted loss controls. CLI flags override the YAML.
    parser.add_argument(
        "--class-weighted-loss", dest="cwl", action="store_true", default=None,
        help="Enable class-weighted loss (per-sample, weight by gold_primary).",
    )
    parser.add_argument(
        "--no-class-weighted-loss", dest="cwl", action="store_false",
        help="Disable class-weighted loss (default if neither flag given and YAML unset).",
    )
    parser.add_argument(
        "--cw-scheme", choices=["balanced", "sqrt", "manual"], default=None,
        help="Weight formula. balanced=N/(K*n_c), sqrt=√balanced, manual=read weights from YAML.",
    )
    parser.add_argument(
        "--output-dir", default=None,
        help="Override training.output_dir from config. Use when running multiple jobs in parallel.",
    )
    parser.add_argument(
        "--no-validation", action="store_true",
        help="Skip ALL validation during training (no eval_loss, no gen-eval, no checkpoints). "
             "Only the final model is saved at the end via trainer.save_model().",
    )
    args = parser.parse_args()
    cfg = load_config(args.config)
    if args.output_dir:
        cfg["training"]["output_dir"] = args.output_dir
    cfg["training"]["skip_validation"] = bool(args.no_validation)

    # CLI overrides for class-weighted loss
    cw_section = cfg["training"].setdefault("class_weighted_loss", {}) or {}
    if args.cwl is not None:
        cw_section["enabled"] = args.cwl
    if args.cw_scheme is not None:
        cw_section["scheme"] = args.cw_scheme
    cfg["training"]["class_weighted_loss"] = cw_section

    out_dir = ensure_dir(cfg["training"]["output_dir"])
    log_dir = ensure_dir(cfg["paths"]["log_dir"])

    print(f"Loading model: {cfg['llm']['model']}")
    bnb = BitsAndBytesConfig(
        load_in_4bit=cfg["llm"]["load_in_4bit"],
        bnb_4bit_compute_dtype=getattr(torch, cfg["llm"]["bnb_4bit_compute_dtype"]),
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
    )
    tokenizer = AutoTokenizer.from_pretrained(cfg["llm"]["model"], use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    model = AutoModelForCausalLM.from_pretrained(
        cfg["llm"]["model"],
        quantization_config=bnb,
        device_map="auto",
        torch_dtype=getattr(torch, cfg["llm"]["bnb_4bit_compute_dtype"]),
        attn_implementation="sdpa",
    )
    model.config.use_cache = False
    model.config.pretraining_tp = 1
    model = prepare_model_for_kbit_training(
        model, use_gradient_checkpointing=cfg["training"]["gradient_checkpointing"]
    )

    peft_cfg = LoraConfig(
        r=cfg["lora"]["r"],
        lora_alpha=cfg["lora"]["alpha"],
        lora_dropout=cfg["lora"]["dropout"],
        bias=cfg["lora"]["bias"],
        target_modules=cfg["lora"]["target_modules"],
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, peft_cfg)
    model.print_trainable_parameters()

    print("Loading prompt JSONL data…")
    data_dir = cfg["paths"]["data_dir"]
    train_recs = read_jsonl(Path(data_dir) / "sft_train.jsonl")
    if cfg["training"].get("skip_validation", False):
        dev_recs = []
        print(f"  train: {len(train_recs)}  dev: skipped (--no-validation)")
    else:
        dev_recs = read_jsonl(Path(data_dir) / "sft_dev.jsonl")
        print(f"  train: {len(train_recs)}  dev: {len(dev_recs)}")

    # ===== Class-weighted loss (optional) =====
    cw_cfg = cfg["training"].get("class_weighted_loss", {}) or {}
    use_class_weighted = bool(cw_cfg.get("enabled", False))
    if use_class_weighted:
        class_weights = compute_class_weights(
            train_recs,
            PRIMARY_LABELS,
            scheme=cw_cfg.get("scheme", "balanced"),
            manual=cw_cfg.get("weights"),
        )
        print(f"  Class-weighted loss ENABLED (scheme={cw_cfg.get('scheme', 'balanced')})")
        for c in PRIMARY_LABELS:
            n_c = sum(1 for r in train_recs if r["gold_primary"] == c)
            print(f"    {c:<26} n={n_c:>6}  weight={class_weights[c]:.4f}")
    else:
        class_weights = {c: 1.0 for c in PRIMARY_LABELS}
        print("  Class-weighted loss: disabled (all weights = 1.0)")

    max_len = cfg["llm"]["max_seq_len"]
    def encode(batch):
        w = class_weights.get(batch["gold_primary"], 1.0)
        out = render(batch, tokenizer, class_weight=w)
        return truncate_record(out, max_len)

    train_ds = Dataset.from_list(train_recs).map(encode, remove_columns=Dataset.from_list(train_recs).column_names)
    if dev_recs:
        dev_ds = Dataset.from_list(dev_recs).map(encode, remove_columns=Dataset.from_list(dev_recs).column_names)
    else:
        dev_ds = None

    # ===== Generation-based eval (any-match macro F1) =====
    # Use the stratified thread-aware subset produced by scripts/05_build_gen_eval_subset.py.
    skip_validation = bool(cfg["training"].get("skip_validation", False))
    gen_records, gen_prompts, gen_gold_sets = [], [], {}
    gen_eval_cfg = cfg["training"].get("gen_eval", {})
    gen_batch_size = gen_eval_cfg.get("batch_size", 8)
    gen_max_new = gen_eval_cfg.get("max_new_tokens", cfg["inference"]["max_new_tokens"])

    if skip_validation:
        print("  Validation DISABLED (--no-validation): skipping gen-eval subset load.")
    else:
        gen_subset_path = Path(gen_eval_cfg.get(
            "subset_file", str(Path(data_dir) / "sft_dev_gen_eval.jsonl")
        ))
        if not gen_subset_path.exists():
            raise FileNotFoundError(
                f"Generation-eval subset not found: {gen_subset_path}\n"
                f"  Build it first: python3 scripts/05_build_gen_eval_subset.py"
            )
        gen_records = read_jsonl(gen_subset_path)
        print(f"  GenEval subset: {len(gen_records)} records from {gen_subset_path} "
              f"(batch={gen_batch_size}, max_new={gen_max_new})")

        for r in gen_records:
            sys_text = r.get("system") or ""
            messages = []
            if sys_text.strip():
                messages.append({"role": "system", "content": sys_text})
            messages.append({"role": "user", "content": r["user"]})
            gen_prompts.append(
                tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            )
        dev_tsv = cfg["paths"]["dev_tsv"]
        print(f"  Loading dev multi-label gold from {dev_tsv}")
        gen_gold_sets = load_gold_multilabels(dev_tsv)

    collator = WeightedDataCollator(
        tokenizer=tokenizer, label_pad_token_id=-100, padding=True,
    )

    targs_kwargs = dict(
        output_dir=out_dir,
        num_train_epochs=cfg["training"]["num_epochs"],
        per_device_train_batch_size=cfg["training"]["per_device_batch_size"],
        per_device_eval_batch_size=cfg["training"]["per_device_batch_size"],
        gradient_accumulation_steps=cfg["training"]["grad_accum"],
        learning_rate=cfg["training"]["learning_rate"],
        warmup_ratio=cfg["training"]["warmup_ratio"],
        weight_decay=cfg["training"]["weight_decay"],
        bf16=cfg["training"]["bf16"],
        logging_steps=cfg["training"]["logging_steps"],
        max_grad_norm=cfg["training"]["max_grad_norm"],
        gradient_checkpointing=cfg["training"]["gradient_checkpointing"],
        gradient_checkpointing_kwargs={"use_reentrant": False},
        report_to="none",
        logging_dir=str(log_dir),
        seed=cfg["training"]["seed"],
        remove_unused_columns=False,
    )
    if skip_validation:
        targs_kwargs.update(
            eval_strategy="no",
            save_strategy="no",
            load_best_model_at_end=False,
        )
    else:
        targs_kwargs.update(
            eval_strategy="steps",
            eval_steps=cfg["training"]["eval_steps"],
            save_strategy="steps",
            save_steps=cfg["training"]["save_steps"],
            save_total_limit=cfg["training"]["save_total_limit"],
            load_best_model_at_end=True,
            metric_for_best_model="any_match_macroF1",
            greater_is_better=True,
        )
    targs = TrainingArguments(**targs_kwargs)

    trainer = GenerativeTrainer(
        model=model,
        args=targs,
        train_dataset=train_ds,
        eval_dataset=None if skip_validation else dev_ds,
        data_collator=collator,
        processing_class=tokenizer,
        gen_records=gen_records,
        gen_gold_sets=gen_gold_sets,
        gen_prompts=gen_prompts,
        gen_batch_size=gen_batch_size,
        gen_max_new_tokens=gen_max_new,
        use_class_weighted_loss=use_class_weighted,
    )

    print("Starting training…")
    trainer.train()
    trainer.save_model(out_dir)
    tokenizer.save_pretrained(out_dir)
    print(f"Model saved to {out_dir}")


if __name__ == "__main__":
    main()
