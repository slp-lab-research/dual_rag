"""
Build the (prompt, label) JSONL files used for LoRA SFT and evaluation.

For each sample in {train, dev, test} we:
  1. retrieve top-k codebook chunks (cosine over embeddings)
  2. retrieve top-k exemplars from the TRAIN-only index
       - for train rows: exclude SELF via info_id (leave-one-out, prevents leakage)
       - for dev/test rows: no exclusion needed (they aren't in the train pool)
  3. extract conversation neighborhood via hop_retrieve over our prebuilt graphs
  4. format a chat-style prompt + gold JSON answer (only for train/dev)

Outputs:
  <data_dir>/sft_train.jsonl
  <data_dir>/sft_dev.jsonl
  <data_dir>/eval_dev.jsonl    (same content as sft_dev but ordered for evaluation)
  <data_dir>/eval_test.jsonl   (no gold label embedded in `output` field)
"""

from __future__ import annotations

import argparse
from pathlib import Path
from tqdm import tqdm

from src.utils.io import load_config, ensure_dir, write_jsonl
from src.data.load_cad import load_split
from src.retrieval.embedder import Embedder
from src.retrieval.codebook_retriever import CodebookRetriever
from src.retrieval.exemplar_retriever import ExemplarRetriever
from src.retrieval.conversation import ConversationIndex
from src.prompt.builder import build_prompt, format_target_response


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=None)
    parser.add_argument("--splits", nargs="+", default=["train", "dev", "test"])
    parser.add_argument("--limit", type=int, default=None, help="Cap samples per split (for smoke tests)")
    args = parser.parse_args()

    cfg = load_config(args.config)
    data_dir = ensure_dir(cfg["paths"]["data_dir"])

    # Load retrievers / embedder
    print("Loading retrieval indexes…")
    embedder = Embedder(
        model_name=cfg["embedder"]["model"],
        device=cfg["embedder"]["device"],
        normalize=cfg["embedder"]["normalize"],
        max_seq_length=cfg["embedder"].get("max_seq_length"),
        batch_size=cfg["embedder"]["batch_size"],
    )
    k_cb_chk = cfg["retrieval"]["codebook"]["top_k"]
    k_ex_chk = cfg["retrieval"]["exemplar"]["top_k"]
    cb = CodebookRetriever.load(Path(data_dir) / "index" / "codebook", embedder) if k_cb_chk > 0 else None
    ex = ExemplarRetriever.load(Path(data_dir) / "index" / "exemplar", embedder) if k_ex_chk > 0 else None

    print("Loading conversation graphs…")
    conv = ConversationIndex.from_jsonl_paths([
        cfg["paths"]["train_graph_jsonl"],
        cfg["paths"]["dev_graph_jsonl"],
        cfg["paths"]["test_graph_jsonl"],
    ])

    split_path = {
        "train": cfg["paths"]["train_tsv"],
        "dev":   cfg["paths"]["dev_tsv"],
        "test":  cfg["paths"]["test_tsv"],
    }
    out_path_for = {
        "train": Path(data_dir) / "sft_train.jsonl",
        "dev":   Path(data_dir) / "sft_dev.jsonl",
        "test":  Path(data_dir) / "eval_test.jsonl",
    }

    k_cb = cfg["retrieval"]["codebook"]["top_k"]
    k_ex = cfg["retrieval"]["exemplar"]["top_k"]
    max_hops = cfg["retrieval"]["conversation"]["max_hops"]
    incl_sib = cfg["retrieval"]["conversation"]["include_siblings"]
    trunc = cfg["retrieval"]["conversation"]["text_truncate"]
    exclude_self_train = cfg["retrieval"]["exemplar"]["exclude_self"]
    skip_system = bool(cfg.get("prompt", {}).get("skip_system", False))
    if skip_system:
        print("  prompt.skip_system=true → system prompt will be EMPTY in JSONL output")

    for split in args.splits:
        samples = load_split(split_path[split])
        if args.limit:
            samples = samples[: args.limit]
        records = []
        print(f"\n=== {split.upper()} ({len(samples)} samples) ===")
        for s in tqdm(samples):
            exclude = {s.info_id} if (split == "train" and exclude_self_train) else None
            # top_k=0 → ablation: skip retrieval entirely.
            cb_hits = cb.search(s.text or " ", k=k_cb) if (cb is not None and k_cb > 0) else []
            ex_hits = ex.search(s.text or " ", k=k_ex, exclude_ids=exclude) if (ex is not None and k_ex > 0) else []
            neighbors = conv.hop_retrieve(
                s.info_id,
                max_hops=max_hops,
                include_siblings=incl_sib,
                include_root=True,
                text_truncate=trunc,
            )
            bundle = build_prompt(
                target_id=s.info_id,
                target_text=s.text,
                codebook_hits=cb_hits,
                exemplar_hits=ex_hits,
                conv_neighbors=neighbors,
                gold_label=s.primary,
                skip_system=skip_system,
            )
            rec = {
                "id": s.info_id,
                "split": split,
                "subreddit": s.subreddit,
                "thread_id": s.thread_id,
                "system": bundle.system,
                "user": bundle.user,
                "gold_primary": s.primary,
                "gold_target_group": s.target_group,
                "gold_context_needed": s.context_needed,
                "gold_response": format_target_response(
                    label=s.primary,
                    target_group=s.target_group,
                    context_needed=s.context_needed,
                ),
            }
            records.append(rec)
        out = out_path_for[split]
        write_jsonl(records, out)
        print(f"  saved → {out}  ({len(records)} records)")


if __name__ == "__main__":
    main()
