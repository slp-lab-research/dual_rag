"""
Build BINARY (abuse vs not-abuse) RAG-enriched prompt JSONLs.

This script is *parallel* to scripts/02_prepare_data.py (6-class).
It writes to a SEPARATE directory (configs/binary.yaml: paths.data_dir →
./data/binary) so the 6-class pipeline is untouched.

Label mapping (CAD convention):
    abuse=True  if primary ∈ {ID-ABU, AFF-ABU, PER-ABU}
    abuse=False otherwise (Neutral, CounterSpeech, Slur-only → Neutral)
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
from src.prompt.binary_builder import (
    ABUSE_POSITIVE_LABELS,
    build_prompt,
    derive_is_abuse,
    format_target_response,
)


def collapse_slur_only(primary: str, annotations: list[dict]) -> str:
    primaries = {a.get("primary") for a in annotations if a.get("primary")}
    if primaries == {"Slur"}:
        return "Neutral"
    return primary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/binary.yaml",
                        help="Default points to configs/binary.yaml — binary-specific paths.")
    parser.add_argument("--splits", nargs="+", default=["train", "dev", "test"])
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    data_dir = ensure_dir(cfg["paths"]["data_dir"])

    # Retrieval indexes are shared with the 6-class pipeline (cosine over text is task-agnostic).
    # We read them from the location the 6-class config built them in.
    index_dir = Path(cfg["paths"].get("index_dir", "./data/index"))

    print("Loading retrieval indexes…")
    embedder = Embedder(
        model_name=cfg["embedder"]["model"],
        device=cfg["embedder"]["device"],
        normalize=cfg["embedder"]["normalize"],
        max_seq_length=cfg["embedder"].get("max_seq_length"),
        batch_size=cfg["embedder"]["batch_size"],
    )
    cb = CodebookRetriever.load(index_dir / "codebook", embedder)
    ex = ExemplarRetriever.load(index_dir / "exemplar", embedder)

    print("Loading conversation graphs…")
    conv = ConversationIndex.from_jsonl_paths([
        cfg["paths"]["train_graph_jsonl"],
        cfg["paths"]["dev_graph_jsonl"],
        cfg["paths"]["test_graph_jsonl"],
    ])

    split_tsv = {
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

    for split in args.splits:
        samples = load_split(split_tsv[split])
        if args.limit:
            samples = samples[: args.limit]
        records = []
        print(f"\n=== BINARY {split.upper()} ({len(samples)} samples) ===")
        for s in tqdm(samples):
            # Apply CAD's Slur-only → Neutral collapse before deriving binary label
            primary_for_binary = collapse_slur_only(s.primary, s.annotations)
            is_abuse = derive_is_abuse(primary_for_binary)

            exclude = {s.info_id} if (split == "train" and exclude_self_train) else None
            cb_hits = cb.search(s.text or " ", k=k_cb)
            ex_hits = ex.search(s.text or " ", k=k_ex, exclude_ids=exclude)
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
                gold_label=is_abuse,
            )
            records.append({
                "id": s.info_id,
                "split": split,
                "task": "binary",
                "subreddit": s.subreddit,
                "thread_id": s.thread_id,
                "system": bundle.system,
                "user": bundle.user,
                "gold_is_abuse": is_abuse,
                "gold_primary_source": s.primary,    # for audit/diagnosis only
                "gold_target_group": s.target_group,
                "gold_context_needed": s.context_needed,
                "gold_response": format_target_response(
                    is_abuse=is_abuse,
                    target_group=s.target_group,
                    context_needed=s.context_needed,
                ),
            })
        out = out_path_for[split]
        write_jsonl(records, out)
        print(f"  saved → {out}  ({len(records)} records)")


if __name__ == "__main__":
    main()
