"""Build a stratified dev subset for generation-based eval during training.

Constraints:
  - Pick whole threads (no splitting a thread across in/out of the subset).
  - Match the dev label distribution as closely as possible at the target size.

Greedy algorithm:
  Compute target count per label = round(target_size * p_label).
  Repeatedly pick the unselected thread that maximizes:
      sum_c min(thread[c], max(0, target[c] - current[c]))   # how much it fills deficits
      - α * sum_c max(0, current[c] + thread[c] - target[c]) # mild overflow penalty
  Stop when every label is at or above target, or every remaining thread would
  push us strictly further from the target.

Reads:  data/sft_dev.jsonl
Writes: data/sft_dev_gen_eval.jsonl  (subset, one record per line, same schema)
        data/sft_dev_gen_eval.summary.txt  (label/thread counts for inspection)
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from src.prompt.builder import PRIMARY_LABELS


def thread_key(rec: dict):
    # subreddit + thread_id uniquely identifies a thread across subreddits.
    return (rec["subreddit"], rec["thread_id"])


def stratified_thread_subset(
    records: list[dict],
    target_size: int,
    overflow_penalty: float = 0.3,
) -> list[dict]:
    by_thread = defaultdict(list)
    for r in records:
        by_thread[thread_key(r)].append(r)

    # Target label counts proportional to full dev distribution
    n_total = len(records)
    label_total = Counter(r["gold_primary"] for r in records)
    target = {c: round(target_size * label_total.get(c, 0) / n_total) for c in PRIMARY_LABELS}
    # Ensure rare labels aren't dropped to 0 if any exist in dev
    for c in PRIMARY_LABELS:
        if label_total.get(c, 0) > 0 and target[c] == 0:
            target[c] = 1

    # Per-thread label counts
    thread_counts = {tid: Counter(r["gold_primary"] for r in recs) for tid, recs in by_thread.items()}

    selected_threads: list = []
    current = Counter()

    def score(tid):
        tc = thread_counts[tid]
        filled = 0
        overflow = 0
        for c in PRIMARY_LABELS:
            cnt = tc.get(c, 0)
            deficit = max(0, target[c] - current.get(c, 0))
            filled += min(cnt, deficit)
            overflow += max(0, current.get(c, 0) + cnt - target[c])
        return filled - overflow_penalty * overflow

    remaining = set(by_thread.keys())
    while remaining:
        # If every label is at or above target, stop
        if all(current.get(c, 0) >= target[c] for c in PRIMARY_LABELS):
            break

        best_tid = max(remaining, key=score)
        best_score = score(best_tid)
        # If best move only hurts (negative score), stop — no productive pick left
        if best_score <= 0:
            break

        selected_threads.append(best_tid)
        remaining.remove(best_tid)
        for c, cnt in thread_counts[best_tid].items():
            current[c] += cnt

    # Flatten selected records, preserving original thread/record order
    selected_recs = []
    for tid in selected_threads:
        selected_recs.extend(by_thread[tid])

    return selected_recs, target, dict(current), selected_threads


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_file", default="./data/sft_dev.jsonl")
    ap.add_argument("--out_file", default="./data/sft_dev_gen_eval.jsonl")
    ap.add_argument("--target_size", type=int, default=500)
    ap.add_argument("--overflow_penalty", type=float, default=0.3)
    args = ap.parse_args()

    in_path = Path(args.in_file)
    out_path = Path(args.out_file)

    with in_path.open() as f:
        records = [json.loads(l) for l in f]
    print(f"Loaded {len(records)} dev records from {in_path}")

    subset, target, current, threads = stratified_thread_subset(
        records, args.target_size, args.overflow_penalty,
    )

    with out_path.open("w", encoding="utf-8") as f:
        for r in subset:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"\nWrote {len(subset)} records ({len(threads)} threads) → {out_path}")

    # Summary
    lines = []
    lines.append(f"Source:  {in_path}  ({len(records)} records)")
    lines.append(f"Target size: {args.target_size}")
    lines.append(f"Selected:  {len(subset)} records, {len(threads)} threads")
    lines.append("")
    lines.append(f"{'label':<26}{'dev_total':>10}{'dev_p':>9}{'target':>9}{'selected':>10}{'sel_p':>9}")
    for c in PRIMARY_LABELS:
        dev_n = sum(1 for r in records if r["gold_primary"] == c)
        sel_n = sum(1 for r in subset if r["gold_primary"] == c)
        lines.append(
            f"{c:<26}{dev_n:>10}{dev_n/len(records):>9.2%}{target[c]:>9}{sel_n:>10}"
            f"{sel_n/max(len(subset),1):>9.2%}"
        )
    lines.append("")
    lines.append("Selected thread keys (first 10):")
    for t in threads[:10]:
        lines.append(f"  {t}")

    report = "\n".join(lines)
    print("\n" + report)
    Path(str(out_path) + ".summary.txt").write_text(report, encoding="utf-8")


if __name__ == "__main__":
    main()
