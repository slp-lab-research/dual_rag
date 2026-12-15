"""Re-evaluate predictions with multi-label tolerance.

For each test info_id, recover the FULL set of primary labels assigned by CAD
annotators (multiple rows per info_id in cad_test.tsv = multi-label). A
prediction is counted CORRECT if it matches ANY one of the gold labels in
that set. Per-class metrics use one-vs-rest with the same any-match rule.

Outputs:
  - any-match accuracy (overall)
  - per-class precision/recall/F1 under the any-match rule
  - macro / micro F1
  - abuse-binary metrics under any-match
  - comparison vs. the canonical single-label numbers stored in the
    prediction file (gold_primary).
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd
from sklearn.metrics import classification_report, f1_score

from src.data.load_cad import PRIMARY_LABELS, ABUSE_POSITIVE_LABELS


def fold_slur(label: str | None) -> str | None:
    """CAD convention: Slur-only posts collapse to Neutral (5-class setup)."""
    if label == "Slur":
        return "Neutral"
    return label


def load_gold_multilabels(tsv_path: str) -> dict[str, set[str]]:
    """info_id -> set of primary labels from all annotators.

    Slur is folded into Neutral to match the CAD convention used everywhere
    else in this repo. Empty / NA primaries are skipped.
    """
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


def per_class_anymatch(
    gold_sets: list[set[str]],
    preds: list[str],
    labels: list[str],
) -> dict[str, dict[str, float]]:
    """One-vs-rest with any-match credit.

    For class c:
      TP = pred == c and c in gold_set
      FP = pred == c and c not in gold_set
      FN = pred != c and gold_set == {c}                (strict miss)
           +  pred != c and c in gold_set and pred not in gold_set
           (the model failed to pick any acceptable label that included c)
    We define FN as: c in gold_set and pred not in gold_set.
    This gives the per-class recall the natural reading:
        of all items where annotators allowed c, how often did the model
        pick something the annotators allowed?
    """
    rows = {}
    for c in labels:
        tp = fp = fn = 0
        for gs, p in zip(gold_sets, preds):
            if p == c:
                if c in gs:
                    tp += 1
                else:
                    fp += 1
            else:
                if c in gs and p not in gs:
                    fn += 1
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        rows[c] = {"precision": prec, "recall": rec, "f1": f1, "support_any": tp + fn}
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test_tsv", default="./external/cad_naacl2021/data/graph/cad_test.tsv")
    ap.add_argument("--pred_files", nargs="+", default=[
        "./outputs/predictions_test_lora.jsonl",
        "./outputs/predictions_test_zeroshot.jsonl",
    ])
    args = ap.parse_args()

    gold_sets_by_id = load_gold_multilabels(args.test_tsv)

    print(f"\n=== 5-class label space (Slur folded → Neutral) ===")
    print("  " + ", ".join(PRIMARY_LABELS))

    # Stats on multi-label-ness
    ml_counts = Counter(len(s) for s in gold_sets_by_id.values())
    print(f"\n=== Gold multi-label distribution over {len(gold_sets_by_id)} info_ids ===")
    for k in sorted(ml_counts):
        print(f"  {k} label(s): {ml_counts[k]}")
    n_multi = sum(v for k, v in ml_counts.items() if k > 1)
    print(f"  → {n_multi} info_ids ({n_multi/len(gold_sets_by_id):.1%}) have >1 gold primary")

    for path in args.pred_files:
        p = Path(path)
        if not p.exists():
            print(f"\n[skip] {p} not found")
            continue
        print("\n" + "=" * 78)
        print(f"FILE: {p}")
        print("=" * 78)

        records = [json.loads(l) for l in p.open()]
        # join gold-set
        rows = []
        missing = 0
        for r in records:
            gs = gold_sets_by_id.get(r["id"])
            if gs is None:
                missing += 1
                continue
            rows.append({
                "id": r["id"],
                "gold_set": gs,  # already Slur→Neutral folded in load_gold_multilabels
                "gold_primary_canonical": fold_slur(r["gold_primary"]),  # fold for 5-class
                "pred": fold_slur(r["pred_primary"]),                     # fold for 5-class
            })
        if missing:
            print(f"[warn] {missing} prediction ids had no row in test TSV")

        n = len(rows)
        gold_sets = [r["gold_set"] for r in rows]
        preds = [r["pred"] for r in rows]
        canon = [r["gold_primary_canonical"] for r in rows]

        # any-match accuracy
        hits = sum(1 for gs, p in zip(gold_sets, preds) if p in gs)
        single_hits = sum(1 for g, p in zip(canon, preds) if g == p)
        print(f"\n--- Overall accuracy ---")
        print(f"  single-label (canonical gold):  {single_hits}/{n} = {single_hits/n:.4f}")
        print(f"  multi-label (any-match):        {hits}/{n} = {hits/n:.4f}")
        print(f"  delta from multi-label credit:  +{hits-single_hits}")

        # how many of the lifted hits came from multi-label rows specifically
        lifted = [r for r, p, g in zip(rows, preds, canon)
                  if p != g and p in r["gold_set"]]
        print(f"  rows newly counted correct:     {len(lifted)}")
        if lifted:
            ctr = Counter((r["gold_primary_canonical"], r["pred"]) for r in lifted)
            print("  top (canonical_gold → pred) flips now credited:")
            for (g, pr), c in ctr.most_common(10):
                print(f"    {g:<26} → {pr:<26} : {c}")

        # per-class any-match
        print(f"\n--- Per-class (any-match, one-vs-rest) ---")
        rep = per_class_anymatch(gold_sets, preds, PRIMARY_LABELS)
        print(f"  {'label':<28}{'P':>8}{'R':>8}{'F1':>8}{'sup_any':>10}")
        for c in PRIMARY_LABELS:
            row = rep[c]
            print(f"  {c:<28}{row['precision']:>8.4f}{row['recall']:>8.4f}{row['f1']:>8.4f}{row['support_any']:>10d}")
        macro_f1 = sum(r["f1"] for r in rep.values()) / len(rep)
        # micro F1 under any-match: equivalent to accuracy (TP/n; FP+FN sum to 2*(n-TP))
        micro_f1 = hits / n
        print(f"  macro F1 (any-match): {macro_f1:.4f}")
        print(f"  micro F1 (any-match): {micro_f1:.4f}")

        # comparison: canonical single-label F1 (mirrors 04_evaluate.py)
        print(f"\n--- Canonical single-label metrics (for reference) ---")
        print(classification_report(canon, preds, labels=PRIMARY_LABELS, zero_division=0))
        print(f"  macro F1 (single): {f1_score(canon, preds, labels=PRIMARY_LABELS, average='macro', zero_division=0):.4f}")
        print(f"  micro F1 (single): {f1_score(canon, preds, labels=PRIMARY_LABELS, average='micro', zero_division=0):.4f}")

        # binary abuse under any-match: pred_is_abuse vs gold_any_abuse
        print(f"\n--- Binary abuse (any-match) ---")
        gold_any_abuse = [bool(gs & ABUSE_POSITIVE_LABELS) for gs in gold_sets]
        gold_all_neutral = [gs == {"Neutral"} for gs in gold_sets]
        pred_is_abuse = [p in ABUSE_POSITIVE_LABELS for p in preds]
        # any-match interpretation:
        #   correct-abuse if gold_set has any abuse label AND pred is abuse
        #   correct-not-abuse if gold_set has Neutral or CounterSpeech AND pred is not abuse
        # we keep it simple: standard binary, gold positive = any abuse label allowed.
        tp = sum(1 for g, p in zip(gold_any_abuse, pred_is_abuse) if g and p)
        fp = sum(1 for g, p in zip(gold_any_abuse, pred_is_abuse) if not g and p)
        fn = sum(1 for g, p in zip(gold_any_abuse, pred_is_abuse) if g and not p)
        tn = sum(1 for g, p in zip(gold_any_abuse, pred_is_abuse) if not g and not p)
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        print(f"  gold positives (any-abuse): {sum(gold_any_abuse)}/{n} ({sum(gold_any_abuse)/n:.1%})")
        print(f"  confusion: tp={tp} fp={fp} fn={fn} tn={tn}")
        print(f"  precision={prec:.4f}  recall={rec:.4f}  F1={f1:.4f}")


if __name__ == "__main__":
    main()
