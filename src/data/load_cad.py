"""Load CAD splits and aggregate multi-label rows per info_id."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import pandas as pd

from src.utils.io import read_tsv


PRIMARY_LABELS = [
    "Neutral",
    "IdentityDirectedAbuse",
    "AffiliationDirectedAbuse",
    "PersonDirectedAbuse",
    "CounterSpeech",
]  # 5-class: per CAD convention, Slur-only posts are folded into Neutral

# Used only by the separate binary pipeline (src/prompt/binary_builder.py,
# scripts/02b_prepare_binary.py). The 6-class pipeline does not depend on these.
ABUSE_POSITIVE_LABELS = {
    "IdentityDirectedAbuse",
    "AffiliationDirectedAbuse",
    "PersonDirectedAbuse",
}


@dataclass
class CadSample:
    info_id: str
    subreddit: str
    thread_id: str
    text: str
    primary: str
    target_group: str | None
    context_needed: str | None
    annotations: list[dict]


def aggregate_annotations(df: pd.DataFrame) -> list[CadSample]:
    """One CadSample per info_id, with all annotations collapsed.

    Primary label resolution rule (matches CAD paper conventions):
      - If any annotation says "Neutral", drop Neutral and use the abusive label(s).
      - If multiple abusive labels exist, pick the most severe by codebook ordering
        below (Slur < CounterSpeech < AFF < ID < PER, in terms of how often it
        sets the "main" tag — we follow the CAD paper which treats multi-label
        as multi-label, but for single-label evaluation we need a deterministic
        pick).
    """
    severity = {
        "Neutral": 0,
        "Slur": 1,
        "CounterSpeech": 2,
        "AffiliationDirectedAbuse": 3,
        "IdentityDirectedAbuse": 4,
        "PersonDirectedAbuse": 5,
    }
    out: list[CadSample] = []
    for info_id, g in df.groupby("info_id", sort=False):
        first = g.iloc[0]
        annos = [
            {
                "primary": r["annotation_Primary"],
                "secondary": r["annotation_Secondary"],
                "target": r["annotation_Target"],
                "target_top": r["annotation_Target_top.level.category"],
                "context": r["annotation_Context"],
            }
            for _, r in g.iterrows()
        ]
        # canonical primary
        primaries = {a["primary"] for a in annos if a.get("primary")}
        if "Neutral" in primaries and len(primaries) > 1:
            primaries = primaries - {"Neutral"}
        primary = max(primaries, key=lambda p: severity.get(p, -1))

        # CAD convention: a post annotated only as Slur collapses to Neutral.
        # Multi-label posts containing Slur are already handled by the severity
        # ranking above (Slur < CS < AFF < ID < PER), so this branch only fires
        # when Slur was the sole annotation.
        if primary == "Slur":
            primary = "Neutral"

        # target group: pick the most specific non-NA
        targets = [a["target"] for a in annos if a.get("target") and a["target"] not in ("", "NA")]
        target = targets[0] if targets else None

        # context_needed: prefer PreviousContent if any annotation requires it
        ctxs = {a["context"] for a in annos if a.get("context") and a["context"] not in ("", "NA")}
        if "PreviousContent" in ctxs:
            context = "PreviousContent"
        elif "CurrentContent" in ctxs:
            context = "CurrentContent"
        else:
            context = None

        out.append(CadSample(
            info_id=info_id,
            subreddit=first["info_subreddit"],
            thread_id=first["info_thread.id"],
            text=first["meta_text"],
            primary=primary,
            target_group=target,
            context_needed=context,
            annotations=annos,
        ))
    return out


def load_split(tsv_path: str) -> list[CadSample]:
    df = read_tsv(tsv_path)
    return aggregate_annotations(df)
