"""
Exemplar retriever: dense kNN over the TRAIN set.

CRITICAL: when fetching exemplars for a train sample (during training-data
construction), we MUST exclude that sample from the candidate set. Otherwise
the model trivially reads its own label from the retrieved context. This is
done via the `exclude_ids` argument of FaissIndex.search.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import pandas as pd

from src.retrieval.embedder import Embedder
from src.retrieval.faiss_index import FaissIndex, SearchHit


class ExemplarRetriever:
    def __init__(self, index: FaissIndex, embedder: Embedder):
        self.index = index
        self.embedder = embedder

    @classmethod
    def build_from_train(
        cls,
        train_df: pd.DataFrame,
        embedder: Embedder,
        text_col: str = "meta_text",
    ) -> "ExemplarRetriever":
        """Build an index over TRAIN posts only."""
        # one entry per info_id (first row's text); annotations aggregated separately
        grouped = train_df.groupby("info_id", sort=False)
        rows = []
        for info_id, g in grouped:
            first = g.iloc[0]
            text = first[text_col]
            if not text or not text.strip():
                continue
            # collect all annotation tuples on this post (multi-label support)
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
            rows.append({
                "id": info_id,
                "text": text,
                "subreddit": first["info_subreddit"],
                "thread_id": first["info_thread.id"],
                "annotations": annos,
            })
        texts = [r["text"] for r in rows]
        vecs = embedder.encode(texts)
        index = FaissIndex(dim=embedder.dim)
        index.add(vecs, rows)
        return cls(index=index, embedder=embedder)

    @classmethod
    def load(cls, dir_path: str | Path, embedder: Embedder) -> "ExemplarRetriever":
        return cls(index=FaissIndex.load(dir_path), embedder=embedder)

    def save(self, dir_path: str | Path) -> None:
        self.index.save(dir_path)

    def search(self, query: str, k: int = 3, exclude_ids: set[str] | None = None) -> list[SearchHit]:
        q = self.embedder.encode(query)
        return self.index.search(q, k=k, exclude_ids=exclude_ids)
