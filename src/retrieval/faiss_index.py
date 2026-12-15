"""Thin FAISS wrapper for dense retrieval over normalized embeddings."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import faiss
import numpy as np


@dataclass
class SearchHit:
    idx: int
    score: float
    payload: dict


class FaissIndex:
    """Cosine similarity (via inner product on L2-normalized vectors)."""

    def __init__(self, dim: int):
        self.dim = dim
        self.index = faiss.IndexFlatIP(dim)
        self.payloads: list[dict] = []

    def add(self, vectors: np.ndarray, payloads: list[dict]) -> None:
        assert vectors.ndim == 2 and vectors.shape[1] == self.dim
        assert len(payloads) == vectors.shape[0]
        self.index.add(vectors.astype(np.float32))
        self.payloads.extend(payloads)

    def search(self, q: np.ndarray, k: int, exclude_ids: set[str] | None = None) -> list[SearchHit]:
        if q.ndim == 1:
            q = q[None, :]
        # request extra in case we filter
        kk = k * (3 if exclude_ids else 1) + (len(exclude_ids) if exclude_ids else 0)
        kk = min(kk, len(self.payloads))
        scores, idxs = self.index.search(q.astype(np.float32), kk)
        hits: list[SearchHit] = []
        for i, s in zip(idxs[0], scores[0]):
            if i < 0:
                continue
            p = self.payloads[int(i)]
            if exclude_ids and p.get("id") in exclude_ids:
                continue
            hits.append(SearchHit(idx=int(i), score=float(s), payload=p))
            if len(hits) >= k:
                break
        return hits

    def save(self, dir_path: str | Path) -> None:
        dir_path = Path(dir_path)
        dir_path.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(dir_path / "index.faiss"))
        with open(dir_path / "payloads.jsonl", "w", encoding="utf-8") as f:
            for p in self.payloads:
                f.write(json.dumps(p, ensure_ascii=False) + "\n")
        with open(dir_path / "meta.json", "w", encoding="utf-8") as f:
            json.dump({"dim": self.dim, "size": len(self.payloads)}, f)

    @classmethod
    def load(cls, dir_path: str | Path) -> "FaissIndex":
        dir_path = Path(dir_path)
        with open(dir_path / "meta.json", "r", encoding="utf-8") as f:
            meta = json.load(f)
        obj = cls(dim=meta["dim"])
        obj.index = faiss.read_index(str(dir_path / "index.faiss"))
        with open(dir_path / "payloads.jsonl", "r", encoding="utf-8") as f:
            obj.payloads = [json.loads(line) for line in f]
        return obj
