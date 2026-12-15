"""Retriever for codebook chunks."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np

from src.retrieval.embedder import Embedder
from src.retrieval.faiss_index import FaissIndex, SearchHit
from src.data.codebook_chunker import load_chunks


class CodebookRetriever:
    def __init__(self, index: FaissIndex, embedder: Embedder):
        self.index = index
        self.embedder = embedder

    @classmethod
    def build(cls, chunks_path: str | Path, embedder: Embedder) -> "CodebookRetriever":
        chunks = load_chunks(chunks_path)
        texts = [f"{c.section}\n\n{c.text}" for c in chunks]
        vecs = embedder.encode(texts)
        index = FaissIndex(dim=embedder.dim)
        payloads = [
            {
                "id": c.chunk_id,
                "section": c.section,
                "label_tag": c.label_tag,
                "text": c.text,
            }
            for c in chunks
        ]
        index.add(vecs, payloads)
        return cls(index=index, embedder=embedder)

    @classmethod
    def load(cls, dir_path: str | Path, embedder: Embedder) -> "CodebookRetriever":
        return cls(index=FaissIndex.load(dir_path), embedder=embedder)

    def search(self, query: str, k: int = 2) -> list[SearchHit]:
        q = self.embedder.encode(query)
        return self.index.search(q, k=k)

    def save(self, dir_path: str | Path) -> None:
        self.index.save(dir_path)
