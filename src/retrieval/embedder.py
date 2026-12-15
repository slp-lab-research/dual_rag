"""Wrapper around sentence-transformers for consistent encoding."""

from __future__ import annotations

from typing import Iterable

import numpy as np
import torch
from sentence_transformers import SentenceTransformer


class Embedder:
    def __init__(
        self,
        model_name: str,
        device: str = "cuda",
        normalize: bool = True,
        max_seq_length: int | None = None,
        batch_size: int = 64,
    ):
        if device == "cuda" and not torch.cuda.is_available():
            device = "cpu"
        self.model = SentenceTransformer(model_name, device=device)
        if max_seq_length:
            self.model.max_seq_length = max_seq_length
        self.normalize = normalize
        self.batch_size = batch_size
        self.dim = self.model.get_sentence_embedding_dimension()

    def encode(self, texts: list[str] | str) -> np.ndarray:
        if isinstance(texts, str):
            texts = [texts]
            single = True
        else:
            single = False
        vecs = self.model.encode(
            texts,
            batch_size=self.batch_size,
            convert_to_numpy=True,
            normalize_embeddings=self.normalize,
            show_progress_bar=len(texts) > 512,
        )
        return vecs[0] if single else vecs
