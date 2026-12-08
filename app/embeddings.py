"""Embedding backends.

- FastEmbedEmbedder: real sentence embeddings (ONNX, CPU, no PyTorch needed).
  bge models want different handling for queries vs passages, which fastembed
  exposes as `query_embed` / `passage_embed`.
- HashEmbedder: a tiny bag-of-words hashing trick. Not semantic at all; it only
  exists so tests and CI run offline without downloading a model. It is also a
  handy "dumb baseline" to compare against in your eval.
"""

from __future__ import annotations

import hashlib
import math
import re
from typing import Protocol


class Embedder(Protocol):
    def embed_passages(self, texts: list[str]) -> list[list[float]]: ...
    def embed_query(self, text: str) -> list[float]: ...


class FastEmbedEmbedder:
    def __init__(self, model_name: str):
        from fastembed import TextEmbedding  # imported lazily: heavy

        self.model = TextEmbedding(model_name)

    def embed_passages(self, texts: list[str]) -> list[list[float]]:
        return [v.tolist() for v in self.model.passage_embed(texts)]

    def embed_query(self, text: str) -> list[float]:
        return next(iter(self.model.query_embed([text]))).tolist()


class HashEmbedder:
    def __init__(self, dim: int = 512):
        self.dim = dim

    def _vec(self, text: str) -> list[float]:
        tokens = re.findall(r"[a-z0-9]+", text.lower())
        grams = tokens + [f"{a}_{b}" for a, b in zip(tokens, tokens[1:])]
        v = [0.0] * self.dim
        for g in grams:
            h = int(hashlib.md5(g.encode()).hexdigest(), 16)
            v[h % self.dim] += 1.0 if (h >> 8) % 2 else -1.0
        norm = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / norm for x in v]

    def embed_passages(self, texts: list[str]) -> list[list[float]]:
        return [self._vec(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vec(text)


def get_embedder(backend: str, model_name: str) -> Embedder:
    if backend == "fastembed":
        return FastEmbedEmbedder(model_name)
    if backend == "hash":
        return HashEmbedder()
    raise ValueError(f"Unknown EMBEDDING_BACKEND: {backend!r}")
