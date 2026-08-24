"""Embedding backends.

* :class:`OpenAICompatibleEmbedder` — real semantic embeddings from a vLLM
  ``--task embed`` server, Ollama, or any OpenAI-style ``/embeddings`` endpoint.
* :class:`HashEmbedder` — deterministic, dependency-free fallback (hashed
  bag-of-words + bigrams, signed, L2-normalized). It is NOT semantic, but it
  keeps the pipeline, CLI, and tests fully functional with zero infra, and it
  is stable across processes (``hashlib``, never builtin ``hash()``).
"""

from __future__ import annotations

import hashlib
import logging
import math
import re
from typing import Protocol

from src.config import EmbeddingsConfig, Settings

logger = logging.getLogger(__name__)

_TOKEN_RE = re.compile(r"[a-z0-9]{2,}")


class EmbeddingFunction(Protocol):
    """Anything that turns texts into fixed-size vectors."""

    @property
    def dim(self) -> int: ...

    def embed(self, texts: list[str]) -> list[list[float]]: ...


class HashEmbedder:
    """Deterministic hashed bag-of-ngrams embedder (offline fallback)."""

    def __init__(self, dim: int = 384) -> None:
        if dim < 64:
            raise ValueError("dim must be >= 64 for useful hashing spread")
        self._dim = dim

    @property
    def dim(self) -> int:
        return self._dim

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [self._embed_one(text) for text in texts]

    @staticmethod
    def _grams(tokens: list[str]) -> list[str]:
        grams = list(tokens)
        grams.extend(f"{a}_{b}" for a, b in zip(tokens, tokens[1:], strict=False))  # bigrams
        return grams

    def _scatter(self, vec: list[float], grams: list[str]) -> None:
        for gram in grams:
            digest = hashlib.md5(gram.encode("utf-8"), usedforsecurity=False).digest()
            slot = int.from_bytes(digest[:4], "little") % self._dim
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            vec[slot] += sign

    def _embed_one(self, text: str) -> list[float]:
        vec = [0.0] * self._dim
        tokens = _TOKEN_RE.findall(text.lower())
        self._scatter(vec, self._grams(tokens))
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]


class OpenAICompatibleEmbedder:
    """Semantic embeddings via an OpenAI-compatible ``/embeddings`` endpoint."""

    def __init__(self, config: EmbeddingsConfig) -> None:
        from openai import OpenAI

        self._config = config
        self._client = OpenAI(base_url=config.base_url, api_key=config.api_key or "EMPTY")
        self._dim = config.dim

    @property
    def dim(self) -> int:
        return self._dim

    def embed(self, texts: list[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for start in range(0, len(texts), self._config.batch_size):
            batch = texts[start : start + self._config.batch_size]
            response = self._client.embeddings.create(model=self._config.model, input=batch)
            out.extend(item.embedding for item in sorted(response.data, key=lambda d: d.index))
        if out and self._dim != len(out[0]):
            logger.info(
                "Endpoint returned dim=%d; adopting it (config said %d)", len(out[0]), self._dim
            )
            self._dim = len(out[0])
        return out


def get_embedder(settings: Settings) -> EmbeddingFunction:
    """Factory honoring ``embeddings.provider``."""
    provider = settings.embeddings.provider.strip().lower()
    if provider == "hash":
        return HashEmbedder(dim=settings.embeddings.dim)
    if provider in {"openai-compatible", "openai", "gte", "sentence-transformers"}:
        return OpenAICompatibleEmbedder(settings.embeddings)
    raise ValueError(
        f"Unknown embeddings.provider '{provider}' (expected hash | openai-compatible)"
    )
