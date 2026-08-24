"""Qdrant vector store — the semantic half of the GraphRAG pair.

Accepts any :class:`~src.models.embeddings.EmbeddingFunction`, and the raw
Qdrant client is injectable so tests run against ``QdrantClient(":memory:")``
with zero infrastructure. ``qdrant.local_mode: true`` also uses the embedded
in-process engine for demos.
"""

from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass, field
from typing import Any

from src.config import QdrantConfig, Settings
from src.models.embeddings import EmbeddingFunction, get_embedder

logger = logging.getLogger(__name__)


def _stable_text_digest(text: str) -> str:
    """Process-independent content hash (builtin hash() is salted per-run)."""
    import hashlib

    return hashlib.md5(text.encode("utf-8"), usedforsecurity=False).hexdigest()[:16]


@dataclass(slots=True)
class Chunk:
    """A text chunk bound to its source document."""

    text: str
    paper_id: str
    title: str = ""
    domain: str = "other"
    chunk_index: int = 0

    def payload(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "paper_id": self.paper_id,
            "title": self.title,
            "domain": self.domain,
            "chunk_index": self.chunk_index,
        }


@dataclass(slots=True)
class SearchHit:
    score: float
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def format(self, max_chars: int = 400) -> str:
        snippet = self.text[:max_chars].replace("\n", " ")
        return (
            f"[EVIDENCE] {self.metadata.get('title') or self.metadata.get('paper_id', '?')} "
            f"| {self.metadata.get('domain', 'other')} | {snippet}"
        )


def _overlap_tail(buffer: str, overlap_chars: int) -> str:
    if not buffer or not overlap_chars:
        return ""
    return buffer[-overlap_chars:]


def _absorb(
    paragraph: str,
    buffer: str,
    chunks: list[str],
    target_chars: int,
    overlap_chars: int,
) -> str:
    """Fit one paragraph into the sliding window; returns the newly open buffer."""
    if len(buffer) + len(paragraph) + 1 <= target_chars:
        return f"{buffer}\n{paragraph}".strip()
    if buffer:
        chunks.append(buffer)
    tail = _overlap_tail(buffer, overlap_chars)
    nxt = f"{tail} {paragraph}".strip() if tail else paragraph
    while len(nxt) > target_chars * 2:  # pathological single huge paragraph
        chunks.append(nxt[:target_chars])
        nxt = nxt[target_chars - overlap_chars :]
    return nxt


def chunk_text(text: str, target_chars: int = 1000, overlap_chars: int = 150) -> list[str]:
    """Paragraph-aware sliding-window chunker."""
    paragraphs = [p.strip() for p in text.split("\n") if p.strip()]
    if not paragraphs:
        return []
    chunks: list[str] = []
    buffer = ""
    for paragraph in paragraphs:
        buffer = _absorb(paragraph, buffer, chunks, target_chars, overlap_chars)
    if buffer:
        chunks.append(buffer)
    return chunks


class SynapseVectorStore:
    def __init__(
        self,
        config: QdrantConfig | None = None,
        embedder: EmbeddingFunction | None = None,
        client: Any | None = None,
        vector_size: int | None = None,
    ) -> None:
        self._config = config or QdrantConfig(local_mode=True)
        self._embedder = embedder
        self._client = client
        self.vector_size = vector_size
        self._ensured = False
        if client is not None:
            # External (test) client: collection must exist before first search/upsert.
            self.ensure_collection()

    # -- wiring -----------------------------------------------------------------

    @property
    def embedder(self) -> EmbeddingFunction:
        if self._embedder is None:
            raise RuntimeError("No embedder configured; construct via from_settings().")
        return self._embedder

    @classmethod
    def from_settings(
        cls, settings: Settings, embedder: EmbeddingFunction | None = None
    ) -> SynapseVectorStore:
        cfg = settings.qdrant
        embedder = embedder or get_embedder(settings)
        store = cls(config=cfg, embedder=embedder, vector_size=embedder.dim)
        store.ensure_collection()
        return store

    def _connect(self) -> Any:
        if self._client is None:
            from qdrant_client import QdrantClient

            if self._config.local_mode:
                logger.info("Qdrant running in embedded local mode (:memory:)")
                self._client = QdrantClient(":memory:")
            else:
                api_key = self._config.api_key or None
                self._client = QdrantClient(url=self._config.url, api_key=api_key)
        return self._client

    def ensure_collection(self) -> None:
        """Create the collection on first use (idempotent)."""
        if self._ensured:
            return
        from qdrant_client import models

        client = self._connect()
        name = self._config.collection
        if not client.collection_exists(name):
            client.create_collection(
                collection_name=name,
                vectors_config=models.VectorParams(
                    size=self.vector_size or self.embedder.dim,
                    distance=models.Distance.COSINE,
                ),
            )
            logger.info("Created Qdrant collection '%s'", name)
        self._ensured = True

    # -- writes -------------------------------------------------------------------

    def upsert_chunks(self, chunks: list[Chunk]) -> int:
        """Embed + upsert chunk texts. Returns number of points written."""
        if not chunks:
            return 0
        from qdrant_client import models

        self.ensure_collection()
        client = self._connect()
        vectors = self.embedder.embed([chunk.text for chunk in chunks])
        ids = [
            str(
                uuid.uuid5(
                    uuid.NAMESPACE_URL,
                    f"{c.paper_id}:{c.chunk_index}:{_stable_text_digest(c.text)}",
                )
            )
            for c in chunks
        ]
        client.upsert(
            collection_name=self._config.collection,
            points=[
                models.PointStruct(id=point_id, vector=vector, payload=chunk.payload())
                for point_id, vector, chunk in zip(ids, vectors, chunks, strict=True)
            ],
        )
        logger.debug("Upserted %d chunks into '%s'", len(chunks), self._config.collection)
        return len(chunks)

    # -- reads ---------------------------------------------------------------

    def search(self, query: str, k: int = 5) -> list[SearchHit]:
        self.ensure_collection()
        client = self._connect()
        query_vector = self.embedder.embed([query])[0]
        hits = client.query_points(
            collection_name=self._config.collection,
            query=query_vector,
            limit=k,
            with_payload=True,
        ).points
        return [
            SearchHit(
                score=float(hit.score),
                text=str(hit.payload.get("text", "")),
                metadata=dict(hit.payload),
            )
            for hit in hits
        ]

    def count(self) -> int:
        client = self._connect()
        return int(client.count(collection_name=self._config.collection, exact=True).count)
