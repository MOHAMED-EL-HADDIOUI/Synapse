"""Shared fixtures. Everything is hermetic: no network, no Docker, no GPU."""

from __future__ import annotations

import pytest

from src.config import QdrantConfig, Settings
from src.graph.demo_data import DEMO_PAPERS, demo_entities, demo_relationships
from src.graph.memory_store import InMemoryGraph
from src.graph.vector_store import Chunk, SynapseVectorStore, chunk_text
from src.models.embeddings import HashEmbedder
from src.models.vllm_client import MockLLM

TEST_DIM = 128


@pytest.fixture()
def settings() -> Settings:
    """Pure dataclass defaults — deliberately NOT reading yaml/env on this machine."""
    return Settings()


@pytest.fixture()
def graph() -> InMemoryGraph:
    return InMemoryGraph()


@pytest.fixture()
def vectors() -> SynapseVectorStore:
    store = SynapseVectorStore(
        config=QdrantConfig(collection="test_chunks", local_mode=True),
        embedder=HashEmbedder(dim=TEST_DIM),
        vector_size=TEST_DIM,
    )
    store.ensure_collection()
    return store


@pytest.fixture()
def seeded(
    graph: InMemoryGraph, vectors: SynapseVectorStore
) -> tuple[InMemoryGraph, SynapseVectorStore]:
    """Both stores preloaded with the full demo corpus."""
    for paper in DEMO_PAPERS:
        paper_id = paper["paper_id"]
        graph.upsert_entities(demo_entities(paper_id), provenance=paper_id)
        graph.upsert_relationships(demo_relationships(paper_id), provenance=paper_id)
        chunks = [
            Chunk(
                text=chunk,
                paper_id=paper_id,
                title=paper["title"],
                domain=paper["domain"],
                chunk_index=i,
            )
            for i, chunk in enumerate(chunk_text(paper["text"]))
        ]
        vectors.upsert_chunks(chunks)
    return graph, vectors


@pytest.fixture()
def mock_llm() -> MockLLM:
    return MockLLM()


class ScriptedLLM(MockLLM):
    """MockLLM alias for readability when tests queue explicit replies."""
