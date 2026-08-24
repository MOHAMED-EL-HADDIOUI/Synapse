"""Integration tests — skipped unless live services are running.

Enable with::

    docker compose up -d neo4j qdrant
    SYNAPSE_INTEGRATION=1 pytest -m integration
"""

from __future__ import annotations

import os

import pytest

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        os.environ.get("SYNAPSE_INTEGRATION") != "1",
        reason="set SYNAPSE_INTEGRATION=1 with docker compose services up",
    ),
]


def test_neo4j_store_roundtrip():
    from src.config import get_settings
    from src.graph.base import EntityIn, RelationIn
    from src.graph.neo4j_driver import Neo4jGraphStore

    settings = get_settings(refresh=True)
    with Neo4jGraphStore(settings.neo4j) as store:
        store.init_schema()
        store.upsert_entities(
            [
                EntityIn(name="Copper", type="Chemical", domain="chemistry"),
                EntityIn(name="Amyloid-beta", type="Protein", domain="biology"),
            ],
            provenance="integration-test",
        )
        store.upsert_relationships(
            [RelationIn(source="Copper", target="Amyloid-beta", kind="INTERACTS_WITH")],
            provenance="integration-test",
        )
        stats = store.stats()
        assert stats["entities"] >= 2
        bridges = store.find_structural_bridges(limit=5)
        assert isinstance(bridges, list)


def test_qdrant_server_roundtrip():
    from src.config import get_settings
    from src.graph.vector_store import Chunk, SynapseVectorStore
    from src.models.embeddings import HashEmbedder

    settings = get_settings(refresh=True)
    settings.qdrant.collection = "synapse_integration_test"
    store = SynapseVectorStore.from_settings(
        settings, embedder=HashEmbedder(dim=settings.embeddings.dim)
    )
    store.upsert_chunks([Chunk(text="integration probe text", paper_id="it:1")])
    hits = store.search("integration probe", k=1)
    assert hits and hits[0].metadata["paper_id"] == "it:1"
