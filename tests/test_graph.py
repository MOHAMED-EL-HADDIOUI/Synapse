"""GraphRAG building blocks: embedder, vector store, in-memory graph, Ontologist."""

from __future__ import annotations

import json
from types import SimpleNamespace

from src.graph.base import EntityIn, RelationIn
from src.graph.memory_store import InMemoryGraph
from src.graph.ontologist import Ontologist, normalize_name
from src.graph.vector_store import Chunk, chunk_text
from src.models.embeddings import HashEmbedder

# --------------------------------------------------------------------------- #
# HashEmbedder
# --------------------------------------------------------------------------- #


def test_hash_embedder_deterministic_and_normalized():
    a, b = HashEmbedder(dim=64), HashEmbedder(dim=64)
    vec1, vec2 = (
        a.embed(["protein aggregation kinetics"]),
        b.embed(["protein aggregation kinetics"]),
    )
    assert vec1 == vec2  # stable across instances (hashlib, not builtin hash)
    norm = sum(v * v for v in vec1[0]) ** 0.5
    assert abs(norm - 1.0) < 1e-6


def test_hash_embedder_separates_texts():
    vectors = HashEmbedder(dim=128).embed(["graphene oxide sorbent", "amyloid plaque burden"])
    dot = sum(x * y for x, y in zip(*vectors, strict=True))
    assert dot < 0.99  # different texts must not be identical


# --------------------------------------------------------------------------- #
# Vector store (embedded Qdrant, :memory:)
# --------------------------------------------------------------------------- #


def test_vector_store_roundtrip_and_ranking(vectors):
    chunks = [
        Chunk(
            text="Copper ions accelerate Amyloid-beta aggregation in the brain.",
            paper_id="p1",
            title="Metals",
            domain="biology",
            chunk_index=0,
        ),
        Chunk(
            text="Amyloid-beta plaques are the hallmark of Alzheimer's disease pathology.",
            paper_id="p2",
            title="Plaques",
            domain="medicine",
            chunk_index=0,
        ),
        Chunk(
            text="Graphene oxide removes copper ions from wastewater streams.",
            paper_id="p3",
            title="GO sorbent",
            domain="materials",
            chunk_index=0,
        ),
    ]
    assert vectors.upsert_chunks(chunks) == 3
    assert vectors.count() == 3

    hits = vectors.search("metal-driven amyloid aggregation", k=3)
    assert len(hits) == 3
    top_text = hits[0].text.lower()
    assert "copper" in top_text and "amyloid" in top_text  # most relevant ranks first
    assert hits[0].format().startswith("[EVIDENCE]")


def test_upsert_same_chunk_twice_is_idempotent(vectors):
    chunk = Chunk(text="stable content", paper_id="p9", chunk_index=0)
    vectors.upsert_chunks([chunk])
    first_count = vectors.count()
    vectors.upsert_chunks([chunk])
    assert vectors.count() == first_count  # deterministic uuid5 ids -> overwrite, not duplicate


def test_chunk_text_paragraph_aware_with_overlap():
    text = "\n\n".join(f"Paragraph {i} " + "word " * 120 for i in range(4))
    chunks = chunk_text(text, target_chars=400, overlap_chars=60)
    assert len(chunks) >= 3
    assert all(len(c) <= 900 for c in chunks)


def test_chunk_text_empty():
    assert chunk_text("") == []
    assert chunk_text("\n \n") == []


# --------------------------------------------------------------------------- #
# InMemoryGraph — MERGE semantics + structural holes
# --------------------------------------------------------------------------- #


def test_entity_upsert_merges_by_name(graph):
    graph.upsert_entities([EntityIn(name="Copper", type="Concept", domain="other")], "paper:1")
    graph.upsert_entities([EntityIn(name="Copper", type="Chemical", domain="chemistry")], "paper:2")
    node = graph.entities["Copper"]
    assert node["type"] == "Chemical"  # specific beats fallback
    assert node["sources"] == {"paper:1", "paper:2"}  # provenance accumulates


def test_relationship_provenance_accumulates(graph):
    graph.upsert_entities(
        [EntityIn(name="A", domain="x"), EntityIn(name="B", domain="y")], "paper:1"
    )
    rel = [RelationIn(source="A", target="B", kind="INHIBITS")]
    graph.upsert_relationships(rel, "paper:1")
    graph.upsert_relationships(rel, "paper:2")
    edges = graph.relationships["INHIBITS"][("A", "B")]
    assert edges == {"paper:1", "paper:2"}


def test_structural_bridges_cross_domain_only(seeded):
    bridges = seeded[0].find_structural_bridges(limit=10)
    assert bridges, "demo corpus must plant cross-domain holes"
    for bridge in bridges:
        assert bridge.domain_a != bridge.domain_b
        assert bridge.shared_intermediates >= 1
        assert bridge.format().startswith("- ")
    scores = [b.shared_intermediates for b in bridges]
    assert scores == sorted(scores, reverse=True)  # ranked by connectivity


def test_directly_connected_pairs_are_not_bridges(graph):
    graph.upsert_entities(
        [
            EntityIn(name="DrugX", domain="medicine"),
            EntityIn(name="ProteinY", domain="biology"),
            EntityIn(name="MetalZ", domain="chemistry"),
            EntityIn(name="BridgeM", domain="chemistry"),
        ],
        provenance="paper:1",
    )
    graph.upsert_relationships(
        [
            RelationIn(source="DrugX", target="BridgeM", kind="INTERACTS_WITH"),
            RelationIn(source="ProteinY", target="BridgeM", kind="INTERACTS_WITH"),
            RelationIn(source="DrugX", target="ProteinY", kind="INTERACTS_WITH"),
        ],
        provenance="paper:1",
    )
    pairs = {(b.entity_a, b.entity_b) for b in graph.find_structural_bridges()}
    assert ("DrugX", "ProteinY") not in pairs  # direct edge exists -> not a hole


# --------------------------------------------------------------------------- #
# Ontologist validation pipeline
# --------------------------------------------------------------------------- #

EXTRACTION_SCRIPT = """{
  "entities": [
    {"name": "Curcumin", "type": "Chemical", "domain": "medicine"},
    {"name": " Amyloid-beta ", "type": "Protein", "domain": "biology"},
    {"name": "Turmeric Root", "type": "Plant", "domain": "medicine"},
    {"name": "Curcumin", "type": "Chemical", "domain": "medicine"}
  ],
  "relationships": [
    {"source": "Curcumin", "target": "Amyloid-beta", "relation": "INHIBITS"},
    {"source": "Curcumin", "target": "Ghost Entity", "relation": "TREATS"},
    {"source": "Curcumin", "target": "Amyloid-beta", "relation": "BINDS"},
    {"source": "Amyloid-beta", "target": "Amyloid-beta", "relation": "CAUSES"}
  ]
}"""


def test_ontologist_full_pipeline(graph, vectors, mock_llm):
    mock_llm.script = [EXTRACTION_SCRIPT]
    ontologist = Ontologist(llm=mock_llm, graph=graph, vectors=vectors)

    result = ontologist.process_document(
        {
            "paper_id": "test:001",
            "title": "Curcumin study",
            "domain": "medicine",
            "text": (
                "Curcumin binds Amyloid-beta aggregates and reduces their cytotoxicity "
                "in neuronal cell cultures, suggesting a protective role."
                + " Additional context sentence. "
                * 5
            ),
        }
    )

    # entities: deduped, normalized, unknown type -> Concept
    assert sorted(result.entities) == ["Amyloid-beta", "Curcumin", "Turmeric Root"]
    assert graph.entities["Turmeric Root"]["type"] == "Concept"
    assert any("Concept" in warning for warning in result.warnings)

    # relations: valid kept; unknown-endpoint dropped; unknown kind mapped; self-loop skipped
    assert result.relationships == 2
    kinds = {kind for kind, edges in graph.relationships.items() for _ in edges}
    assert "ASSOCIATED_WITH" in kinds and "INHIBITS" in kinds
    assert result.dropped_relationships == 1  # only 'Ghost Entity' counts as a drop;
    # the self-loop is silent de-duplication, not an extraction error

    # vector side: chunks embedded with provenance metadata
    assert result.chunks_stored >= 1
    hits = vectors.search("curcumin amyloid", k=2)
    assert hits[0].metadata["paper_id"] == "test:001"


def test_ontologist_skips_tiny_documents(graph, vectors, mock_llm):
    result = Ontologist(llm=mock_llm, graph=graph, vectors=vectors).process_document(
        {"paper_id": "t:2", "title": "stub", "text": "too short"}
    )
    assert result.entities == [] and result.chunks_stored == 0
    assert mock_llm.calls == []  # LLM never invoked


def test_ontologist_survives_total_extraction_failure(graph, vectors):
    from src.models.vllm_client import MockLLM as MLLM

    broken = MLLM(script=["not json at all", "still not json", "nope"])
    result = Ontologist(llm=broken, graph=graph, vectors=vectors).process_document(
        {"paper_id": "t:3", "title": "doomed", "text": "Some perfectly fine scientific text " * 10}
    )
    assert result.entities == []  # degraded, not crashed
    assert result.chunks_stored >= 1  # but the corpus was still indexed


def test_normalize_name():
    assert normalize_name("  amyloid-beta   plaques ") == "amyloid-beta plaques"
    assert normalize_name("") == ""


# --------------------------------------------------------------------------- #
# Gauntlet hardening: chunking edges, Neo4j driver mapping, Ontologist CLI
# --------------------------------------------------------------------------- #


def test_chunk_text_huge_single_paragraph_slices_with_overlap():
    wall = "word " * 300  # 1500 chars, no newlines -> pathological single paragraph
    chunks = chunk_text(wall, target_chars=400, overlap_chars=50)

    assert len(chunks) >= 3
    assert all(len(c) <= 800 for c in chunks)  # hard bound: pathological slices stay <= target*2
    # continuity: each later chunk begins inside the previous chunk's overlap tail
    for i in range(1, len(chunks)):
        assert chunks[i][:20].rstrip() in chunks[i - 1]


def test_upsert_chunks_empty_list_is_noop(vectors):
    assert vectors.upsert_chunks([]) == 0
    assert vectors.count() == 0


def test_ensure_collection_idempotent(vectors):
    vectors.ensure_collection()
    before = vectors.count()
    vectors.ensure_collection()  # second call must be a no-op, not a recreate

    assert vectors.count() == before


class FakeResult:
    def __init__(self, rows):
        self._rows = rows

    def __iter__(self):
        return iter(self._rows)

    def single(self):
        return self._rows[0]


class FakeSession:
    def __init__(self, driver):
        self._driver = driver

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        return False

    def run(self, query, **params):
        flat = " ".join(query.split())
        self._driver.calls.append((flat, params))
        for needle, rows in self._driver.results.items():
            if needle in flat:
                return FakeResult(list(rows))
        return FakeResult([])


class FakeDriver:
    """Routes session.run(query) to canned rows matched by substring."""

    def __init__(self, results=None):
        self.results = results or {}
        self.calls: list[tuple[str, dict]] = []

    def session(self, database=None):
        return FakeSession(self)

    def close(self):
        pass


def _neo4j_store(driver):
    from src.config import Neo4jConfig
    from src.graph.neo4j_driver import Neo4jGraphStore

    return Neo4jGraphStore(Neo4jConfig(uri="bolt://fake:7687"), driver=driver)


def test_neo4j_init_schema_runs_constraint_and_index():
    driver = FakeDriver()
    _neo4j_store(driver).init_schema()

    assert len(driver.calls) == 2
    assert "CREATE CONSTRAINT" in driver.calls[0][0]
    assert "CREATE INDEX" in driver.calls[1][0]


def test_neo4j_upsert_entities_maps_rows_and_skips_empty():
    driver = FakeDriver()
    store = _neo4j_store(driver)

    store.upsert_entities([], provenance="p1")  # early return, no query issued
    assert driver.calls == []

    store.upsert_entities([EntityIn(name="Copper", type="Chemical", domain="materials")], "p1")
    ((query, params),) = driver.calls
    assert "UNWIND $rows" in query
    assert params["rows"] == [
        {"name": "Copper", "type": "Chemical", "domain": "materials", "source": "p1"}
    ]


def test_neo4j_upsert_relationships_maps_rows_and_skips_empty():
    driver = FakeDriver()
    store = _neo4j_store(driver)

    store.upsert_relationships([], provenance="p1")
    assert driver.calls == []

    rel = RelationIn(source="Copper", target="Zinc", kind="INHIBITS")
    store.upsert_relationships([rel], "paper9")

    ((query, params),) = driver.calls
    assert params["rows"] == [
        {"source": "Copper", "target": "Zinc", "kind": "INHIBITS", "paper_id": "paper9"}
    ]


def test_neo4j_find_structural_bridges_maps_records():
    driver = FakeDriver(
        results={
            "entity_a": [
                {
                    "entity_a": "Copper",
                    "domain_a": "materials",
                    "entity_b": "Amyloid-beta",
                    "domain_b": "neurology",
                    "intermediates": ["Zinc", "Iron"],
                    "shared_intermediates": 2,
                }
            ]
        }
    )
    bridges = _neo4j_store(driver).find_structural_bridges(limit=5)

    (bridge,) = bridges
    assert bridge.entity_a == "Copper"
    assert bridge.domain_b == "neurology"
    assert bridge.intermediates == ["Zinc", "Iron"]
    assert bridge.shared_intermediates == 2
    assert driver.calls[-1][1] == {"limit": 5}


def test_neo4j_stats_aggregates_counts_by_type():
    driver = FakeDriver(
        results={
            "count(e)": [{"n": 5}],
            "count(r)": [{"n": 9}],
            "ORDER BY n DESC": [{"type": "Gene", "n": 3}, {"type": "Concept", "n": 2}],
        }
    )
    stats = _neo4j_store(driver).stats()

    assert stats == {
        "backend": "neo4j(bolt://fake:7687)",
        "entities": 5,
        "relationships": 9,
        "entity_types": {"Gene": 3, "Concept": 2},
    }


def test_neo4j_clear_all_detaches_entities():
    driver = FakeDriver()
    _neo4j_store(driver).clear_all()

    ((query, _params),) = driver.calls
    assert "DETACH DELETE" in query


def test_consume_kafka_reads_until_limit(settings, monkeypatch):
    import sys
    import types

    created = {}

    class FakeConsumer:
        def __init__(self, topic, **kwargs):
            created["topic"] = topic
            created["kwargs"] = kwargs
            self.closed = False

        def __iter__(self):
            messages = [
                SimpleNamespace(value={"paper_id": "p1"}),
                SimpleNamespace(value={"paper_id": "p2"}),
            ]
            return iter(messages)

        def close(self):
            self.closed = True

    fake_kafka = types.ModuleType("kafka")
    fake_kafka.KafkaConsumer = FakeConsumer
    monkeypatch.setitem(sys.modules, "kafka", fake_kafka)

    from src.graph.ontologist import consume_kafka

    docs = consume_kafka(settings, limit=1)

    assert docs == [{"paper_id": "p1"}]
    assert created["topic"] == settings.kafka.topic_cleaned
    assert created["kwargs"]["bootstrap_servers"] == settings.kafka.bootstrap_servers
    assert created["kwargs"]["auto_offset_reset"] == "earliest"


class FakeNeo4jGraph:
    """Neo4jGraphStore stand-in that delegates to an InMemoryGraph."""

    def __init__(self, config=None, driver=None):
        self.inner = InMemoryGraph()

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        return False

    def init_schema(self):
        pass

    def upsert_entities(self, entities, provenance):
        self.inner.upsert_entities(entities, provenance=provenance)

    def upsert_relationships(self, relationships, provenance):
        self.inner.upsert_relationships(relationships, provenance=provenance)

    def stats(self):
        return self.inner.stats()

    def find_structural_bridges(self, limit=8):
        return self.inner.find_structural_bridges(limit)


def _patch_ontologist_backends(monkeypatch):
    """Route ontologist.main away from live Neo4j/Qdrant/LLM."""
    from src.config import QdrantConfig
    from src.graph import neo4j_driver, ontologist
    from src.graph.vector_store import SynapseVectorStore
    from src.models.vllm_client import MockLLM

    fake_graph = FakeNeo4jGraph()
    fake_vectors = SynapseVectorStore(
        config=QdrantConfig(collection="ontologist_cli_test", local_mode=True),
        embedder=HashEmbedder(dim=128),
        vector_size=128,
    )
    fake_vectors.ensure_collection()
    monkeypatch.setattr(neo4j_driver, "Neo4jGraphStore", lambda config: fake_graph)
    monkeypatch.setattr(
        SynapseVectorStore,
        "from_settings",
        classmethod(lambda cls, s, embedder=None: fake_vectors),
    )
    monkeypatch.setattr(ontologist, "_get_llm", lambda settings: MockLLM())
    return fake_graph, fake_vectors


def test_ontologist_main_stats_only_prints_and_exits(monkeypatch, capsys):
    _graph, _vectors = _patch_ontologist_backends(monkeypatch)

    from src.graph.ontologist import main as onto_main

    assert onto_main(["--stats-only", "--file", "unused.jsonl"]) == 0

    out = capsys.readouterr().out
    assert '"entities"' in out
    assert "vector points: 0" in out


def test_ontologist_main_file_source_processes_documents(tmp_path, monkeypatch, capsys):
    graph, vectors = _patch_ontologist_backends(monkeypatch)
    doc = {
        "paper_id": "doc1",
        "title": "Copper and Zinc in Neurodegeneration",
        "domain": "other",
        "text": (
            "Copper dyshomeostasis accompanies amyloid plaque formation in aging brains. "
            "Zinc supplementation modulates metalloproteinase activity and synaptic "
            "transmission in hippocampal neurons across multiple animal models studied."
        ),
    }
    spool = tmp_path / "cleaned.jsonl"
    spool.write_text(json.dumps(doc) + "\n", encoding="utf-8")

    from src.graph.ontologist import main as onto_main

    assert onto_main(["--file", str(spool)]) == 0

    out = capsys.readouterr().out
    assert "processed=1" in out
    assert graph.inner.stats()["entities"] > 0
    assert vectors.count() >= 1


def test_process_document_validation_paths(graph, vectors):
    extraction = json.dumps(
        {
            "entities": [
                {"name": "Copper", "type": "Chemical", "domain": "Materials"},
                {"name": "copper", "type": "Chemical"},  # duplicate (case-insensitive)
                {"name": "", "type": "Chemical"},  # blank name dropped
                {"name": "x" * 121, "type": "Chemical"},  # over-long name dropped
                {"name": "Zinc", "type": "Mineral"},  # unknown type -> Concept + warning
            ],
            "relationships": [
                {"source": "Copper", "target": "Zinc", "relation": "INHIBITS"},
                {"source": "Zinc", "target": "Zinc", "relation": "CAUSES"},  # self-loop skipped
                {"source": "Copper", "target": "Ghost", "relation": "TREATS"},  # dangling -> drop
                {"source": "Copper", "target": "Zinc", "relation": "bogus"},  # kind fallback
                {"source": "copper", "target": "zinc", "relation": "INHIBITS"},  # dup pair
            ],
        }
    )
    from src.models.vllm_client import MockLLM

    llm = MockLLM(script=[extraction])
    onto = Ontologist(llm=llm, graph=graph, vectors=vectors)
    filler = "Filler sentence to clear the eighty character minimum for processing. " * 2

    result = onto.process_document({"paper_id": "p1", "title": "T", "text": filler})

    assert result.entities == ["Copper", "Zinc"]
    assert result.relationships == 2  # INHIBITS pair + ASSOCIATED_WITH fallback kept both
    assert result.dropped_relationships == 1  # the dangling Copper->Ghost edge only
    warnings_joined = " | ".join(result.warnings)
    assert "unknown entity type 'Mineral'" in warnings_joined
    assert "unknown relation 'BOGUS'" in warnings_joined
    assert graph.stats()["relationships"] == 2


# --------------------------------------------------------------------------- #
# Gauntlet survivors: bridge formatting, upsert guards, chunker math, wiring
# --------------------------------------------------------------------------- #


def test_bridge_candidate_format_placeholder_for_no_intermediates():
    from src.graph.base import BridgeCandidate

    bare = BridgeCandidate(entity_a="A", domain_a="x", entity_b="B", domain_b="y")
    assert bare.format().splitlines()[1] == "  shared intermediates (0): none"

    rich = BridgeCandidate(
        entity_a="A",
        domain_a="x",
        entity_b="B",
        domain_b="y",
        intermediates=["M1", "M2"],
        shared_intermediates=2,
    )
    assert rich.format().splitlines()[1] == "  shared intermediates (2): M1, M2"


def test_upsert_domain_guard_keeps_specific_domain_over_other(graph):
    graph.upsert_entities([EntityIn(name="Copper", type="Chemical", domain="chemistry")], "paper:1")
    graph.upsert_entities([EntityIn(name="Copper", type="Chemical", domain="other")], "paper:2")
    assert graph.entities["Copper"]["domain"] == "chemistry"


def test_relationship_with_single_unknown_endpoint_is_dropped(graph):
    graph.upsert_entities([EntityIn(name="A", domain="x")], "paper:1")
    graph.upsert_relationships([RelationIn(source="A", target="Ghost", kind="INHIBITS")], "p")
    assert sum(len(edges) for edges in graph.relationships.values()) == 0


def test_paper_fields_title_falls_back_to_paper_id():
    assert Ontologist._paper_fields({"paper_id": "p1"}) == ("p1", "p1", "other")
    assert Ontologist._paper_fields({"id": "p2"}) == ("p2", "p2", "other")
    assert Ontologist._paper_fields({"paper_id": "p3", "title": "T", "domain": "bio"}) == (
        "p3",
        "T",
        "bio",
    )


def test_read_documents_limit_stops_at_exact_count(tmp_path):
    import json

    spool = tmp_path / "spool.jsonl"
    lines = [json.dumps({"paper_id": f"p{i}", "title": "t", "text": "x"}) for i in range(4)]
    spool.write_text("\n".join(lines), encoding="utf-8")

    from src.graph.ontologist import read_documents

    docs = read_documents(spool, limit=2)
    assert [d["paper_id"] for d in docs] == ["p0", "p1"]


def test_consume_kafka_timeout_math_and_limit(monkeypatch):
    import sys
    import types
    from types import SimpleNamespace

    from src.config import Settings
    from src.graph import ontologist as onto

    captured = {}

    class FakeConsumer:
        def __init__(self, topic, **kwargs):
            captured["topic"] = topic
            captured.update(kwargs)
            self._messages = iter([SimpleNamespace(value={"paper_id": str(i)}) for i in range(5)])

        def __iter__(self):
            return self._messages

        def close(self):
            captured["closed"] = True

    fake_kafka = types.ModuleType("kafka")
    fake_kafka.KafkaConsumer = FakeConsumer
    monkeypatch.setitem(sys.modules, "kafka", fake_kafka)

    settings = Settings()
    settings.kafka.poll_timeout_seconds = 5.0
    docs = onto.consume_kafka(settings, limit=2)

    assert len(docs) == 2  # limit stops the drain even with more messages pending
    assert captured["consumer_timeout_ms"] == 5000  # seconds -> milliseconds
    assert captured["closed"] is True


def test_search_hit_format_falls_back_to_paper_id_when_title_missing():
    from src.graph.vector_store import SearchHit

    hit = SearchHit(score=0.9, text="snippet text", metadata={"paper_id": "p9", "domain": "bio"})
    assert hit.format(max_chars=100).startswith("[EVIDENCE] p9 | bio | snippet text")


def test_overlap_tail_guards_and_slice():
    from src.graph.vector_store import _overlap_tail

    assert _overlap_tail("", 5) == ""
    assert _overlap_tail("abcdefg", 0) == ""  # zero overlap requested -> no tail
    assert _overlap_tail("abcdefg", 3) == "efg"


def test_absorb_flushes_buffer_at_exact_boundary():
    from src.graph.vector_store import _absorb

    chunks: list[str] = []
    ret = _absorb("p" * 15, "12345", chunks, target_chars=20, overlap_chars=5)
    # 5 + 15 + 1 is one over target: the buffer must flush, not absorb.
    assert chunks == ["12345"]
    assert ret == "12345 " + "p" * 15
    assert "\n" not in ret


def test_absorb_splits_pathological_paragraph_with_overlap():
    from src.graph.vector_store import _absorb

    chunks: list[str] = []
    ret = _absorb("x" * 45, "", chunks, target_chars=20, overlap_chars=5)
    assert chunks == ["x" * 20]
    assert ret == "x" * 30  # window advances by target - overlap, keeping the 5-char tail


def test_vector_store_defaults_to_local_config_when_none_given():
    from src.graph.vector_store import SynapseVectorStore

    store = SynapseVectorStore()
    assert store._config.local_mode is True


def test_from_settings_prefers_injected_embedder(settings):
    from src.graph.vector_store import SynapseVectorStore

    settings.embeddings.dim = 128
    settings.qdrant.local_mode = True
    settings.qdrant.collection = "gauntlet_from_settings"
    store = SynapseVectorStore.from_settings(settings, embedder=HashEmbedder(dim=64))
    assert store.vector_size == 64  # injected embedder wins over get_embedder(settings)


def test_connect_passes_api_key_for_remote_qdrant(monkeypatch):
    import sys
    import types

    from src.config import QdrantConfig
    from src.graph.vector_store import SynapseVectorStore

    captured = {}

    class FakeQdrantClient:
        def __init__(self, url=None, api_key=None, **kwargs):
            captured["url"] = url
            captured["api_key"] = api_key

    fake_module = types.ModuleType("qdrant_client")
    fake_module.QdrantClient = FakeQdrantClient
    monkeypatch.setitem(sys.modules, "qdrant_client", fake_module)

    cfg = QdrantConfig(collection="c", local_mode=False, url="http://q:6333", api_key="secret")
    SynapseVectorStore(config=cfg)._connect()

    assert captured == {"url": "http://q:6333", "api_key": "secret"}


def test_ensure_collection_uses_explicit_vector_size_over_embedder_dim():
    from src.config import QdrantConfig
    from src.graph.vector_store import SynapseVectorStore

    created: dict = {}

    class FakeClient:
        def collection_exists(self, name):
            return False

        def create_collection(self, **kwargs):
            created.update(kwargs)

    cfg = QdrantConfig(collection="gauntlet_size", local_mode=True)
    SynapseVectorStore(
        config=cfg, embedder=HashEmbedder(dim=96), vector_size=34, client=FakeClient()
    )
    assert created["vectors_config"].size == 34  # explicit size wins over embedder.dim


def test_main_counts_clean_empty_extractions_as_processed(tmp_path, monkeypatch, capsys):
    import json

    from src.graph import neo4j_driver as neo4j_driver_module
    from src.graph import ontologist as onto
    from src.models.vllm_client import MockLLM

    filler = "Filler sentence to clear the eighty character minimum for processing. " * 2
    spool = tmp_path / "docs.jsonl"
    spool.write_text(
        json.dumps({"paper_id": "p1", "title": "T", "domain": "bio", "text": filler}),
        encoding="utf-8",
    )

    class FakeGraph:
        def __init__(self, config=None):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *exc_info):
            return False

        def init_schema(self):
            pass

        def upsert_entities(self, entities, provenance):
            pass

        def upsert_relationships(self, relationships, provenance):
            pass

        def stats(self):
            return {}

    class FakeVectors:
        @classmethod
        def from_settings(cls, settings, embedder=None):
            return cls()

        def upsert_chunks(self, chunks):
            return len(chunks)

        def count(self):
            return 0

    empty_extraction = json.dumps({"entities": [], "relationships": []})
    monkeypatch.setattr(neo4j_driver_module, "Neo4jGraphStore", FakeGraph)
    monkeypatch.setattr(onto, "SynapseVectorStore", FakeVectors)
    monkeypatch.setattr(onto, "_get_llm", lambda s: MockLLM(script=[empty_extraction]))

    rc = onto.main(["--file", str(spool)])

    out = capsys.readouterr().out
    assert rc == 0
    # a clean-but-empty extraction counts as processed, not as a failure
    assert "processed=1 empty_or_warned=0" in out
