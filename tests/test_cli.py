"""CLI smoke tests — including the zero-infra `synapse demo` crown jewel."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src import cli


def test_version(capsys: pytest.CaptureFixture[str]):
    assert cli.main(["version"]) == 0
    assert "synapse-engine" in capsys.readouterr().out


def test_seed_dry_run_prints_stats_and_bridges(capsys: pytest.CaptureFixture[str]):
    assert cli.main(["seed"]) == 0
    out = capsys.readouterr().out
    assert '"entities"' in out  # stats JSON
    assert "structural holes" in out.lower()
    assert "Amyloid-beta" in out  # demo corpus loaded


def test_demo_end_to_end_offline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    monkeypatch.chdir(tmp_path)  # report lands in tmp reports/
    exit_code = cli.main(["demo", "--goal", "Connect metallurgy to neurodegeneration"])

    out = capsys.readouterr().out
    assert exit_code == 0
    assert "OFFLINE MODE" in out
    assert "HYPOTHESIS" in out
    assert "Synthesizer" in out and "Skeptic" in out  # both agents ran
    assert "[MOCK]" in out  # mock content is clearly labeled

    reports = list((tmp_path / "reports").glob("discovery_*.md"))
    assert len(reports) == 1
    report_text = reports[0].read_text(encoding="utf-8")
    assert "# Synapse Discovery Report" in report_text
    assert "| synthesizer |" in report_text and "| skeptic |" in report_text


def test_ingest_requires_query():
    with pytest.raises(SystemExit):
        cli.main(["ingest"])  # argparse error -> SystemExit(2)


def test_build_requires_source():
    with pytest.raises(SystemExit):
        cli.main(["build"])


# --------------------------------------------------------------------------- #
# Gauntlet hardening: status / seed --persist / ingest / build / discover
# --------------------------------------------------------------------------- #


class FakeNeo4jStore:
    """Context-manager stand-in for Neo4jGraphStore recording upserts."""

    instances: list[FakeNeo4jStore] = []
    healthy = True

    def __init__(self, config=None, driver=None):
        if not self.healthy:
            raise RuntimeError("bolt://down:7687")
        self.entities: list[tuple[list, str]] = []
        self.relationships: list[tuple[list, str]] = []
        self.schema_ensured = False
        FakeNeo4jStore.instances.append(self)

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        return False

    def init_schema(self):
        self.schema_ensured = True

    def upsert_entities(self, entities, provenance):
        self.entities.append((entities, provenance))

    def upsert_relationships(self, relationships, provenance):
        self.relationships.append((relationships, provenance))

    def stats(self):
        return {"backend": "fake", "entities": 11, "relationships": 4}

    def find_structural_bridges(self, limit=8):
        return []


class FakeVectorStore:
    def __init__(self):
        self.chunk_batches: list[int] = []

    @classmethod
    def from_settings(cls, settings, embedder=None):
        return cls()

    def upsert_chunks(self, chunks):
        self.chunk_batches.append(len(chunks))
        return len(chunks)

    def count(self):
        return sum(self.chunk_batches)


def _install_fake_stores(monkeypatch):
    from src.graph import neo4j_driver
    from src.graph import vector_store as vector_store_module

    monkeypatch.setattr(neo4j_driver, "Neo4jGraphStore", FakeNeo4jStore)
    monkeypatch.setattr(
        vector_store_module.SynapseVectorStore,
        "from_settings",
        FakeVectorStore.from_settings,
    )


def test_seed_persist_writes_live_stores(monkeypatch, capsys):
    _install_fake_stores(monkeypatch)
    FakeNeo4jStore.instances.clear()

    assert cli.main(["seed", "--persist"]) == 0

    store = FakeNeo4jStore.instances[-1]
    assert store.schema_ensured
    assert len(store.entities) == len(store.relationships) > 0  # one batch per demo paper
    out = capsys.readouterr().out
    assert '"entities": 11' in out
    assert "vector points:" in out


def test_cmd_status_reports_all_unreachable(monkeypatch, capsys):
    import httpx

    def raise_runtime(*_a, **_kw):
        raise RuntimeError("no qdrant")

    def raise_connect(*_a, **_kw):
        raise httpx.ConnectError("refused")

    FakeNeo4jStore.healthy = False
    try:
        monkeypatch.setattr("src.cli._count_vectors", raise_runtime)
        monkeypatch.setattr(httpx, "get", raise_connect)
        assert cli.main(["status"]) == 0
    finally:
        FakeNeo4jStore.healthy = True

    out = capsys.readouterr().out
    assert out.count("UNREACHABLE") == 3
    assert "RuntimeError" in out and "ConnectError" in out


def test_cmd_status_reports_healthy_backends(monkeypatch, capsys):
    import httpx

    class FakeResponse:
        def json(self):
            return {"data": [{"id": f"model-{i}"} for i in range(8)]}

    _install_fake_stores(monkeypatch)
    monkeypatch.setattr("src.cli._count_vectors", lambda: 42)
    monkeypatch.setattr(httpx, "get", lambda *a, **kw: FakeResponse())

    assert cli.main(["status"]) == 0

    out = capsys.readouterr().out
    assert '"entities": 11' in out
    assert "42 points" in out
    assert "models=[" in out and "model-0" in out


def test_cmd_ingest_forwards_flags(monkeypatch):
    captured = {}

    def fake_producer_main(argv):
        captured["argv"] = argv
        return 7

    monkeypatch.setattr("src.ingestion.kafka_producer.main", fake_producer_main)

    rc = cli.main(
        [
            "ingest",
            "--query",
            "copper",
            "--domain",
            "neuro",
            "--max",
            "5",
            "--spool",
            "--config",
            "c.yaml",
        ]
    )

    assert rc == 7
    assert captured["argv"] == [
        "--sources",
        "arxiv,pubmed,openalex",
        "--query",
        "copper",
        "--domain",
        "neuro",
        "--max",
        "5",
        "--spool",
        "--config",
        "c.yaml",
    ]


def test_cmd_build_forwards_file_and_consume(monkeypatch):
    captured = []

    def fake_ontologist_main(argv):
        captured.append(argv)
        return 0

    monkeypatch.setattr("src.graph.ontologist.main", fake_ontologist_main)

    assert cli.main(["build", "--file", "docs.jsonl", "--limit", "2"]) == 0
    assert cli.main(["build", "--consume", "--config", "c.yaml"]) == 0

    assert captured[0] == ["--file", "docs.jsonl", "--limit", "2"]
    assert captured[1] == ["--consume", "--config", "c.yaml"]


def test_cmd_discover_runs_swarm_and_saves_report(tmp_path, monkeypatch, capsys):
    final_state = {
        "research_goal": "cross-domain bridge",
        "review_score": 8.0,
        "iteration": 1,
        "status": "accepted",
        "hypothesis": "H body text",
        "hypothesis_json": {"title": "Bridged"},
        "causal_chain": ["step a"],
        "critique": "sound",
        "contradictions": [],
        "bridge_candidates": [],
        "cited_entities": [],
        "history": [
            {"agent": "synthesizer", "iteration": 1, "title": "Bridged", "evidence_count": 3},
            {"agent": "skeptic", "iteration": 1, "score": 8.0, "verdict": "ACCEPT"},
        ],
    }

    class FakeApp:
        def invoke(self, state):
            return final_state

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("src.agents.workflow.build_workflow", lambda settings=None: FakeApp())

    assert cli.main(["discover", "--goal", "cross-domain bridge"]) == 0

    out = capsys.readouterr().out
    assert "Final score 8.0/10" in out
    (report,) = list((tmp_path / "reports").glob("discovery_*.md"))
    assert "# Synapse Discovery Report" in report.read_text(encoding="utf-8")


# --------------------------------------------------------------------------- #
# Gauntlet survivors: trace branches, elapsed timing, missing hypothesis_json
# --------------------------------------------------------------------------- #


def test_print_trace_renders_synthesizer_and_skeptic_branches(capsys):
    cli._print_trace(
        {
            "history": [
                {"agent": "synthesizer", "iteration": 1, "title": "Draft A"},
                {
                    "agent": "synthesizer",
                    "iteration": 2,
                    "title": "Draft B",
                    "addressing_critique": True,
                },
                {"agent": "skeptic", "iteration": 2, "score": 6.5, "verdict": "REVISE"},
            ]
        }
    )
    out = capsys.readouterr().out
    assert "draft 'Draft A'" in out
    assert "draft 'Draft B' (revising after critique)" in out
    assert "score 6.5 (REVISE)" in out


def test_demo_reports_elapsed_and_tolerates_missing_hypothesis_json(tmp_path, monkeypatch, capsys):
    final_state = {
        "research_goal": "g",
        "review_score": 7.0,
        "iteration": 1,
        "status": "accepted",
        "hypothesis": "",
        "causal_chain": [],
        "critique": "",
        "contradictions": [],
        "bridge_candidates": [],
        "cited_entities": [],
        "history": [],
        # deliberately NO hypothesis_json -> the title must render as "-"
    }

    class FakeApp:
        def invoke(self, state):
            return final_state

    ticks = iter([100.0, 102.5])
    monkeypatch.setattr(cli.time, "monotonic", lambda: next(ticks))
    monkeypatch.chdir(tmp_path)
    # cmd_demo lazy-imports build_workflow, so patching the module attr works.
    monkeypatch.setattr("src.agents.workflow.build_workflow", lambda **_: FakeApp())

    assert cli.main(["demo", "--goal", "g"]) == 0

    out = capsys.readouterr().out
    assert "HYPOTHESIS (7.0/10): -" in out  # {} default renders a dash, not a crash
    assert "(none)" in out  # empty hypothesis statement placeholder
    assert "\nNone\n" not in out

    (report,) = list((tmp_path / "reports").glob("discovery_*.md"))
    assert "**Elapsed:** 2.5s" in report.read_text(encoding="utf-8")


def test_discover_reports_elapsed_from_monotonic_clock(tmp_path, monkeypatch, capsys):
    final_state = {
        "research_goal": "g",
        "review_score": 8.0,
        "iteration": 1,
        "status": "accepted",
        "hypothesis": "H body text",
        "hypothesis_json": {"title": "Bridged"},
        "causal_chain": ["step a"],
        "critique": "sound",
        "contradictions": [],
        "bridge_candidates": [],
        "cited_entities": [],
        "history": [],
    }

    class FakeApp:
        def invoke(self, state):
            return final_state

    ticks = iter([500.0, 503.75])
    monkeypatch.setattr(cli.time, "monotonic", lambda: next(ticks))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("src.agents.workflow.build_workflow", lambda settings=None: FakeApp())

    assert cli.main(["discover", "--goal", "g"]) == 0

    (report,) = list((tmp_path / "reports").glob("discovery_*.md"))
    assert "**Elapsed:** 3.8s" in report.read_text(encoding="utf-8")


def test_discover_json_flag_writes_parseable_report(tmp_path, monkeypatch, capsys):
    final_state = {
        "research_goal": "cross-domain bridge",
        "review_score": 8.0,
        "iteration": 2,
        "status": "accepted",
        "hypothesis": "H body text",
        "hypothesis_json": {"title": "Bridged"},
        "causal_chain": ["a", "b"],
        "cited_entities": ["copper"],
        "critique": "sound",
        "contradictions": [{"severity": "high", "claim": "A causes B"}],
        "bridge_candidates": [
            "- alzheimer ~~~ curcumin (via: inflammation)",
            "- graphene ~~~ drug-delivery (via: surface area)",
        ],
        "history": [
            {"agent": "synthesizer", "iteration": 1},
            {"agent": "skeptic", "iteration": 2},
        ],
    }

    class FakeApp:
        def invoke(self, state):
            return final_state

    ticks = iter([100.0, 101.5])
    monkeypatch.setattr(cli.time, "monotonic", lambda: next(ticks))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("src.agents.workflow.build_workflow", lambda settings=None: FakeApp())

    assert cli.main(["discover", "--goal", "cross-domain bridge", "--json"]) == 0

    out = capsys.readouterr().out
    assert "discovery_" in out and ".json" in out

    (json_report,) = list((tmp_path / "reports").glob("discovery_*.json"))
    assert not list((tmp_path / "reports").glob("discovery_*.md"))

    payload = json.loads(json_report.read_text(encoding="utf-8"))
    assert payload["research_goal"] == "cross-domain bridge"
    assert payload["review_score"] == 8.0
    assert payload["status"] == "accepted"
    assert payload["iteration"] == 2
    assert payload["elapsed_seconds"] == 1.5
    assert payload["hypothesis_json"] == {"title": "Bridged"}
    assert payload["contradictions"] == [{"severity": "high", "claim": "A causes B"}]
    assert len(payload["bridge_candidates"]) == 2
    assert len(payload["history"]) == 2
