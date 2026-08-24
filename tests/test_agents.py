"""The discovery loop: Synthesizer node, Skeptic node, routing, end-to-end graph."""

from __future__ import annotations

import json

import pytest

from src.agents.skeptic import SkepticAgent
from src.agents.state import initial_state
from src.agents.synthesizer import SynthesizerAgent
from src.agents.workflow import (
    build_workflow,
    format_report,
    format_report_json,
    save_report,
    set_threshold,
    should_continue,
)
from src.models.vllm_client import MockLLM

# --------------------------------------------------------------------------- #
# Routing logic
# --------------------------------------------------------------------------- #


def test_routing_accept_above_threshold():
    set_threshold(7.0)
    assert should_continue({"review_score": 7.0, "iteration": 1}) == "accept"
    assert should_continue({"review_score": 9.5, "iteration": 3}) == "accept"


def test_routing_refine_below_threshold():
    assert should_continue({"review_score": 6.9, "iteration": 1, "max_iterations": 4}) == "refine"


def test_routing_hard_stop_at_max_iterations():
    state = {"review_score": 6.0, "iteration": 4, "max_iterations": 4}
    assert should_continue(state) == "max_iterations"


# --------------------------------------------------------------------------- #
# Synthesizer node (offline demo corpus)
# --------------------------------------------------------------------------- #


def test_synthesizer_produces_hypothesis(seeded, mock_llm):
    graph, vectors = seeded
    agent = SynthesizerAgent(llm=mock_llm, graph=graph, vectors=vectors)

    updates = agent(initial_state("Connect materials science to Alzheimer's treatment"))
    assert updates["iteration"] == 1
    assert updates["hypothesis"], "statement must be non-empty"
    assert updates["hypothesis_json"]["causal_chain"]
    assert updates["bridge_candidates"], "seeded corpus must surface bridges"
    # evidence lines carry the [EVIDENCE] contract used by prompts/tests
    assert all(line.startswith("[EVIDENCE]") for line in updates["evidence"])
    history_entry = updates["history"][0]
    assert history_entry["agent"] == "synthesizer" and not history_entry["addressing_critique"]


def test_synthesizer_addresses_prior_critique(seeded, mock_llm):
    graph, vectors = seeded
    agent = SynthesizerAgent(llm=mock_llm, graph=graph, vectors=vectors)

    state = initial_state("goal")
    state.update(agent(state))
    state["critique"] = "Please justify why Copper is mechanistically relevant."

    updates = agent(state)
    assert updates["history"][0]["addressing_critique"] is True
    assert "PREVIOUS SKEPTIC CRITIQUE" in mock_llm.calls[-1]


# --------------------------------------------------------------------------- #
# Skeptic node
# --------------------------------------------------------------------------- #

REVIEW_ACCEPT = json.dumps(
    {
        "score": 8.2,
        "verdict": "ACCEPT",
        "critique": "solid",
        "flaws": [],
        "improvements": [],
        "contradiction_flags": [],
    }
)
REVIEW_REFINE = json.dumps(
    {
        "score": 5.0,
        "verdict": "REVISE",
        "critique": "mechanism is hand-wavy",
        "flaws": ["no dose-response argument"],
        "improvements": ["add a binding-affinity experiment"],
        "contradiction_flags": [
            {"claim": "safe", "conflicting_evidence": "toxicity study", "severity": "medium"}
        ],
    }
)


def _state_after_synth(seeded, mock_llm):
    graph, vectors = seeded
    synth = SynthesizerAgent(llm=mock_llm, graph=graph, vectors=vectors)
    state = initial_state("test goal", max_iterations=3)
    state.update(synth(state))
    return state, SkepticAgent(llm=mock_llm, vectors=vectors)


def test_skeptic_accepts_good_hypothesis(seeded, mock_llm):
    state, skeptic = _state_after_synth(seeded, mock_llm)  # synthesizer consumes dynamic replies
    mock_llm.script = [REVIEW_ACCEPT]  # then queue the review

    updates = skeptic(state)
    assert updates["review_score"] == 8.2
    assert updates["contradictions"] == []


def test_skeptic_refine_feedback_is_actionable(seeded, mock_llm):
    state, skeptic = _state_after_synth(seeded, mock_llm)
    mock_llm.script = [REVIEW_REFINE]

    updates = skeptic(state)
    assert updates["review_score"] < 7.0
    assert "- Flaw: no dose-response argument" in updates["critique"]
    assert "- Fix: add a binding-affinity experiment" in updates["critique"]
    assert len(updates["contradictions"]) == 1


def test_skeptic_reject_verdict_caps_score(seeded, mock_llm):
    reject = REVIEW_ACCEPT.replace('"verdict": "ACCEPT"', '"verdict": "REJECT"')
    state, skeptic = _state_after_synth(seeded, mock_llm)
    mock_llm.script = [reject]

    updates = skeptic(state)
    assert updates["review_score"] < 7.0  # REJECT overrides an inflated score


def test_skeptic_fails_closed_on_garbage_review(seeded, mock_llm):
    _, vectors = seeded
    state, _ = _state_after_synth(seeded, mock_llm)
    garbage_llm = MockLLM(script=["garbage", "garbage", "garbage"])
    skeptic = SkepticAgent(llm=garbage_llm, vectors=vectors)

    updates = skeptic(state)
    assert updates["review_score"] < 7.0  # unparseable review must never auto-accept
    assert "could not be parsed" in updates["critique"]


# --------------------------------------------------------------------------- #
# Full LangGraph workflow
# --------------------------------------------------------------------------- #


def test_workflow_converges_in_one_pass_offline(seeded):
    graph, vectors = seeded
    app = build_workflow(
        llm=MockLLM(),
        graph_store=graph,
        vectors=vectors,
        settings=_settings_with(threshold=7.0, max_iterations=4),
    )
    final_state = app.invoke(initial_state("Alzheimer's meets materials science"))

    agents_seen = [entry["agent"] for entry in final_state["history"]]
    assert agents_seen == ["synthesizer", "skeptic"]  # accepted on first pass
    assert final_state["review_score"] >= 7.0
    assert final_state["hypothesis"]
    assert final_state["iteration"] == 1


def test_workflow_loops_until_accepted(seeded):
    graph, vectors = seeded
    # Round 1: synthesizer draft -> skeptic REVISE(5.0); round 2: draft -> ACCEPT(7.5).
    mock = MockLLM()
    mock.script = [
        _synth_reply_placeholder(),
        REVIEW_REFINE,  # iteration 1 -> refine
        _synth_reply_placeholder(),
        REVIEW_ACCEPT_75,  # iteration 2 -> accept
    ]
    app = build_workflow(
        llm=mock,
        graph_store=graph,
        vectors=vectors,
        settings=_settings_with(threshold=7.0, max_iterations=4),
    )
    final_state = app.invoke(initial_state("looping goal", max_iterations=4))

    agents_seen = [entry["agent"] for entry in final_state["history"]]
    assert agents_seen == ["synthesizer", "skeptic", "synthesizer", "skeptic"]
    assert final_state["review_score"] == pytest.approx(7.5)
    assert final_state["iteration"] == 2


def test_workflow_hard_stops_at_max_iterations(seeded):
    graph, vectors = seeded
    # Exactly (synth, skeptic) x 3 rounds of scripted replies.
    mock = MockLLM(script=[_synth_reply_placeholder(), REVIEW_REFINE] * 3)
    app = build_workflow(
        llm=mock,
        graph_store=graph,
        vectors=vectors,
        settings=_settings_with(threshold=7.0, max_iterations=3),
    )
    final_state = app.invoke(initial_state("stubborn goal", max_iterations=3))

    assert final_state["iteration"] == 3  # capped, infinite loop impossible
    assert final_state["review_score"] < 7.0
    assert len(final_state["history"]) == 6  # 3 x (synth + skeptic)


def test_format_report_renders_markdown(seeded):
    graph, vectors = seeded
    app = build_workflow(
        llm=MockLLM(),
        graph_store=graph,
        vectors=vectors,
        settings=_settings_with(threshold=7.0, max_iterations=2),
    )
    final_state = app.invoke(initial_state("report goal", max_iterations=2))

    report = format_report(final_state, elapsed_seconds=1.23)
    assert report.startswith("# Synapse Discovery Report")
    assert "## Hypothesis" in report
    assert "| synthesizer |" in report or "| skeptic |" in report
    assert "report goal" in report


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #


def _settings_with(threshold: float, max_iterations: int):
    from src.config import Settings

    settings = Settings()
    settings.discovery.accept_threshold = threshold
    settings.discovery.max_iterations = max_iterations
    return settings


def _synth_reply_placeholder() -> str:
    """Minimal schema-valid synthesizer reply; content comes from MockLLM's dynamic path."""
    return json.dumps(
        {
            "title": "Draft hypothesis",
            "hypothesis_statement": "[TEST] Copper chelation drives Amyloid-beta aggregation.",
            "causal_chain": ["step one", "step two"],
            "cited_entities": ["Copper", "Amyloid-beta"],
            "novelty_argument": "cross-domain",
            "validation_experiment": "in vitro aggregation assay",
            "risks": "mock data",
        }
    )


REVIEW_ACCEPT_75 = json.dumps(
    {
        "score": 7.5,
        "verdict": "ACCEPT",
        "critique": "good enough for CI",
        "flaws": [],
        "improvements": [],
        "contradiction_flags": [],
    }
)


# --------------------------------------------------------------------------- #
# Gauntlet hardening: uncovered branches
# --------------------------------------------------------------------------- #


def test_skeptic_fail_closed_without_hypothesis(seeded, mock_llm):
    _, vectors = seeded
    skeptic = SkepticAgent(llm=mock_llm, vectors=vectors)
    state = initial_state("a goal with nothing drafted yet")

    updates = skeptic(state)  # no hypothesis in state -> conservative forced revise
    assert updates["review_score"] == 0.0
    assert "Review blocked" in updates["critique"]
    assert updates["history"][0]["verdict"] == "REVISE"
    assert mock_llm.calls == []  # never even asked the model


def test_skeptic_non_numeric_score_fails_closed(seeded, mock_llm):
    _, vectors = seeded
    state, _ = _state_after_synth(seeded, mock_llm)
    bad_score_llm = MockLLM(script=[json.dumps({"score": "excellent", "verdict": "ACCEPT"})] * 3)
    skeptic = SkepticAgent(llm=bad_score_llm, vectors=vectors)

    updates = skeptic(state)
    assert updates["review_score"] < 7.0  # unparseable score must never auto-accept
    assert "could not be parsed" in updates["critique"]


def test_skeptic_lowercase_verdict_still_caps(seeded, mock_llm):
    _, vectors = seeded
    state, _ = _state_after_synth(seeded, mock_llm)
    sneaky = REVIEW_ACCEPT_75.replace('"ACCEPT"', '"reject"')
    mock_llm.script = [sneaky]

    updates = SkepticAgent(llm=mock_llm, vectors=vectors)(state)
    assert updates["history"][0]["verdict"] == "REJECT"  # normalized to upper
    assert updates["review_score"] < 7.0


def test_skeptic_clamps_out_of_range_scores(seeded, mock_llm):
    _, vectors = seeded
    state, _ = _state_after_synth(seeded, mock_llm)
    mock_llm.script = [REVIEW_ACCEPT.replace('"score": 8.2', '"score": 42.0')]

    updates = SkepticAgent(llm=mock_llm, vectors=vectors)(state)
    assert updates["review_score"] == 10.0


def test_skeptic_contradiction_scan_dedupes_and_marks_sources(vectors, mock_llm):
    from src.graph.vector_store import Chunk

    vectors.upsert_chunks(
        [
            Chunk(
                text="Zinc linker chemistry destabilizes membranes.",
                paper_id="p-zinc",
                title="zinc link study",
                domain="chemistry",
                chunk_index=0,
            ),
            Chunk(
                text="Ceramic sintering improves heat shields.",
                paper_id="p-ceramic",
                title="Unrelated ceramics",
                domain="materials",
                chunk_index=0,
            ),
        ]
    )
    skeptic = SkepticAgent(llm=mock_llm, vectors=vectors)
    state = initial_state("zinc link", max_iterations=2)
    state["hypothesis"] = (
        "Zinc linkers mediate cross-domain effects relevant to zinc link outcomes."
    )
    state["cited_entities"] = ["Zinc"]

    lines = skeptic._scan_for_contradictions(state)
    assert any("[CITED-SOURCE]" in line for line in lines)  # title contains a query string
    assert any("[CORPUS]" in line for line in lines)
    # six queries over only two chunks: without (paper_id, chunk_index) dedup this
    # would return up to MAX_CONTRADICTION_LINES rows instead of exactly one per chunk
    assert len(lines) == 2


def test_synthesizer_bridgeless_graph_relies_on_evidence(graph, vectors, mock_llm):
    agent = SynthesizerAgent(llm=mock_llm, graph=graph, vectors=vectors)

    updates = agent(initial_state("Connect ceramics to memory formation"))
    assert updates["bridge_candidates"] == []
    assert updates["history"][0]["bridge"] is None
    assert updates["hypothesis"]  # still drafts from goal-only evidence


def test_synthesizer_critique_steers_focus_selection(seeded, mock_llm):
    graph, vectors = seeded
    agent = SynthesizerAgent(llm=mock_llm, graph=graph, vectors=vectors)
    bridges = graph.find_structural_bridges(limit=8)
    assert len(bridges) >= 2, "demo corpus should expose several bridges"

    target = bridges[1]
    state = initial_state("goal")
    state["critique"] = f"justify why {target.entity_b.lower()} matters here"

    assert agent._pick_focus(bridges, state, iteration=1) is target  # beats rotation order


def test_synthesizer_rotation_wraps_around(seeded, mock_llm):
    graph, vectors = seeded
    agent = SynthesizerAgent(llm=mock_llm, graph=graph, vectors=vectors)
    bridges = graph.find_structural_bridges(limit=8)
    state = initial_state("goal")

    picked = [agent._pick_focus(bridges, state, iteration=i) for i in (1, 2, 3)]
    assert picked[0] is bridges[0] and picked[1] is bridges[1]
    assert picked[2] is bridges[(3 - 1) % len(bridges)]


def test_format_report_minimal_and_revising_states():
    from src.agents.workflow import format_report as fmt

    minimal = {
        "research_goal": "g",
        "history": [{"agent": "skeptic", "iteration": 1, "score": 5.0, "verdict": "REVISE"}],
    }
    report = fmt(minimal, elapsed_seconds=0.1)
    assert "- none flagged" in report
    assert "(graph too sparse; evidence-only synthesis)" in report
    assert "| 1 | skeptic | score 5.0 (REVISE) |" in report

    revising = {
        "research_goal": "g",
        "history": [
            {
                "agent": "synthesizer",
                "iteration": 2,
                "title": "T",
                "evidence_count": 3,
                "addressing_critique": True,
            }
        ],
    }
    assert "revising after critique" in fmt(revising, 1.0)


def test_build_workflow_default_wiring_compiles_offline():
    settings = _settings_with(threshold=7.0, max_iterations=4)
    settings.qdrant.local_mode = True  # embedded Qdrant; MockLLM via default provider
    app = build_workflow(settings=settings)
    assert app is not None  # Neo4j driver constructs lazily; no server I/O anywhere


def test_build_workflow_honors_injected_settings(monkeypatch):
    # `settings = settings or get_settings()` must short-circuit: an injected
    # Settings object may never be silently replaced by the global config.
    from src.agents import workflow as workflow_module

    def _no_global_lookup():
        raise AssertionError("get_settings() called despite injected settings")

    monkeypatch.setattr(workflow_module, "get_settings", _no_global_lookup)
    settings = _settings_with(threshold=7.0, max_iterations=4)
    settings.qdrant.local_mode = True
    app = build_workflow(settings=settings)
    assert app is not None


def test_workflow_main_runs_and_saves_report(tmp_path, monkeypatch, capsys):
    from src.agents import workflow as workflow_module

    final_state = {
        "research_goal": "bridge metals to neurology",
        "review_score": 7.5,
        "iteration": 2,
        "status": "accepted",
        "hypothesis": "metal hypothesis",
        "hypothesis_json": {"title": "Metal bridge"},
        "causal_chain": ["s1"],
        "critique": "fine",
        "contradictions": [],
        "bridge_candidates": [],
        "cited_entities": [],
        "history": [],
    }

    class FakeApp:
        def invoke(self, state):
            return final_state

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(workflow_module, "build_workflow", lambda settings=None: FakeApp())

    assert workflow_module.main(["--goal", "bridge metals to neurology"]) == 0
    assert (
        workflow_module.main(["--goal", "bridge metals to neurology", "--max-iterations", "1"]) == 0
    )

    out = capsys.readouterr().out
    assert "FINAL HYPOTHESIS" in out and "Report saved" in out
    reports = list((tmp_path / "reports").glob("discovery_*.md"))
    assert len(reports) >= 1  # same-second invocations share a timestamped filename
    assert "# Synapse Discovery Report" in reports[0].read_text(encoding="utf-8")


# --------------------------------------------------------------------------- #
# Gauntlet survivors: prompt placeholders, fail-closed math, CLI wiring
# --------------------------------------------------------------------------- #


def test_skeptic_prompt_renders_placeholders_for_sparse_state(vectors):
    skeptic = SkepticAgent(llm=MockLLM(), vectors=vectors)
    prompt = skeptic._review_prompt(
        {"research_goal": "g"}, statement="H", iteration=1, contradiction_evidence=[]
    )
    assert prompt.count("(none)") == 2  # causal_chain AND cited_entities placeholders
    assert "(nothing retrieved)" in prompt  # empty contradiction-evidence block


def test_skeptic_fail_closed_score_tracks_accept_threshold(vectors):
    from src.config import DiscoveryConfig

    garbage_llm = MockLLM(script=["garbage", "garbage", "garbage"])
    skeptic = SkepticAgent(
        llm=garbage_llm,
        vectors=vectors,
        config=DiscoveryConfig(accept_threshold=6.5),
    )
    state = initial_state("goal", max_iterations=3)
    state["hypothesis"] = "[TEST] hypothesis under review"

    updates = skeptic(state)

    # Fail-closed cap is threshold-relative, not a hardcoded constant.
    assert updates["review_score"] == pytest.approx(3.5)


def test_contradiction_scan_queries_blank_for_missing_hypothesis(vectors, mock_llm):
    skeptic = SkepticAgent(llm=mock_llm, vectors=vectors)
    seen: list[str] = []

    class RecordingVectors:
        def search(self, query, k):  # noqa: ARG002 - mirrors SynapseVectorStore.search
            seen.append(query)
            return []

    skeptic._vectors = RecordingVectors()

    lines = skeptic._scan_for_contradictions({"research_goal": "alzheimer"})

    assert seen[0] == "alzheimer"
    assert seen[-1] == ""  # missing hypothesis scans "", never the string "None"
    assert lines == []


class _RecordingLLM(MockLLM):
    """MockLLM that keeps every prompt it was handed."""

    def __init__(self) -> None:
        super().__init__()
        self.prompts: list[str] = []

    def invoke(self, prompt, *args, **kwargs):
        self.prompts.append(prompt)
        return super().invoke(prompt, *args, **kwargs)


def test_synthesizer_prompt_placeholders_when_graph_and_vectors_empty(graph, vectors):
    llm = _RecordingLLM()
    synth = SynthesizerAgent(llm=llm, graph=graph, vectors=vectors)

    synth(initial_state("goal", max_iterations=2))

    assert "(no bridges yet - rely on evidence)" in llm.prompts[0]
    assert "(none retrieved)" in llm.prompts[0]


def test_format_report_placeholders_for_missing_optional_fields():
    report = format_report(
        {
            "research_goal": "g",
            "review_score": 7.2,
            "iteration": 1,
            "status": "accepted",
            "history": [],
        },
        elapsed_seconds=1.0,
    )
    assert "**Cited entities:** -" in report  # no cited entities renders a dash
    assert "\n-\n" in report  # missing critique renders a dash
    assert "\nNone\n" not in report  # raw None never leaks into prose


def test_main_uses_settings_default_then_honors_flag(tmp_path, monkeypatch, capsys):
    from src.agents import workflow as workflow_module

    final_state = {
        "research_goal": "bridge metals to neurology",
        "review_score": 7.5,
        "iteration": 1,
        "status": "accepted",
        "hypothesis": "",
        "hypothesis_json": None,
        "causal_chain": [],
        "critique": "final skeptic verdict",
        "contradictions": [],
        "bridge_candidates": [],
        "cited_entities": [],
        "history": [],
    }
    captured: dict = {}

    class RecordingApp:
        def invoke(self, state):
            captured.setdefault("iterations", []).append(state.get("max_iterations"))
            return final_state

    def fake_build(settings=None):
        captured.setdefault("settings", []).append(settings)
        return RecordingApp()

    ticks = iter([100.0, 100.5, 200.0, 200.5])
    monkeypatch.setattr(workflow_module.time, "monotonic", lambda: next(ticks))
    monkeypatch.setattr(workflow_module, "build_workflow", fake_build)

    assert workflow_module.main(["--goal", "g", "--report-dir", str(tmp_path)]) == 0
    assert (
        workflow_module.main(
            ["--goal", "g", "--max-iterations", "2", "--report-dir", str(tmp_path)]
        )
        == 0
    )

    default_run, flagged_run = captured["iterations"]
    expected_default = captured["settings"][0].discovery.max_iterations
    assert default_run == expected_default  # flag absent -> settings default
    assert flagged_run == 2  # explicit flag wins

    out = capsys.readouterr().out
    assert "\n{}\n" in out  # missing hypothesis_json prints an empty object
    assert "final skeptic verdict" in out  # critique reaches stdout verbatim
    assert "\nNone\n" not in out  # missing critique prints blank, never "None"

    bodies = [p.read_text(encoding="utf-8") for p in tmp_path.glob("discovery_*.md")]
    # same-second invocations may share a timestamped filename, so match either report
    assert any("**Elapsed:** 0.5s" in body for body in bodies)


def test_format_report_renders_populated_contradictions_and_bridges():
    state = {
        "research_goal": "g",
        "review_score": 7.0,
        "iteration": 2,
        "status": "accepted",
        "history": [],
        "contradictions": [
            {"severity": "high", "claim": "A causes B", "conflicting_evidence": "paper-9"}
        ],
        "bridge_candidates": ["- alzheimer ~~~ curcumin (via: inflammation)"],
    }
    report = format_report(state, elapsed_seconds=1.0)
    assert "- [high] A causes B — conflicts with: paper-9" in report
    assert "- alzheimer ~~~ curcumin (via: inflammation)" in report
    assert "- none flagged" not in report
    assert "- (graph too sparse; evidence-only synthesis)" not in report


def test_format_report_json_roundtrips_populated_state():
    state = {
        "research_goal": "g",
        "review_score": 8.0,
        "iteration": 2,
        "status": "accepted",
        "hypothesis": "H body",
        "hypothesis_json": {"title": "Bridged"},
        "causal_chain": ["a", "b"],
        "cited_entities": ["copper"],
        "critique": "sound",
        "contradictions": [{"severity": "high", "claim": "A causes B"}],
        "bridge_candidates": ["- alzheimer ~~~ curcumin"],
        "history": [{"agent": "skeptic", "iteration": 2}],
    }
    payload = json.loads(format_report_json(state, elapsed_seconds=2.5))
    assert payload["research_goal"] == "g"
    assert payload["review_score"] == 8.0
    assert payload["iteration"] == 2
    assert payload["status"] == "accepted"
    assert payload["elapsed_seconds"] == 2.5
    assert payload["hypothesis"] == "H body"
    assert payload["hypothesis_json"] == {"title": "Bridged"}
    assert payload["causal_chain"] == ["a", "b"]
    assert payload["cited_entities"] == ["copper"]
    assert payload["critique"] == "sound"
    assert payload["contradictions"] == [{"severity": "high", "claim": "A causes B"}]
    assert payload["bridge_candidates"] == ["- alzheimer ~~~ curcumin"]
    assert payload["history"] == [{"agent": "skeptic", "iteration": 2}]
    assert "null" not in json.dumps(payload)


def test_format_report_json_defaults_on_sparse_state():
    payload = json.loads(format_report_json({}, elapsed_seconds=0.25))
    for key in ("causal_chain", "cited_entities", "contradictions", "bridge_candidates", "history"):
        assert payload[key] == []
    for key in ("research_goal", "status", "hypothesis", "critique"):
        assert payload[key] == ""
    assert payload["hypothesis_json"] == {}
    assert payload["review_score"] == 0.0
    assert payload["iteration"] == 0


def test_save_report_writes_json_or_markdown(tmp_path):
    state = {"research_goal": "g", "contradictions": [{"claim": "x"}]}
    json_path = save_report(state, 1.0, tmp_path / "r", as_json=True)
    assert json_path.suffix == ".json"
    assert json.loads(json_path.read_text(encoding="utf-8"))["contradictions"] == [{"claim": "x"}]

    md_path = save_report(state, 1.0, tmp_path / "r")
    assert md_path.suffix == ".md"
    assert "### Contradiction flags" in md_path.read_text(encoding="utf-8")
