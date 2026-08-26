"""The LangGraph discovery workflow — Synthesizer <-> Skeptic until consensus.

Graph shape::

    START -> synthesizer -> skeptic -> [score >= threshold ? END : synthesizer]
                              (with a hard iteration cap so the loop can never
                               spin forever on a stubborn model)

Run it::

    python -m src.agents.workflow --goal "Find non-drug treatments for Alzheimer's
        using material-science principles" --max-iterations 4
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from langgraph.graph import END, StateGraph

from src.agents.skeptic import SkepticAgent
from src.agents.state import AgentState, initial_state
from src.agents.synthesizer import SynthesizerAgent
from src.config import Settings, configure_logging, get_settings

logger = logging.getLogger(__name__)


def should_continue(state: AgentState) -> str:
    """Skeptic's conditional edge: refine below threshold, accept at/above it.

    The hard ``max_iterations`` cap is the safety valve that keeps an
    unappeasable model from looping forever.
    """
    if state.get("review_score", 0.0) >= _accept_threshold():
        return "accept"
    if state.get("iteration", 0) >= (state.get("max_iterations") or 4):
        return "max_iterations"
    return "refine"


_ACCEPT_THRESHOLD_HOLDER: dict[str, float] = {"value": 7.0}


def set_threshold(value: float) -> None:
    _ACCEPT_THRESHOLD_HOLDER["value"] = value


def _accept_threshold() -> float:
    return _ACCEPT_THRESHOLD_HOLDER["value"]


def _resolve_dependencies(llm: Any, graph_store: Any, vectors: Any, settings: Settings) -> tuple:
    """Wire real stores (MockLLM/vLLM per config) for anything not injected."""
    if llm is None:
        from src.models.vllm_client import get_llm

        llm = get_llm(settings)
    if graph_store is None:
        from src.graph.neo4j_driver import Neo4jGraphStore

        graph_store = Neo4jGraphStore(settings.neo4j)
    if vectors is None:
        from src.graph.vector_store import SynapseVectorStore

        vectors = SynapseVectorStore.from_settings(settings)
    return llm, graph_store, vectors


def build_workflow(
    llm: Any = None,
    graph_store: Any = None,
    vectors: Any = None,
    settings: Settings | None = None,
):
    """Compile the swarm. All dependencies injectable for tests; defaults wire real stores."""
    settings = settings or get_settings()
    set_threshold(settings.discovery.accept_threshold)

    llm, graph_store, vectors = _resolve_dependencies(llm, graph_store, vectors, settings)

    synthesizer = SynthesizerAgent(
        llm=llm, graph=graph_store, vectors=vectors, config=settings.discovery
    )
    skeptic = SkepticAgent(llm=llm, vectors=vectors, config=settings.discovery)

    workflow = StateGraph(AgentState)
    workflow.add_node("synthesizer", synthesizer)
    workflow.add_node("skeptic", skeptic)
    workflow.set_entry_point("synthesizer")
    workflow.add_edge("synthesizer", "skeptic")
    workflow.add_conditional_edges(
        "skeptic",
        should_continue,
        {
            "refine": "synthesizer",
            "accept": END,
            "max_iterations": END,
        },
    )
    return workflow.compile()


# --------------------------------------------------------------------------- #
# Reporting
# --------------------------------------------------------------------------- #


def _contradiction_bullets(contradictions: list) -> list[str]:
    if not contradictions:
        return ["- none flagged"]
    return [
        f"- [{flag.get('severity', '?')}] {flag.get('claim', '?')} — conflicts with: "
        f"{flag.get('conflicting_evidence', '?')}"
        for flag in contradictions
    ]


def _bridge_section_lines(bridge_lines: list[str]) -> list[str]:
    if bridge_lines:
        return bridge_lines
    return ["- (graph too sparse; evidence-only synthesis)"]


def _trace_row(entry: dict) -> str:
    if entry.get("agent") == "synthesizer":
        detail = (
            f"draft '{entry.get('title', '')}' ({entry.get('evidence_count', 0)} evidence chunks)"
        )
        if entry.get("bridge"):
            detail += f", focus {entry['bridge'].splitlines()[0].lstrip('- ')}"
        if entry.get("addressing_critique"):
            detail += ", revising after critique"
    else:
        detail = f"score {entry.get('score', 0):.1f} ({entry.get('verdict', '?')})"
        if entry.get("critique_excerpt"):
            detail += f" — {entry['critique_excerpt']}"
    return f"| {entry.get('iteration', '?')} | {entry['agent']} | {detail} |"


def _trace_table(history: list) -> list[str]:
    rows = ["| iter | agent | detail |", "|---|---|---|"]
    rows.extend(_trace_row(entry) for entry in history)
    return rows


def _header_block(final_state: AgentState, elapsed_seconds: float) -> list[str]:
    return [
        "# Synapse Discovery Report",
        "",
        f"- **Research goal:** {final_state['research_goal']}",
        f"- **Final confidence:** {final_state.get('review_score', 0.0):.1f}/10",
        f"- **Iterations:** {final_state.get('iteration', 0)} "
        f"(status: {final_state.get('status', 'accepted')})",
        f"- **Elapsed:** {elapsed_seconds:.1f}s",
        f"- **Generated:** {datetime.now(UTC).isoformat(timespec='seconds')}",
    ]


def _hypothesis_block(final_state: AgentState) -> list[str]:
    hypothesis_json = final_state.get("hypothesis_json") or {}
    cited = ", ".join(final_state.get("cited_entities", [])) or "-"
    causal_chain = [f"{i}. {step}" for i, step in enumerate(final_state.get("causal_chain", []), 1)]
    return [
        f"## Hypothesis — {hypothesis_json.get('title', 'Untitled')}",
        "",
        str(final_state.get("hypothesis") or "").strip(),
        "",
        "### Causal chain",
        *causal_chain,
        "",
        f"**Novelty argument:** {hypothesis_json.get('novelty_argument', '-')}",
        "",
        f"**Validation experiment:** {hypothesis_json.get('validation_experiment', '-')}",
        "",
        f"**Risks:** {hypothesis_json.get('risks', '-')}",
        "",
        f"**Cited entities:** {cited}",
    ]


def _evidence_block(final_state: AgentState) -> list[str]:
    """Cited evidence chunks backing the hypothesis (paper id/title + snippet)."""
    evidence = final_state.get("evidence") or []
    if not evidence:
        return ["(no evidence retrieved)"]
    return [f"- {line}" for line in evidence]


def format_report(final_state: AgentState, elapsed_seconds: float) -> str:
    lines = _header_block(final_state, elapsed_seconds)
    lines += [""] + _hypothesis_block(final_state)
    lines += [
        "",
        "### Supporting evidence",
        "",
        *_evidence_block(final_state),
        "",
        "### Skeptic critique (final)",
        "",
        str(final_state.get("critique") or "-"),
        "",
        "### Contradiction flags",
    ]
    lines += _contradiction_bullets(final_state.get("contradictions") or [])
    lines += ["", "### Structural-hole bridges considered"]
    lines += _bridge_section_lines(final_state.get("bridge_candidates") or [])
    lines += ["", "### Bridge rationale", ""]
    rationale = final_state.get("bridge_rationale") or {}
    lines.append(str(rationale.get("rationale") or "-"))
    lines += ["", "### Agent trace", ""]
    lines += _trace_table(final_state.get("history", []))
    return "\n".join(lines)


def _state_value(final_state: AgentState, key: str, default):
    """State field tolerating None/missing so JSON never emits null."""
    return final_state.get(key) or default


def format_report_json(final_state: AgentState, elapsed_seconds: float) -> str:
    """Machine-readable sibling of :func:`format_report` (stable key set)."""
    payload = {
        "research_goal": _state_value(final_state, "research_goal", ""),
        "status": _state_value(final_state, "status", ""),
        "review_score": float(final_state.get("review_score", 0.0)),
        "iteration": int(final_state.get("iteration", 0)),
        "elapsed_seconds": round(elapsed_seconds, 3),
        "hypothesis": _state_value(final_state, "hypothesis", ""),
        "hypothesis_json": _state_value(final_state, "hypothesis_json", {}),
        "causal_chain": list(_state_value(final_state, "causal_chain", [])),
        "cited_entities": list(_state_value(final_state, "cited_entities", [])),
        "critique": _state_value(final_state, "critique", ""),
        "contradictions": list(_state_value(final_state, "contradictions", [])),
        "bridge_candidates": list(_state_value(final_state, "bridge_candidates", [])),
        "bridge_rationale": _state_value(final_state, "bridge_rationale", {}),
        "evidence": list(_state_value(final_state, "evidence", [])),
        "history": list(_state_value(final_state, "history", [])),
    }
    return json.dumps(payload, indent=2)


def save_report(
    final_state: AgentState, elapsed_seconds: float, report_dir: Path, *, as_json: bool = False
) -> Path:
    report_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
    renderer = format_report_json if as_json else format_report
    extension = ".json" if as_json else ".md"
    path = report_dir / f"discovery_{stamp}{extension}"
    path.write_text(renderer(final_state, elapsed_seconds), encoding="utf-8")
    return path


# --------------------------------------------------------------------------- #
# CLI entry point
# --------------------------------------------------------------------------- #


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m src.agents.workflow")
    parser.add_argument("--goal", required=True, help="the research goal to pursue")
    parser.add_argument("--max-iterations", type=int, default=None)
    parser.add_argument("--config", default=None, help="path to settings.yaml")
    parser.add_argument("--report-dir", default="reports")
    args = parser.parse_args(argv)

    settings = get_settings(args.config, refresh=True)
    configure_logging(settings)
    max_iterations = args.max_iterations or settings.discovery.max_iterations

    app = build_workflow(settings=settings)
    started = time.monotonic()
    final_state: AgentState = app.invoke(initial_state(args.goal, max_iterations=max_iterations))
    elapsed = time.monotonic() - started

    print("\n" + "=" * 72)
    print(f"FINAL HYPOTHESIS  ({final_state.get('review_score', 0.0):.1f}/10)")
    print("=" * 72)
    print(json.dumps(final_state.get("hypothesis_json") or {}, indent=2))
    print("-" * 72)
    print(final_state.get("critique") or "")
    report_path = save_report(final_state, elapsed, Path(args.report_dir))
    print(f"\nReport saved to: {report_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
