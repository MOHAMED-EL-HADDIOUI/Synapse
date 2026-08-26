"""Shared graph state for the Synthesizer <-> Skeptic discovery loop.

``history`` accumulates across iterations via ``operator.add`` (LangGraph
reducer); every other key is last-write-wins, so nodes return partial dicts
and the graph merges them.
"""

from __future__ import annotations

import operator
from typing import Annotated, Any, TypedDict


class AgentState(TypedDict, total=False):
    # inputs
    research_goal: str

    # synthesizer outputs
    bridge_candidates: list[str]
    evidence: list[str]
    hypothesis: str | None
    hypothesis_json: dict[str, Any] | None
    causal_chain: list[str]
    cited_entities: list[str]

    # skeptic outputs
    critique: str | None
    review_score: float
    contradictions: list[dict]

    # loop control
    iteration: int
    max_iterations: int
    status: str  # "refining" | "accepted" | "max_iterations_reached"

    # synthesizer's structural-hole justification for the chosen focus pair
    bridge_rationale: dict[str, Any]

    # full audit trail (appended, never overwritten)
    history: Annotated[list[dict[str, Any]], operator.add]


def initial_state(research_goal: str, max_iterations: int | None = None) -> AgentState:
    """Complete starting state (every key present -> predictable downstream access)."""
    return {
        "research_goal": research_goal,
        "bridge_candidates": [],
        "evidence": [],
        "hypothesis": None,
        "hypothesis_json": None,
        "causal_chain": [],
        "cited_entities": [],
        "critique": None,
        "review_score": 0.0,
        "contradictions": [],
        "iteration": 0,
        "max_iterations": int(max_iterations or 4),
        "status": "refining",
        "bridge_rationale": {},
        "history": [],
    }
