"""The Synthesizer Agent — hypothesis generation node.

Each iteration it:
1. Pulls structural-hole candidates (cross-domain entity pairs joined through
   intermediates) from the knowledge graph.
2. Retrieves supporting text chunks from the vector store for the chosen
   bridge's endpoints and intermediates.
3. Asks the LLM to articulate a mechanistic, falsifiable, cross-domain
   hypothesis — addressing the Skeptic's prior critique when revising.
"""

from __future__ import annotations

import logging

from src.agents.state import AgentState
from src.config import DiscoveryConfig
from src.graph.base import BridgeCandidate, GraphStore
from src.graph.vector_store import SearchHit, SynapseVectorStore
from src.models.prompts import SYNTHESIS_PROMPT
from src.models.vllm_client import BaseLLM, invoke_structured

logger = logging.getLogger(__name__)

MAX_EVIDENCE_LINES = 12


class SynthesizerAgent:
    def __init__(
        self,
        llm: BaseLLM,
        graph: GraphStore,
        vectors: SynapseVectorStore,
        config: DiscoveryConfig | None = None,
    ) -> None:
        self._llm = llm
        self._graph = graph
        self._vectors = vectors
        self._config = config or DiscoveryConfig()

    def __call__(self, state: AgentState) -> dict:
        iteration = int(state.get("iteration", 0)) + 1
        goal = state["research_goal"]

        bridges = self._graph.find_structural_bridges(limit=self._config.bridge_limit)
        focus = self._pick_focus(bridges, state, iteration)
        evidence = self._gather_evidence(focus, goal)

        feedback_block = self._render_feedback(state.get("critique"))
        prompt = SYNTHESIS_PROMPT.substitute(
            goal=goal,
            bridges="\n".join(b.format() for b in bridges) or "(no bridges yet - rely on evidence)",
            focus_pair=focus.format() if focus else "(none)",
            evidence="\n".join(evidence) or "(none retrieved)",
            feedback_block=feedback_block,
        )
        data = invoke_structured(self._llm, prompt, label=f"synthesizer:iter{iteration}")
        return self._result_updates(
            data, bridges=bridges, focus=focus, evidence=evidence, iteration=iteration, state=state
        )

    # -- internals -------------------------------------------------------------

    def _result_updates(
        self,
        data: dict,
        *,
        bridges: list,
        focus: BridgeCandidate | None,
        evidence: list[str],
        iteration: int,
        state: AgentState,
    ) -> dict:
        """Project one LLM synthesis reply into the LangGraph state update."""
        statement = str(data.get("hypothesis_statement", "")).strip()
        return {
            "iteration": iteration,
            "bridge_candidates": [b.format() for b in bridges],
            "evidence": evidence,
            "hypothesis": statement,
            "hypothesis_json": data,
            "causal_chain": [str(step) for step in data.get("causal_chain", [])],
            "cited_entities": [str(name) for name in data.get("cited_entities", [])][:10],
            "status": "refining",
            "bridge_rationale": self._bridge_rationale(focus),
            "history": [
                {
                    "agent": "synthesizer",
                    "iteration": iteration,
                    "title": data.get("title", ""),
                    "bridge": focus.format() if focus else None,
                    "evidence_count": len(evidence),
                    "addressing_critique": bool(state.get("critique")),
                }
            ],
        }

    @staticmethod
    def _bridge_rationale(focus: BridgeCandidate | None) -> dict:
        """Structural-hole justification for the chosen focus pair (report section)."""
        if focus is None:
            return {
                "focus_pair": None,
                "shared_intermediates": 0,
                "rationale": (
                    "No structural hole available; synthesis driven by vector evidence only."
                ),
            }
        intermediates = ", ".join(focus.intermediates[:4]) or "none"
        return {
            "focus_pair": focus.format(),
            "shared_intermediates": focus.shared_intermediates,
            "rationale": (
                f"{focus.entity_a} ({focus.domain_a}) and {focus.entity_b} ({focus.domain_b}) "
                f"share {focus.shared_intermediates} intermediate(s) ({intermediates}) yet have "
                "no direct relation in the literature — a structural hole worth bridging."
            ),
        }

    def _pick_focus(
        self, bridges: list, state: AgentState, iteration: int
    ) -> BridgeCandidate | None:
        """Rotate through bridges; after a critique, prefer one mentioned in the feedback."""
        if not bridges:
            return None
        critique_text = f"{state.get('critique', '')} {state.get('cited_entities', [])}".lower()
        if state.get("critique"):
            for bridge in bridges:
                if (
                    bridge.entity_a.lower() in critique_text
                    or bridge.entity_b.lower() in critique_text
                ):
                    return bridge
        return bridges[(iteration - 1) % len(bridges)]

    def _gather_evidence(self, focus, goal: str) -> list[str]:
        queries = []
        if focus is not None:
            queries.extend([focus.entity_a, focus.entity_b, *focus.intermediates[:2]])
        else:
            queries.append(goal)

        hits: list[SearchHit] = []
        seen_keys: set[tuple] = set()
        for query_text in queries:
            for hit in self._vectors.search(query_text, k=self._config.evidence_top_k):
                key = (
                    hit.metadata.get("paper_id"),
                    hit.metadata.get("chunk_index"),
                )
                if key in seen_keys:
                    continue
                seen_keys.add(key)
                hits.append(hit)
        return [hit.format() for hit in hits[:MAX_EVIDENCE_LINES]]

    @staticmethod
    def _render_feedback(critique: str | None) -> str:
        if not critique:
            return "This is your first draft - no reviewer feedback yet."
        return f"PREVIOUS SKEPTIC CRITIQUE - you MUST address every point:\n{critique}"
