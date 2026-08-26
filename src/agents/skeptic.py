"""The Skeptic Agent — adversarial peer-review node.

Before scoring, it runs an independent **contradiction scan**: vector-searches
the corpus with the hypothesis text and each cited entity, and hands every
retrieved chunk to the LLM as potential counterevidence. Parse failures fail
*safe* — a malformed review yields a conservative score that forces another
refinement round rather than silently accepting the hypothesis.
"""

from __future__ import annotations

import logging

from src.agents.state import AgentState
from src.config import DiscoveryConfig
from src.graph.vector_store import SynapseVectorStore
from src.models.prompts import SKEPTIC_PROMPT
from src.models.vllm_client import BaseLLM, JSONParseError, invoke_structured

logger = logging.getLogger(__name__)

MAX_CONTRADICTION_LINES = 10


class SkepticAgent:
    def __init__(
        self,
        llm: BaseLLM,
        vectors: SynapseVectorStore,
        config: DiscoveryConfig | None = None,
    ) -> None:
        self._llm = llm
        self._vectors = vectors
        self._config = config or DiscoveryConfig()

    def __call__(self, state: AgentState) -> dict:
        iteration = int(state.get("iteration", 1))
        statement = str(state.get("hypothesis") or "").strip()

        if not statement:
            return self._fail_closed(state, iteration, "no hypothesis to review")

        contradiction_evidence = self._scan_for_contradictions(state)
        prompt = self._review_prompt(state, statement, iteration, contradiction_evidence)
        data, score, verdict = self._invoke_review(prompt, iteration)
        flags = list(data.get("contradiction_flags", []))
        return self._state_updates(
            data, flags=flags, score=score, verdict=verdict, iteration=iteration
        )

    def _review_prompt(
        self, state: AgentState, statement: str, iteration: int, contradiction_evidence: list[str]
    ) -> str:
        causal_chain = "\n".join(f"- {step}" for step in state.get("causal_chain", [])) or "(none)"
        cited = ", ".join(state.get("cited_entities", [])) or "(none)"
        evidence = "\n".join(contradiction_evidence) or "(nothing retrieved)"
        return SKEPTIC_PROMPT.substitute(
            hypothesis=statement,
            causal_chain=causal_chain,
            cited_entities=cited,
            contradiction_evidence=evidence,
            iteration=iteration,
        )

    def _invoke_review(self, prompt: str, iteration: int) -> tuple[dict, float, str]:
        """Ask the LLM for a review; unparseable replies fail closed to REVISE."""
        try:
            data = invoke_structured(self._llm, prompt, label=f"skeptic:iter{iteration}")
            score, verdict = self._score_review(data)
        except (JSONParseError, ValueError, TypeError) as exc:
            logger.warning("Skeptic review unparseable (%s); failing closed to REVISE", exc)
            data = {"verdict": "REVISE", "critique": f"Review could not be parsed: {exc}"}
            score, verdict = min(4.0, self._config.accept_threshold - 3.0), "REVISE"
        return data, score, verdict

    def _state_updates(
        self, data: dict, *, flags: list, score: float, verdict: str, iteration: int
    ) -> dict:
        critique_text = str(data.get("critique", "")).strip()
        return {
            "review_score": score,
            "critique": self._compose_critique(data),
            "contradictions": flags,
            "status": "refining",
            "history": [
                {
                    "agent": "skeptic",
                    "iteration": iteration,
                    "score": score,
                    "verdict": verdict,
                    "flaw_count": len(data.get("flaws", [])),
                    "contradictions": len(flags),
                    "critique_excerpt": (
                        critique_text[:120] + "…" if len(critique_text) > 120 else critique_text
                    ),
                }
            ],
        }

    # -- internals -------------------------------------------------------------

    def _score_review(self, data: dict) -> tuple[float, str]:
        """Normalize a parsed review: clamp the score, let a REJECT verdict cap it."""
        verdict = str(data.get("verdict", "REVISE")).upper()
        score = self._clamp_score(data.get("score"))
        # Verdict is authoritative for REJECT; score governs ACCEPT.
        if verdict == "REJECT":
            score = min(score, self._config.accept_threshold - 1.0)
        return score, verdict

    @staticmethod
    def _bullet_lines(flaws: list, improvements: list) -> list[str]:
        return [f"- Flaw: {f}" for f in flaws] + [f"- Fix: {i}" for i in improvements]

    @classmethod
    def _compose_critique(cls, data: dict) -> str:
        """Free-text critique plus one bullet per flaw/improvement the model listed."""
        critique = str(data.get("critique", "")).strip()
        bullets = cls._bullet_lines(
            [str(f) for f in data.get("flaws", [])],
            [str(i) for i in data.get("improvements", [])],
        )
        if not bullets:
            return critique
        joined = "\n".join(bullets)
        return f"{critique}\n{joined}".strip()

    def _scan_for_contradictions(self, state: AgentState) -> list[str]:
        queries = [state["research_goal"], str(state.get("hypothesis") or "")[:500]]
        queries.extend(str(name) for name in state.get("cited_entities", [])[:4])
        lines = self._collect_unique_hits(queries)
        return lines[:MAX_CONTRADICTION_LINES]

    def _collect_unique_hits(self, queries: list[str]) -> list[str]:
        lines: list[str] = []
        seen: set[tuple] = set()
        for query_text in queries:
            for hit in self._vectors.search(query_text, k=self._config.evidence_top_k):
                key = (hit.metadata.get("paper_id"), hit.metadata.get("chunk_index"))
                if key in seen:
                    continue
                seen.add(key)
                marker = self._hit_marker(query_text, hit)
                lines.append(f"{marker} {hit.format(max_chars=350)}")
        return lines

    @staticmethod
    def _hit_marker(query_text: str, hit) -> str:
        if query_text in str(hit.metadata.get("title", "")):
            return "[CITED-SOURCE]"
        return "[CORPUS]"

    @staticmethod
    def _clamp_score(raw: object) -> float:
        try:
            score = float(raw)  # type: ignore[arg-type]
        except (TypeError, ValueError) as exc:
            raise ValueError(f"non-numeric review score: {raw!r}") from exc
        return max(0.0, min(10.0, score))

    def _fail_closed(self, state: AgentState, iteration: int, reason: str) -> dict:
        logger.warning("Skeptic cannot review: %s", reason)
        return {
            "review_score": 0.0,
            "critique": f"Review blocked ({reason}). Produce a complete hypothesis.",
            "contradictions": [],
            "status": "refining",
            "history": [
                {"agent": "skeptic", "iteration": iteration, "score": 0.0, "verdict": "REVISE"}
            ],
        }
