"""Shared contracts for knowledge-graph stores.

Both :class:`~src.graph.neo4j_driver.Neo4jGraphStore` (production) and
:class:`~src.graph.memory_store.InMemoryGraph` (offline demo / tests) satisfy
the :class:`GraphStore` protocol, so every downstream consumer — Ontologist,
Synthesizer, CLI — is backend-agnostic.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable


@dataclass(slots=True)
class EntityIn:
    """A normalized entity heading into the graph."""

    name: str
    type: str = "Concept"
    domain: str = "other"


@dataclass(slots=True)
class RelationIn:
    """A typed directed relationship between two entity names."""

    source: str
    target: str
    kind: str


@dataclass(slots=True)
class BridgeCandidate:
    """A 'structural hole': two distant entities joined through intermediates."""

    entity_a: str
    domain_a: str
    entity_b: str
    domain_b: str
    intermediates: list[str] = field(default_factory=list)
    shared_intermediates: int = 0

    def format(self) -> str:
        """One line for the entity pair, evidence on an indented continuation."""
        lines = [f"- {self.entity_a} ({self.domain_a}) ~ {self.entity_b} ({self.domain_b})"]
        inter = ", ".join(self.intermediates[:4]) or "none"
        lines.append(f"  shared intermediates ({self.shared_intermediates}): {inter}")
        return "\n".join(lines)


@runtime_checkable
class GraphStore(Protocol):
    """Backend-agnostic knowledge-graph interface."""

    def init_schema(self) -> None:
        """Create constraints/indexes (no-op for in-memory)."""
        ...

    def upsert_entities(self, entities: list[EntityIn], provenance: str) -> None: ...

    def upsert_relationships(self, relationships: list[RelationIn], provenance: str) -> None: ...

    def find_structural_bridges(self, limit: int = 8) -> list[BridgeCandidate]: ...

    def stats(self) -> dict: ...
