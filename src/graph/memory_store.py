"""Pure-Python in-memory implementation of :class:`src.graph.base.GraphStore`.

Zero-dependency stand-in for Neo4j that powers ``synapse demo``, unit tests,
and cold-start exploration without any infrastructure. It mirrors the Cypher
semantics we rely on: MERGE-by-name entities, relationship provenance
accumulation, and structural-hole discovery across domains.
"""

from __future__ import annotations

import itertools
import logging
from collections import defaultdict

from src.graph.base import BridgeCandidate, EntityIn, RelationIn

logger = logging.getLogger(__name__)


class InMemoryGraph:
    def __init__(self) -> None:
        # name -> {"type":..., "domain":..., "sources": set[str]}
        self.entities: dict[str, dict] = {}
        # kind -> {(source, target): set[paper_ids]}
        self.relationships: dict[str, dict[tuple[str, str], set[str]]] = defaultdict(dict)

    # -- writes ---------------------------------------------------------------

    def init_schema(self) -> None:  # noqa: PLR6301 - protocol parity with Neo4j store
        return None

    def upsert_entities(self, entities: list[EntityIn], provenance: str) -> None:
        for entity in entities:
            node = self.entities.setdefault(
                entity.name,
                {"type": entity.type, "domain": entity.domain, "sources": set()},
            )
            if entity.type != "Concept":
                node["type"] = entity.type  # a specific type beats the fallback
            if entity.domain != "other":
                node["domain"] = entity.domain
            node["sources"].add(provenance)

    def upsert_relationships(self, relationships: list[RelationIn], provenance: str) -> None:
        for rel in relationships:
            if rel.source not in self.entities or rel.target not in self.entities:
                logger.debug("Skipping relation with unknown endpoint: %s", rel)
                continue
            edges = self.relationships[rel.kind]
            edges.setdefault((rel.source, rel.target), set()).add(provenance)

    # -- reads ------------------------------------------------------------------

    def find_structural_bridges(self, limit: int = 8) -> list[BridgeCandidate]:
        """Pairs from *different domains* sharing >=1 intermediate, with no direct edge."""
        adjacency = self._undirected_adjacency()
        names = sorted(self.entities)
        candidates: list[BridgeCandidate] = []

        for a, b in itertools.combinations(names, 2):
            info_a, info_b = self.entities[a], self.entities[b]
            if info_a["domain"] == info_b["domain"]:
                continue
            if b in adjacency.get(a, {}):
                continue  # already directly connected - not a structural hole
            intermediates = sorted(adjacency.get(a, set()) & adjacency.get(b, set()))
            if not intermediates:
                continue
            candidates.append(
                BridgeCandidate(
                    entity_a=a,
                    domain_a=info_a["domain"],
                    entity_b=b,
                    domain_b=info_b["domain"],
                    intermediates=intermediates,
                    shared_intermediates=len(intermediates),
                )
            )

        candidates.sort(key=self._bridge_sort_key, reverse=True)
        return candidates[:limit]

    def stats(self) -> dict:
        edge_count = sum(len(edges) for edges in self.relationships.values())
        by_type: dict[str, int] = defaultdict(int)
        for info in self.entities.values():
            by_type[info["type"]] += 1
        return {
            "backend": "in-memory",
            "entities": len(self.entities),
            "relationships": edge_count,
            "entity_types": dict(sorted(by_type.items())),
            "relation_kinds": {
                kind: len(edges) for kind, edges in sorted(self.relationships.items())
            },
        }

    # -- internals ------------------------------------------------------------

    def _undirected_adjacency(self) -> dict[str, set[str]]:
        adjacency: dict[str, set[str]] = defaultdict(set)
        for edges in self.relationships.values():
            for source, target in edges:
                adjacency[source].add(target)
                adjacency[target].add(source)
        return adjacency

    @staticmethod
    def _bridge_sort_key(candidate: BridgeCandidate) -> tuple[int, int]:
        return (candidate.shared_intermediates, len(candidate.intermediates))
