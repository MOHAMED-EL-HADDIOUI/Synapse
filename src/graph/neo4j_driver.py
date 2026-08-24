"""Neo4j production backend for the knowledge graph.

Design notes:
* **Pure Cypher only** — no APOC — so it runs on Neo4j *Community Edition*
  straight out of ``docker-compose.yml``.
* Entities MERGE on ``name`` (uniqueness-constrained); every entity and
  relationship accumulates a ``sources`` list of paper ids for provenance.
* Structural-hole discovery uses the ``EXISTS {}`` subquery syntax from
  Neo4j 5 to exclude pairs that are already directly connected.
"""

from __future__ import annotations

import logging
from typing import Any

from src.config import Neo4jConfig
from src.graph.base import BridgeCandidate, EntityIn, RelationIn

logger = logging.getLogger(__name__)

_CONSTRAINT_ENTITY_NAME = """
CREATE CONSTRAINT synapse_entity_name IF NOT EXISTS
FOR (e:Entity) REQUIRE e.name IS UNIQUE
"""

_INDEX_ENTITY_DOMAIN = """
CREATE INDEX synapse_entity_domain IF NOT EXISTS
FOR (e:Entity) ON (e.domain)
"""

_BRIDGE_QUERY = """
MATCH (a:Entity)-[:RELATION]-(m:Entity)-[:RELATION]-(c:Entity)
WHERE a.name < c.name
  AND coalesce(a.domain, 'other') <> coalesce(c.domain, 'other')
  AND NOT EXISTS { (a)-[:RELATION]-(c) }
WITH a, c, collect(DISTINCT m.name) AS intermediates
RETURN a.name AS entity_a,
       coalesce(a.domain, 'other') AS domain_a,
       c.name AS entity_b,
       coalesce(c.domain, 'other') AS domain_b,
       intermediates,
       size(intermediates) AS shared_intermediates
ORDER BY shared_intermediates DESC, entity_a
LIMIT $limit
"""


class Neo4jGraphStore:
    def __init__(self, config: Neo4jConfig, driver: Any | None = None) -> None:
        self._config = config
        if driver is not None:  # dependency injection for tests / embedding in apps
            self._driver = driver
        else:
            from neo4j import GraphDatabase

            self._driver = GraphDatabase.driver(config.uri, auth=(config.username, config.password))

    # -- lifecycle --------------------------------------------------------------

    def close(self) -> None:
        self._driver.close()

    def __enter__(self) -> Neo4jGraphStore:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    # -- schema -----------------------------------------------------------------

    def init_schema(self) -> None:
        with self._driver.session(database=self._config.database) as session:
            session.run(_CONSTRAINT_ENTITY_NAME)
            session.run(_INDEX_ENTITY_DOMAIN)
        logger.info("Neo4j schema ensured (constraint + domain index)")

    # -- writes -------------------------------------------------------------------

    def upsert_entities(self, entities: list[EntityIn], provenance: str) -> None:
        if not entities:
            return
        rows = [
            {"name": e.name, "type": e.type, "domain": e.domain, "source": provenance}
            for e in entities
        ]
        query = """
        UNWIND $rows AS row
        MERGE (e:Entity {name: row.name})
        ON CREATE SET e.type = row.type, e.domain = row.domain, e.sources = [row.source]
        ON MATCH SET e.type = CASE WHEN row.type <> 'Concept' THEN row.type ELSE e.type END,
                     e.domain = CASE WHEN row.domain <> 'other' THEN row.domain ELSE e.domain END,
                     e.sources = CASE WHEN row.source IN coalesce(e.sources, [])
                                      THEN e.sources ELSE coalesce(e.sources, []) + row.source END
        """
        with self._driver.session(database=self._config.database) as session:
            session.run(query, rows=rows)

    def upsert_relationships(self, relationships: list[RelationIn], provenance: str) -> None:
        if not relationships:
            return
        rows = [
            {
                "source": r.source,
                "target": r.target,
                "kind": r.kind,
                "paper_id": provenance,
            }
            for r in relationships
        ]
        query = """
        UNWIND $rows AS row
        MATCH (a:Entity {name: row.source})
        MATCH (b:Entity {name: row.target})
        MERGE (a)-[r:RELATION {kind: row.kind}]->(b)
        ON CREATE SET r.sources = [row.paper_id], r.weight = 1
        ON MATCH SET r.weight = coalesce(r.weight, 1) + 1,
                     r.sources = CASE WHEN row.paper_id IN coalesce(r.sources, [])
                                      THEN r.sources ELSE coalesce(r.sources, []) + row.paper_id END
        """
        with self._driver.session(database=self._config.database) as session:
            session.run(query, rows=rows)

    # -- reads ---------------------------------------------------------------

    def find_structural_bridges(self, limit: int = 8) -> list[BridgeCandidate]:
        with self._driver.session(database=self._config.database) as session:
            result = session.run(_BRIDGE_QUERY, limit=limit)
            candidates = [
                BridgeCandidate(
                    entity_a=record["entity_a"],
                    domain_a=record["domain_a"],
                    entity_b=record["entity_b"],
                    domain_b=record["domain_b"],
                    intermediates=list(record["intermediates"]),
                    shared_intermediates=record["shared_intermediates"],
                )
                for record in result
            ]
        logger.debug("Found %d structural bridges", len(candidates))
        return candidates

    def stats(self) -> dict:
        with self._driver.session(database=self._config.database) as session:
            entities = session.run("MATCH (e:Entity) RETURN count(e) AS n").single()["n"]
            relations = session.run("MATCH ()-[r:RELATION]->() RETURN count(r) AS n").single()["n"]
            by_type_rows = session.run(
                "MATCH (e:Entity) RETURN e.type AS type, count(*) AS n ORDER BY n DESC"
            )
            by_type = {row["type"]: row["n"] for row in by_type_rows}
        return {
            "backend": f"neo4j({self._config.uri})",
            "entities": entities,
            "relationships": relations,
            "entity_types": by_type,
        }

    def clear_all(self) -> None:
        """Dangerous: wipe every Synapse node/relationship (used by tests & reseed)."""
        with self._driver.session(database=self._config.database) as session:
            session.run("MATCH (e:Entity) DETACH DELETE e")
        logger.warning("Neo4j Entity graph wiped")
