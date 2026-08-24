"""The Ontologist Agent — turns cleaned scientific text into knowledge.

Pipeline per document::

    chunk text ──> Qdrant (semantic index)
         └──> LLM extraction (structured JSON)
                  └──> validate + normalize ──> Neo4j entities & typed relations

Validation is deliberately conservative: unknown entity types collapse to
``Concept``, unknown relation kinds to ``ASSOCIATED_WITH``, and relationships
whose endpoints were not extracted in the same document are dropped — junk
edges are how knowledge graphs rot.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from src.config import Settings, configure_logging, get_settings
from src.graph.base import EntityIn, GraphStore, RelationIn
from src.graph.vector_store import Chunk, SynapseVectorStore, chunk_text
from src.models.prompts import ENTITY_TYPES, RELATION_KINDS, render_extraction
from src.models.vllm_client import BaseLLM, invoke_structured
from src.models.vllm_client import get_llm as _get_llm

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class OntologyResult:
    paper_id: str
    entities: list[str] = field(default_factory=list)
    relationships: int = 0
    chunks_stored: int = 0
    dropped_relationships: int = 0
    warnings: list[str] = field(default_factory=list)


def normalize_name(raw: str) -> str:
    """Canonical entity spelling: trimmed, single-spaced, first-letter caps kept as-is."""
    return " ".join(raw.split()).strip()


def _short_enough(name: str) -> str:
    """Empty string marks an over-long name so the caller skips it uniformly."""
    return name if len(name) <= 120 else ""


def _validated_entity(item: dict, seen: dict[str, EntityIn], type_counts: Counter[str]) -> None:
    """Fold one raw LLM entity into ``seen``; blank/dupes/over-long names are skipped."""
    name = _short_enough(normalize_name(str(item.get("name", ""))))
    if not name or name.lower() in seen:
        return
    etype = str(item.get("type", "Concept"))
    if etype not in ENTITY_TYPES:
        type_counts[etype] += 1
        etype = "Concept"
    edomain = str(item.get("domain", "other")).lower()
    seen[name.lower()] = EntityIn(name=name, type=etype, domain=edomain)


def _warn_unknown_types(type_counts: Counter[str], warnings: list[str]) -> None:
    for wrong, count in type_counts.items():
        warnings.append(f"{count}x unknown entity type '{wrong}' -> Concept")


def _resolve_endpoints(rel: dict, canonical_by_lower: dict[str, str]) -> list[str]:
    """Map both endpoints to canonical spellings; [] means an endpoint was never extracted."""
    resolved: list[str] = []
    for endpoint in (rel.get("source", ""), rel.get("target", "")):
        normalized = normalize_name(str(endpoint))
        canonical = canonical_by_lower.get(normalized.lower())
        if canonical is None:
            return []
        resolved.append(canonical)
    return resolved


class Ontologist:
    def __init__(self, llm: BaseLLM, graph: GraphStore, vectors: SynapseVectorStore) -> None:
        self._llm = llm
        self._graph = graph
        self._vectors = vectors

    # -- document processing -----------------------------------------------------

    @staticmethod
    def _paper_fields(doc: dict) -> tuple[str, str, str]:
        paper_id = str(doc.get("paper_id") or doc.get("id") or "unknown-paper")
        title = str(doc.get("title", "")) or paper_id
        domain = str(doc.get("domain", "other"))
        return paper_id, title, domain

    def _index_chunks(self, text: str, paper_id: str, title: str, domain: str) -> int:
        chunks = chunk_text(text)
        return self._vectors.upsert_chunks(
            [
                Chunk(text=chunk, paper_id=paper_id, title=title, domain=domain, chunk_index=i)
                for i, chunk in enumerate(chunks)
            ]
        )

    def _persist_knowledge(
        self, entities: list[EntityIn], relationships: list[RelationIn], paper_id: str
    ) -> None:
        self._graph.upsert_entities(entities, provenance=paper_id)
        self._graph.upsert_relationships(relationships, provenance=paper_id)

    def process_document(self, doc: dict) -> OntologyResult:
        """doc: {paper_id, title, text, domain?} — as emitted by the Archivist."""
        paper_id, title, domain = self._paper_fields(doc)
        text = str(doc.get("text", "")).strip()
        result = OntologyResult(paper_id=paper_id)

        if len(text) < 80:
            result.warnings.append("text too short; skipped")
            return result

        result.chunks_stored = self._index_chunks(text, paper_id, title, domain)

        extraction = self._extract_entities(text, title)

        entities = self._validate_entities(extraction.get("entities", []), result)
        canonical_by_lower = {e.name.lower(): e.name for e in entities}
        relationships = self._validate_relationships(
            extraction.get("relationships", []), canonical_by_lower, result
        )

        self._persist_knowledge(entities, relationships, paper_id)

        result.entities = [e.name for e in entities]
        result.relationships = len(relationships)
        logger.info(
            "%s: %d entities, %d relations, %d chunks",
            paper_id,
            len(entities),
            len(relationships),
            result.chunks_stored,
        )
        return result

    def process_batch(self, docs: list[dict]) -> list[OntologyResult]:
        return [self.process_document(doc) for doc in docs]

    # -- internals -------------------------------------------------------------

    def _extract_entities(self, text: str, title: str) -> dict:
        prompt = render_extraction(title=title, text=text)
        try:
            return invoke_structured(self._llm, prompt, label=f"extraction:{title[:40]}")
        except Exception:  # noqa: BLE001 - one bad doc must never kill a batch
            logger.exception("Extraction failed for '%s'; continuing", title[:60])
            return {"entities": [], "relationships": []}

    def _validate_entities(
        self, raw_entities: list[dict], result: OntologyResult
    ) -> list[EntityIn]:
        seen: dict[str, EntityIn] = {}
        type_counts: Counter[str] = Counter()
        for item in raw_entities:
            _validated_entity(item, seen, type_counts)
        _warn_unknown_types(type_counts, result.warnings)
        return list(seen.values())

    @staticmethod
    def _normalized_kind(rel: dict) -> tuple[str, str]:
        """(kind, raw_if_unknown) — unknown kinds degrade to ASSOCIATED_WITH."""
        kind = str(rel.get("relation", "")).strip().upper()
        if kind in RELATION_KINDS:
            return kind, ""
        return "ASSOCIATED_WITH", kind

    def _validated_relation(
        self,
        rel: dict,
        canonical_by_lower: dict[str, str],
        result: OntologyResult,
        seen_pairs: set[tuple[str, str, str]],
    ) -> RelationIn | None:
        resolved = _resolve_endpoints(rel, canonical_by_lower)
        if not resolved:
            result.dropped_relationships += 1
            return None
        source, target = resolved
        kind, unknown_raw = self._normalized_kind(rel)
        if unknown_raw:
            result.warnings.append(f"unknown relation '{unknown_raw}' -> ASSOCIATED_WITH")
        key = (source.lower(), target.lower(), kind)
        if source.lower() == target.lower() or key in seen_pairs:
            return None
        seen_pairs.add(key)
        return RelationIn(source=source, target=target, kind=kind)

    def _validate_relationships(
        self,
        raw_rels: list[dict],
        canonical_by_lower: dict[str, str],
        result: OntologyResult,
    ) -> list[RelationIn]:
        """Resolve relation endpoints to canonical entity spellings (case-insensitive)."""
        validated: list[RelationIn] = []
        seen_pairs: set[tuple[str, str, str]] = set()
        for rel in raw_rels:
            relation = self._validated_relation(rel, canonical_by_lower, result, seen_pairs)
            if relation is not None:
                validated.append(relation)
        return validated


# --------------------------------------------------------------------------- #
# Document sources: JSONL file or Kafka topic
# --------------------------------------------------------------------------- #


def read_documents(path: Path, limit: int | None = None) -> list[dict]:
    """Read cleaned documents from an Archivist JSONL spool file."""
    docs: list[dict] = []
    with path.open(encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line:
                continue
            docs.append(json.loads(line))
            if limit and len(docs) >= limit:
                break
    return docs


def consume_kafka(settings: Settings, limit: int | None = None) -> list[dict]:
    """Consume cleaned documents from the Kafka ``cleaned_papers`` topic."""
    from kafka import KafkaConsumer  # lazy: extra [streaming]

    consumer = KafkaConsumer(
        settings.kafka.topic_cleaned,
        bootstrap_servers=settings.kafka.bootstrap_servers,
        group_id=settings.kafka.group_id,
        auto_offset_reset="earliest",
        enable_auto_commit=True,
        value_deserializer=lambda raw: json.loads(raw.decode("utf-8")),
        consumer_timeout_ms=int(settings.kafka.poll_timeout_seconds * 1000),
    )
    docs: list[dict] = []
    for message in consumer:
        docs.append(message.value)
        if limit and len(docs) >= limit:
            break
    consumer.close()
    return docs


# --------------------------------------------------------------------------- #
# CLI entry point
# --------------------------------------------------------------------------- #


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m src.graph.ontologist",
        description="Extract entities/relations from cleaned papers into Neo4j + Qdrant.",
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--file", help="JSONL file of cleaned documents")
    source.add_argument(
        "--consume", action="store_true", help="read the Kafka cleaned_papers topic"
    )
    parser.add_argument("--limit", type=int, default=None, help="max documents to process")
    parser.add_argument("--config", default=None, help="path to settings.yaml")
    parser.add_argument("--stats-only", action="store_true", help="print graph stats and exit")
    return parser


def _load_docs(args: argparse.Namespace, settings: Settings) -> list[dict]:
    """Fetch cleaned documents from whichever source the CLI flags select."""
    if args.consume:
        return consume_kafka(settings, args.limit)
    return read_documents(Path(args.file), args.limit)


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    settings = get_settings(args.config, refresh=True)
    configure_logging(settings)

    from src.graph.neo4j_driver import Neo4jGraphStore

    with Neo4jGraphStore(settings.neo4j) as graph:
        graph.init_schema()
        vectors = SynapseVectorStore.from_settings(settings)
        ontologist = Ontologist(llm=_get_llm(settings), graph=graph, vectors=vectors)

        if args.stats_only:
            print(json.dumps(graph.stats(), indent=2))
            print(f"vector points: {vectors.count()}")
            return 0

        results = ontologist.process_batch(_load_docs(args, settings))
        failures = sum(1 for r in results if r.warnings and not r.entities)
        print(f"processed={len(results)} empty_or_warned={failures}")
        return 0


if __name__ == "__main__":
    sys.exit(main())
