"""Stream paper metadata from open-science APIs into the pipeline.

Primary path: Kafka topic ``raw_papers``. When no broker is reachable (or
``--spool`` is passed), records fall back to a JSONL **spool file** so the
whole pipeline stays runnable on a laptop — the Ontologist consumes either.

Usage::

    python -m src.ingestion.kafka_producer \
        --sources arxiv,pubmed,openalex --query "Alzheimer's biomarkers" --max 100
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

from src.config import Settings, configure_logging, get_settings
from src.ingestion.sources import SOURCES, PaperRecord

logger = logging.getLogger(__name__)


class SpoolWriter:
    """Append-only JSONL stand-in for a Kafka topic."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def send(self, record: dict) -> None:
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")

    def flush(self) -> None:  # parity with KafkaProducer API
        return None

    def close(self) -> None:
        return None


def _make_producer(settings: Settings):
    """Return (producer, mode). Falls back to spool when Kafka is unavailable."""
    try:
        from kafka import KafkaProducer  # lazy: extra [streaming]
    except ImportError:
        logger.warning("kafka-python-ng not installed; spooling to disk instead")
        return None, "spool"

    try:
        producer = KafkaProducer(
            bootstrap_servers=settings.kafka.bootstrap_servers,
            value_serializer=lambda record: json.dumps(record).encode("utf-8"),
            key_serializer=lambda key: str(key).encode("utf-8"),
            linger_ms=50,
            retries=3,
        )
        return producer, "kafka"
    except Exception as exc:  # noqa: BLE001 - NoBrokersAvailable & friends
        logger.warning("Kafka unreachable (%s); spooling to disk instead", exc)
        return None, "spool"


def _write_spool(records: list[PaperRecord], spool_path: Path) -> tuple[int, str]:
    writer = SpoolWriter(spool_path)
    for record in records:
        writer.send(record.to_dict())
    writer.flush()
    writer.close()
    return len(records), "spool"


def publish(
    records: list[PaperRecord], settings: Settings, force_spool: bool = False
) -> tuple[int, str]:
    """Publish records to ``raw_papers`` (or spool file). Returns (count, mode)."""
    spool_path = Path(settings.kafka.spool_dir) / f"{settings.kafka.topic_raw}.jsonl"

    if not force_spool:
        producer, mode = _make_producer(settings)
        if producer is not None:
            try:
                for record in records:
                    producer.send(settings.kafka.topic_raw, record.to_dict(), key=record.paper_id)
            finally:
                producer.flush()
                producer.close()
            logger.info("Published %d records via kafka", len(records))
            return len(records), "kafka"
        logger.warning("No Kafka sink available; spooling to %s", spool_path)

    count, mode = _write_spool(records, spool_path)
    logger.info("Published %d records via %s", count, mode)
    return count, mode


def fetch_all(
    sources: list[str],
    query: str,
    settings: Settings,
    domain: str = "other",
) -> list[PaperRecord]:
    """Fetch from every requested source with polite rate limiting."""
    unknown = set(sources) - SOURCES.keys()
    if unknown:
        raise ValueError(
            f"unknown sources: {', '.join(sorted(unknown))}; known: {', '.join(SOURCES)}"
        )

    per_source = max(1, settings.ingestion.max_records // len(sources))
    records: list[PaperRecord] = []
    for name in sources:
        started = time.monotonic()
        fetched = SOURCES[name](
            query=query,
            max_records=per_source,
            mailto=settings.ingestion.mailto,
        )
        for record in fetched:
            record.domain = domain
        records.extend(fetched)
        logger.info("%s: %d records in %.1fs", name, len(fetched), time.monotonic() - started)
    return records


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m src.ingestion.kafka_producer")
    parser.add_argument("--sources", default="arxiv", help="comma list: arxiv,pubmed,openalex")
    parser.add_argument(
        "--query", required=True, help='search query, e.g. "Alzheimer\'s biomarkers"'
    )
    parser.add_argument("--domain", default="other", help="domain tag stored on each record")
    parser.add_argument("--max", type=int, default=None, help="total records across sources")
    parser.add_argument("--config", default=None, help="path to settings.yaml")
    parser.add_argument("--spool", action="store_true", help="skip Kafka, write JSONL directly")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    settings = get_settings(args.config, refresh=True)
    configure_logging(settings)

    total = settings.ingestion.max_records if args.max is None else args.max
    records = fetch_all(args.sources.split(","), args.query, settings, domain=args.domain)[:total]
    if not records:
        print("no records fetched — check the query and network")
        return 1
    count, mode = publish(records, settings, force_spool=args.spool)
    print(json.dumps({"published": count, "mode": mode}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
