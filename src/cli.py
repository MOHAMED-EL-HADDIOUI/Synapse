"""Synapse unified CLI.

synapse demo       zero-infrastructure end-to-end discovery (mock LLM, in-memory stores)
synapse seed       load the Alzheimer's x materials corpus (in-memory preview or --persist)
synapse ingest     fetch papers from arXiv/PubMed/OpenAlex -> Kafka/spool
synapse build      Ontologist: cleaned docs -> Neo4j + Qdrant
synapse discover   run the Synthesizer<->Skeptic swarm against live stores
synapse status     knowledge-graph / vector-store / LLM health check
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from src import __version__
from src.config import configure_logging, get_settings


def _print_trace(final_state: dict) -> None:
    print("\nAgent trace:")
    for entry in final_state.get("history", []):
        agent = entry.get("agent", "?")
        iteration = entry.get("iteration", "?")
        if agent == "synthesizer":
            detail = f"draft '{entry.get('title', '')}'"
            if entry.get("addressing_critique"):
                detail += " (revising after critique)"
            print(f"  [{iteration}] Synthesizer > {detail}")
        else:
            print(
                f"  [{iteration}] Skeptic      > score {entry.get('score', 0):.1f} "
                f"({entry.get('verdict', '?')})"
            )


def _seed_in_memory():
    """Build InMemoryGraph + embedded-Qdrant store preloaded with the demo corpus."""
    from src.config import QdrantConfig
    from src.graph.demo_data import DEMO_PAPERS, demo_entities, demo_relationships
    from src.graph.memory_store import InMemoryGraph
    from src.graph.vector_store import Chunk, SynapseVectorStore, chunk_text
    from src.models.embeddings import HashEmbedder

    settings = get_settings(refresh=True)
    graph = InMemoryGraph()
    vectors = SynapseVectorStore(
        config=QdrantConfig(collection="synapse_demo", local_mode=True),
        embedder=HashEmbedder(dim=settings.embeddings.dim),
        vector_size=settings.embeddings.dim,
    )
    vectors.ensure_collection()

    for paper in DEMO_PAPERS:
        paper_id = paper["paper_id"]
        graph.upsert_entities(demo_entities(paper_id), provenance=paper_id)
        graph.upsert_relationships(demo_relationships(paper_id), provenance=paper_id)
        chunks = [
            Chunk(
                text=chunk,
                paper_id=paper_id,
                title=paper["title"],
                domain=paper["domain"],
                chunk_index=i,
            )
            for i, chunk in enumerate(chunk_text(paper["text"]))
        ]
        vectors.upsert_chunks(chunks)
    return settings, graph, vectors


# --------------------------------------------------------------------------- #
# Commands
# --------------------------------------------------------------------------- #


def cmd_demo(args: argparse.Namespace) -> int:
    """Full discovery loop in one process with ZERO infrastructure."""
    from src.agents.state import initial_state
    from src.agents.workflow import build_workflow, save_report
    from src.models.vllm_client import MockLLM

    started = time.monotonic()
    settings, graph, vectors = _seed_in_memory()
    app = build_workflow(llm=MockLLM(), graph_store=graph, vectors=vectors, settings=settings)
    final_state = app.invoke(initial_state(args.goal, max_iterations=args.max_iterations))
    elapsed = time.monotonic() - started

    print("\n" + "=" * 72)
    print("SYNAPSE DISCOVERY - OFFLINE MODE (MockLLM + in-memory stores)")
    print("=" * 72)
    print(json.dumps(graph.stats(), indent=2))
    print(f"\nGoal: {args.goal}")
    _print_trace(final_state)

    hyp = final_state.get("hypothesis_json") or {}
    print("\n" + "-" * 72)
    print(f"HYPOTHESIS ({final_state.get('review_score', 0.0):.1f}/10): {hyp.get('title', '-')}")
    print("-" * 72)
    print(final_state.get("hypothesis") or "(none)")
    if final_state.get("contradictions"):
        print(f"\nContradiction flags: {len(final_state['contradictions'])}")
        for flag in final_state["contradictions"]:
            print(f"  - [{flag.get('severity', '?')}] {flag.get('claim', '?')}")

    report_path = save_report(final_state, elapsed, Path("reports"))
    print(f"\nFull report: {report_path}")
    return 0


def cmd_discover(args: argparse.Namespace) -> int:
    """Run the swarm against live stores (Neo4j + Qdrant + configured LLM)."""
    configure_logging(get_settings(refresh=True))
    from src.agents.state import initial_state
    from src.agents.workflow import build_workflow, save_report

    started = time.monotonic()
    app = build_workflow(settings=get_settings(refresh=True))
    final_state = app.invoke(initial_state(args.goal, max_iterations=args.max_iterations))
    elapsed = time.monotonic() - started

    _print_trace(final_state)
    report_path = save_report(final_state, elapsed, Path("reports"), as_json=args.json)
    print(f"Final score {final_state.get('review_score', 0.0):.1f}/10 | report: {report_path}")
    return 0


def _seed_persisted() -> None:
    """Write the demo corpus into live Neo4j + Qdrant."""
    from src.graph.demo_data import DEMO_DOMAIN, DEMO_PAPERS, demo_entities, demo_relationships
    from src.graph.neo4j_driver import Neo4jGraphStore
    from src.graph.vector_store import Chunk, SynapseVectorStore, chunk_text

    settings = get_settings(refresh=True)
    with Neo4jGraphStore(settings.neo4j) as store:
        store.init_schema()
        vectors = SynapseVectorStore.from_settings(settings)
        for paper in DEMO_PAPERS:
            paper_id = paper["paper_id"]
            store.upsert_entities(demo_entities(paper_id), provenance=paper_id)
            store.upsert_relationships(demo_relationships(paper_id), provenance=paper_id)
            vectors.upsert_chunks(
                [
                    Chunk(
                        text=chunk,
                        paper_id=paper_id,
                        title=paper["title"],
                        domain=DEMO_DOMAIN,
                        chunk_index=i,
                    )
                    for i, chunk in enumerate(chunk_text(paper["text"]))
                ]
            )
        print(json.dumps(store.stats(), indent=2))
        print(f"vector points: {vectors.count()}")
        print("\nTop structural holes now visible in Neo4j:")
        for bridge in store.find_structural_bridges(limit=5):
            print(" ", bridge.format())


def cmd_seed(args: argparse.Namespace) -> int:
    from src.graph.demo_data import DEMO_PAPERS, demo_entities, demo_relationships
    from src.graph.memory_store import InMemoryGraph

    if args.persist:
        _seed_persisted()
        return 0

    graph = InMemoryGraph()
    for paper in DEMO_PAPERS:
        graph.upsert_entities(demo_entities(paper["paper_id"]), provenance=paper["paper_id"])
        graph.upsert_relationships(
            demo_relationships(paper["paper_id"]), provenance=paper["paper_id"]
        )
    print(json.dumps(graph.stats(), indent=2))
    print("\nDry-run only (in-memory). Use --persist to write Neo4j + Qdrant.")
    print("\nTop structural holes found:")
    for bridge in graph.find_structural_bridges(limit=5):
        print(" ", bridge.format())
    return 0


def cmd_ingest(args: argparse.Namespace) -> int:
    from src.ingestion.kafka_producer import main as producer_main

    argv = ["--sources", args.sources, "--query", args.query, "--domain", args.domain]
    if args.max:
        argv += ["--max", str(args.max)]
    if args.spool:
        argv.append("--spool")
    if args.config:
        argv += ["--config", args.config]
    return producer_main(argv)


def cmd_build(args: argparse.Namespace) -> int:
    from src.graph.ontologist import main as ontologist_main

    argv: list[str] = []
    if args.consume:
        argv.append("--consume")
    elif args.file:
        argv += ["--file", args.file]
    if args.limit:
        argv += ["--limit", str(args.limit)]
    if args.config:
        argv += ["--config", args.config]
    return ontologist_main(argv)


def cmd_status(_: argparse.Namespace) -> int:
    status: dict[str, str] = {}

    try:
        from src.graph.neo4j_driver import Neo4jGraphStore

        with Neo4jGraphStore(get_settings().neo4j) as graph:
            status["neo4j"] = json.dumps(graph.stats())
    except Exception as exc:  # noqa: BLE001
        status["neo4j"] = f"UNREACHABLE ({type(exc).__name__}: {exc})"

    try:
        store_count = _count_vectors()
        status["qdrant"] = f"{store_count} points"
    except Exception as exc:  # noqa: BLE001
        status["qdrant"] = f"UNREACHABLE ({type(exc).__name__}: {exc})"

    try:
        import httpx

        base_url = get_settings().llm.base_url.rstrip("/")
        response = httpx.get(f"{base_url}/models", timeout=3.0)
        models = [model.get("id") for model in response.json().get("data", [])][:5]
        status["llm"] = f"reachable at {base_url}, models={models}"
    except Exception as exc:  # noqa: BLE001
        base_url = get_settings().llm.base_url.rstrip("/")
        status["llm"] = f"UNREACHABLE at {base_url} ({type(exc).__name__})"

    for name, info in status.items():
        print(f"{name:8} : {info}")
    return 0


def _count_vectors() -> int:
    from src.graph.vector_store import SynapseVectorStore

    return SynapseVectorStore.from_settings(get_settings()).count()


# --------------------------------------------------------------------------- #
# Parser
# --------------------------------------------------------------------------- #


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="synapse",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    demo = subparsers.add_parser("demo", help="zero-infra end-to-end discovery run")
    demo.add_argument(
        "--goal",
        default=(
            "Find non-drug treatments for Alzheimer's disease using material-science principles."
        ),
    )
    demo.add_argument("--max-iterations", type=int, default=None)
    demo.set_defaults(func=cmd_demo)

    seed = subparsers.add_parser("seed", help="load the demo corpus (dry-run or --persist)")
    seed.add_argument("--persist", action="store_true", help="write to live Neo4j + Qdrant")
    seed.set_defaults(func=cmd_seed)

    ingest = subparsers.add_parser("ingest", help="fetch open-access papers -> Kafka/spool")
    ingest.add_argument("--sources", default="arxiv,pubmed,openalex")
    ingest.add_argument("--query", required=True)
    ingest.add_argument("--domain", default="other")
    ingest.add_argument("--max", type=int, default=None)
    ingest.add_argument("--spool", action="store_true")
    ingest.add_argument("--config", default=None)
    ingest.set_defaults(func=cmd_ingest)

    build = subparsers.add_parser("build", help="Ontologist: docs -> knowledge graph")
    source_group = build.add_mutually_exclusive_group(required=True)
    source_group.add_argument("--file", help="JSONL of cleaned documents")
    source_group.add_argument(
        "--consume", action="store_true", help="read Kafka cleaned_papers topic"
    )
    build.add_argument("--limit", type=int, default=None)
    build.add_argument("--config", default=None)
    build.set_defaults(func=cmd_build)

    discover = subparsers.add_parser("discover", help="run the swarm on live stores")
    discover.add_argument("--goal", required=True)
    discover.add_argument("--max-iterations", type=int, default=None)
    discover.add_argument(
        "--json", action="store_true", help="write the report as machine-readable JSON"
    )
    discover.set_defaults(func=cmd_discover)

    status = subparsers.add_parser("status", help="check Neo4j / Qdrant / LLM connectivity")
    status.set_defaults(func=cmd_status)

    version = subparsers.add_parser("version", help="print version")
    version.set_defaults(func=lambda _: print(f"synapse-engine {__version__}"))

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args) or 0)


if __name__ == "__main__":
    sys.exit(main())
