"""Daily ingestion DAG: fetch papers -> stream to Kafka -> build the knowledge graph.

    fetch_and_stream  ──>  build_knowledge_graph

Tasks shell out to the project's module CLIs using the interpreter running
Airflow, so the venv that installed ``synapse-engine`` is exactly what runs.

The import guard lets this file sit in a repo parsed by tools without Airflow
installed (pytest, ruff) — it degrades to a no-op module.
"""

from __future__ import annotations

import os
import subprocess
import sys

try:
    from airflow.decorators import dag
    from airflow.utils.trigger_rule import TriggerRule

    AIRFLOW_AVAILABLE = True
except ImportError:  # pragma: no cover - exercised only outside Airflow
    AIRFLOW_AVAILABLE = False

DEFAULT_QUERY = os.environ.get("SYNAPSE_DAG_QUERY", "Alzheimer's disease biomarkers")
DEFAULT_SOURCES = os.environ.get("SYNAPSE_DAG_SOURCES", "arxiv,pubmed")
MAX_DOCS = os.environ.get("SYNAPSE_DAG_MAX_DOCS", "200")

if AIRFLOW_AVAILABLE:

    def _run_module(module: str, *args: str) -> str:
        result = subprocess.run(  # noqa: S603 - fixed argv, no shell
            [sys.executable, "-m", module, *args],
            capture_output=True,
            text=True,
            check=False,
        )
        if result.returncode != 0:
            raise RuntimeError(f"{module} failed:\n{result.stderr[-2000:]}")
        return result.stdout.strip()

    @dag(
        dag_id="synapse_daily_ingestion",
        description="Fetch open-access papers and grow the Synapse knowledge graph",
        schedule="@daily",
        start_date=None,
        catchup=False,
        max_active_runs=1,
        tags=["synapse"],
    )
    def synapse_daily_ingestion():
        from airflow.decorators import task

        @task
        def fetch_and_stream() -> str:
            """Source APIs -> Kafka raw_papers (spool fallback keeps the DAG green offline)."""
            return _run_module(
                "src.ingestion.kafka_producer",
                "--sources",
                DEFAULT_SOURCES,
                "--query",
                DEFAULT_QUERY,
                "--domain",
                "alzheimers",
            )

        @task(trigger_rule=TriggerRule.ALL_DONE)
        def clean_and_extract(fetch_summary: str) -> str:
            """PDF/abstract cleanup via the Archivist (Spark path when configured)."""
            print(f"fetch summary: {fetch_summary}")
            return _run_module(
                "src.ingestion.pdf_extractor",
                "--help",  # placeholder: swap for spark-submit in production deployments
            )

        @task
        def build_knowledge_graph(clean_summary: str) -> str:
            """Ontologist: cleaned docs -> entities/relations -> Neo4j + Qdrant."""
            print(f"clean summary: {clean_summary}")
            return _run_module(
                "src.graph.ontologist",
                "--consume" if os.environ.get("SYNAPSE_USE_KAFKA") else "--file",
                *(
                    ["data/spool/raw_papers.jsonl"]
                    if not os.environ.get("SYNAPSE_USE_KAFKA")
                    else []
                ),
                "--limit",
                MAX_DOCS,
            )

        fetched = fetch_and_stream()
        cleaned = clean_and_extract(fetched)
        build_knowledge_graph(cleaned)

    synapse_dag = synapse_daily_ingestion()

else:
    synapse_dag = None

if __name__ == "__main__" and synapse_dag is None:
    raise SystemExit("apache-airflow is not installed: pip install -e '.[airflow]'")
