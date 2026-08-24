"""Seed the demo corpus into live Neo4j + Qdrant (requires docker-compose up).

Equivalent to ``synapse seed --persist``; kept as a standalone script so the
Makefile / Airflow can call it directly.

    python -m scripts.seed_demo_graph
"""

from __future__ import annotations

import sys

from src.cli import cmd_seed


class _Args:
    persist = True


if __name__ == "__main__":
    sys.exit(cmd_seed(_Args()))
