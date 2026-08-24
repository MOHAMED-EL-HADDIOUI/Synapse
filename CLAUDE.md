# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

**Synapse** (`synapse-engine` on PyPI) — an agentic cross-domain scientific discovery engine. It ingests open-access papers into a knowledge graph + vector index (GraphRAG), finds *structural holes* (entity pairs from different domains that share intermediates but have no direct edge), then runs a LangGraph Synthesizer↔Skeptic loop that drafts a bridging hypothesis and adversarially peer-reviews it until score ≥ 7/10 or the iteration cap. Full spec: `md.md`.

Naming quirk: the import package is literally `src` (`from src.agents...`), the console script is `synapse`, the pip distribution is `synapse-engine`. Runtime supports Python ≥3.10; dev tooling pins 3.12.

## Commands

The Makefile auto-detects the venv layout (`.venv/Scripts/` on Windows, `.venv/bin/` elsewhere); every target runs through it, so local `make` matches CI.

```bash
make setup                 # create .venv + pip install -e ".[dev]"
pytest                     # all unit tests (hermetic; integration marker excluded by addopts)
pytest tests/test_graph.py -k bridge     # single file / single test via -k
pytest -m integration      # live-service suite: needs `docker compose up -d neo4j qdrant kafka`
                           #   AND SYNAPSE_INTEGRATION=1 exported
make lint                  # ruff check + ruff format --check + mypy src
make fmt                   # ruff check --fix + ruff format
make gates-crap            # coverage run -> CRAP gate: no src function above threshold 6
make gates-mutation        # mutation gate: no surviving mutants (scripts/run_mutation_gate.py)
make gates-deps            # dependency-direction gate against rules.json
make ci                    # everything CI runs: lint + gates

synapse demo               # zero-infra end-to-end run -> reports/discovery_<timestamp>.md
synapse seed [--persist]   # demo Alzheimer's × materials corpus (in-memory preview / write Neo4j+Qdrant)
synapse ingest --query "..." --sources arxiv,pubmed,openalex   # -> Kafka or --spool JSONL
synapse build --file data/spool/raw_papers.jsonl               # Ontologist -> Neo4j + Qdrant
synapse discover --goal "..."                                  # swarm against live stores
synapse status            # health-check Neo4j / Qdrant / LLM endpoint

make infra-up              # Neo4j + Qdrant + Kafka detached; make infra-full adds gpu/airflow profiles
make infra-down            # stop + volumes
```

## Architecture: offline-first with swappable backends

Every component has a zero-infrastructure twin, and defaults select the offline one. `synapse demo` runs the entire pipeline in one process with **MockLLM + InMemoryGraph + embedded Qdrant (`:memory:`) + HashEmbedder** (deterministic md5-based). Production swaps each piece via config only — no code changes:

| Concern | Offline default | Production |
|---|---|---|
| LLM | `MockLLM` | `VLLMClient` (OpenAI-compatible endpoint, e.g. vLLM) |
| Knowledge graph | `InMemoryGraph` | `Neo4jGraphStore` (pure Cypher, no APOC — Community Edition OK) |
| Vectors | embedded Qdrant `local_mode=True` | Qdrant server |
| Embeddings | `HashEmbedder` | OpenAI-compatible embedder |

Both graph stores satisfy the `GraphStore` Protocol (`src/graph/base.py`); both LLMs extend `BaseLLM`. Agents/stores use dependency-injection constructors (`llm=`, `graph=`, `vectors=` all injectable) — keep that style so tests stay hermetic. `build_workflow()` wires real stores only when dependencies aren't injected.

### Discovery loop (`src/agents/workflow.py`)

LangGraph `StateGraph`: `START → synthesizer → skeptic → conditional`. Skeptic's `should_continue`: score ≥ `discovery.accept_threshold` (7.0) → accept/END; below → refine (back to Synthesizer with critique attached); hard cap at `max_iterations` (4). Final state renders to a markdown report via `save_report()`.

### Data pipeline

1. **Ingestion** (`src/ingestion/`): arXiv/PubMed/OpenAlex adapters → Kafka topic or SpoolWriter JSONL fallback (no broker needed). Bulk PDFs go through the optional PySpark ETL. Airflow DAG in `dags/daily_ingestion_dag.py`.
2. **Ontologist** (`src/graph/ontologist.py`): LLM extracts entities/relations from cleaned docs → type/kind whitelists validate them → upsert into graph + chunk embeddings into Qdrant.
3. **Structural-hole finder**: cross-domain pairs sharing ≥1 intermediate but lacking a direct relation, ranked by shared-intermediate count.
4. **Swarm** consumes bridges + vector evidence per above.

### Configuration (`src/config/config.py`)

Resolution order: dataclass defaults ← packaged `settings.yaml` ← env vars `SYNAPSE_<SECTION>__<FIELD>` (single `_` also accepted). Cached by `get_settings()`; tests pass `refresh=True` after mutating env. New config keys belong in `settings.yaml` **and** `.env.example`.

### Conventions & gotchas

- **Prompts live only in `src/models/prompts.py`** — never inline prompt text in agent code. That file is E501-exempt (prose lines stay unwrapped).
- **MockLLM dispatches by prompt classification**: it checks for `SKEPTIC_PROMPT` markers *before* `SYNTHESIZER_PROMPT`, because the skeptic prompt text mentions "Synthesizer". Preserve that ordering when adding prompt classes. It also parses only line 1 of a `BridgeCandidate.format()` block (the pair), so don't move fields across those lines.
- **Qdrant point IDs must come from uuid5/md5** — never builtin `hash()` (salted per process → duplicate points).
- **Skeptic fails closed**: unparseable review forces a revise; REJECT caps the score.
- Ruff deliberately ignores `PLC0415` (lazy imports gate optional extras kafka/pyspark/pymupdf/airflow and heavy SDKs behind their code paths), `PLR0913` (DI constructors), `PLR2004`. Don't "fix" these.
- mypy `python_version = "3.12"` is pinned because numpy stubs need PEP 695 grammar; runtime support stays ≥3.10.
- Tests are fully hermetic (mocked HTTP, scripted `MockLLM(script=[...])`, embedded Qdrant) — CI needs zero services. Keep new tests that way unless marked `integration`.
