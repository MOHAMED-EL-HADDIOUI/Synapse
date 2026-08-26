# AGENTS.md — Synapse

Agentic cross-domain discovery engine: ingests open-access papers, builds GraphRAG (Neo4j + Qdrant), finds structural holes (cross-domain pairs sharing intermediates, no direct edge), and runs a LangGraph Synthesizer↔Skeptic loop until score ≥7.0 or max_iterations=4. Full spec in `md.md`; detailed companion in `CLAUDE.md`. Import package is literally `src` (`from src.agents...`); pip dist is `synapse-engine`; console script is `synapse`; runtime ≥3.10, tooling pins 3.12.

## Dev setup

- `make setup` — creates `.venv` + `pip install -e ".[dev]"`. All `make` targets route through the venv (`.venv/Scripts/` on Windows, `.venv/bin/` elsewhere via `$(OS)` check) — don't call `pytest`/`ruff`/`mypy`/`coverage` directly.
- Optional extras are lazy-imported behind their code paths: `streaming` (kafka), `bigdata` (pyspark), `vlm` (pymupdf), `airflow`. Missing extra ≠ import error until that path runs.
- `pre-commit install` — ruff + format; CI also runs `make lint`.

## Commands (verification order)

```bash
make lint          # ruff check . + ruff format --check . + mypy src; plus explicit ruff on .claude/skills/code-quality-gauntlet/scripts (tracked — don't delete)
make fmt           # ruff check --fix + ruff format (also fixes the gauntlet scripts)
pytest             # hermetic unit tests (MockLLM scripted, embedded Qdrant :memory:, mocked HTTP); no services needed
pytest tests/test_graph.py -k bridge   # single file/test via -k
make coverage-test # coverage run -m pytest -> coverage.json (don't hand-edit)
make gates-crap    # coverage -> CRAP gate, no src function >6 (uses coverage.json)
make gates-mutation # no surviving mutants; per-package killing suite in scripts/run_mutation_gate.py (e.g. python scripts/run_mutation_gate.py src/graph)
make gates-deps    # dependency-direction gate against rules.json
make gates         # all three gates; make ci = lint + gates (CI matrix: 3.10+3.12 for lint/test, 3.12-only for CRAP/deps, separate 120min mutation job)
make infra-up      # Neo4j (7474/7687 neo4j/synapse-password) + Qdrant (6333) + Kafka KRaft (9092); infra-full adds --profile gpu (vLLM :8000) + airflow (:8081)
make infra-down    # docker compose --profile gpu --profile airflow down -v

synapse demo                                          # zero-infra e2e (MockLLM + InMemoryGraph + embedded Qdrant :memory: + HashEmbedder) -> reports/discovery_<timestamp>.md
synapse seed [--persist]                              # preview demo corpus (in-memory) or write to live Neo4j+Qdrant
synapse ingest --query "..." --sources arxiv,pubmed,openalex [--spool]  # -> Kafka or data/spool/*.jsonl fallback
synapse build --file data/spool/raw_papers.jsonl      # or --consume (Kafka cleaned_papers) — Ontologist -> Neo4j + Qdrant
synapse discover --goal "..." [--json]                # swarm against live stores; --json writes .json report alongside .md
synapse status                                        # health-check Neo4j / Qdrant / LLM endpoint
pytest -m integration                                 # live-service suite; requires docker compose up + SYNAPSE_INTEGRATION=1 (excluded by addopts '-m not integration')
```

## Architecture: offline-first, swappable backends

| Concern | Offline default (demo/tests) | Production |
|---|---|---|
| LLM | `MockLLM` (`src/models/vllm_client.py`) | `VLLMClient` (OpenAI-compatible) |
| Graph | `InMemoryGraph` | `Neo4jGraphStore` (pure Cypher, no APOC) |
| Vectors | embedded Qdrant `local_mode=True` | Qdrant server |
| Embeddings | `HashEmbedder` (deterministic md5) | OpenAI-compatible |

- Protocols in `src/graph/base.py` (`GraphStore`, `BaseLLM`); all stores/agents use DI constructors (`llm=`, `graph=`, `vectors=`) — keep it so tests stay hermetic. `build_workflow()` wires real stores only when not injected.
- Discovery loop `src/agents/workflow.py`: `StateGraph START→synthesizer→skeptic→conditional`; `should_continue`: score ≥ `discovery.accept_threshold` (7.0) → `accept`/END, else `refine` with critique; hard cap `max_iterations`=4; skeptic fails closed (unparseable → forced revise, REJECT caps score).
- Pipeline: ingestion adapters → Kafka or `SpoolWriter` JSONL fallback (`data/spool/`); optional PySpark PDF ETL; Airflow DAG `dags/daily_ingestion_dag.py`; Ontologist `src/graph/ontologist.py` validates against `ENTITY_TYPES`/`RELATION_KINDS` whitelists → upsert graph + chunk embeddings.
- Module boundaries enforced by `rules.json`: `config→models→{graph,ingestion}→agents→cli`. `make gates-deps` fails on illegal cross-imports.

## Config

- `src/config/config.py` dataclass defaults ← packaged `settings.yaml` ← env `SYNAPSE_<SECTION>__<FIELD>` (single `_` also accepted). Cached by `get_settings()`; tests must pass `refresh=True` after mutating env. New keys belong in both `settings.yaml` and `.env.example` (`.env` itself is gitignored).

## Conventions

- Prompts live ONLY in `src/models/prompts.py` (string.Template `$placeholder`, not `str.format`); that file is E501-exempt and prose lines stay unwrapped. Never inline prompts in agent code.
- Ruff ignores `PLC0415` (lazy optional imports), `PLR0913` (DI constructors), `PLR2004` (thresholds). Per-file: `dags/*` ignores `PLR0912`, `src/models/prompts.py` ignores `E501`. Don't "fix" these.
- `mypy` `python_version = "3.12"` pinned for PEP 695 / numpy stubs; runtime stays ≥3.10.
- Tests hermetic by default — `tests/conftest.py` provides `settings`, `graph` (InMemoryGraph), `vectors` (embedded Qdrant, dim 128), `seeded`, `mock_llm`; use `MockLLM(script=[...])` for deterministic refine/error paths. Mark live tests `@pytest.mark.integration`.
- Generated artifacts: `reports/discovery_<timestamp>.{md,json}`, `coverage.json`, `data/spool/*.jsonl` — don't hand-edit (gitignored: `data/`, `reports/`, `.env`).

## Pitfalls

- `MockLLM._synthesize_reply` checks `SKEPTIC_PROMPT` markers BEFORE `SYNTHESIZER_PROMPT` (skeptic text mentions "Synthesizer") — preserve ordering when adding prompt classes. It parses only line 1 of `BridgeCandidate.format()` for the pair — don't move fields across lines.
- Qdrant point IDs must be uuid5/md5-derived, never builtin `hash()` (salted per-process → duplicates).
- `make lint` explicitly lints `.claude/skills/code-quality-gauntlet/scripts` (tracked) even though `.claude/settings.json` is gitignored — restoring via `git checkout -- .claude/` fixes missing-directory failures.
