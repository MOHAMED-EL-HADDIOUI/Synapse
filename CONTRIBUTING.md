# Contributing to Synapse

Thanks for helping build an autonomous discovery engine! This document gets
you from clone to merged PR.

## Development setup

```bash
git clone https://github.com/yourusername/Synapse-Engine.git
cd Synapse-Engine
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
pre-commit install
```

Everything works offline: unit tests use a mock LLM, an in-memory knowledge
graph, and Qdrant's embedded mode — no Docker required for day-to-day work.

## Running the checks locally

```bash
make ci             # lint + types + tests + all three quality gauntlet gates
make test           # unit tests only
make gates-crap     # full suite under coverage, then CRAP <= 6 for every src function
make gates-mutation # mutation testing: no surviving mutants (scoped per package)
make gates-deps     # dependency-direction rules from rules.json
```

The same targets run in CI (`.github/workflows/ci.yml`): a matrix job
(3.10/3.12) does lint/types/tests, the 3.12 leg adds the CRAP and
dependency gates, and a separate `mutation-gate` job enforces zero surviving
mutants.

Integration tests (live Neo4j/Qdrant/Kafka/vLLM) are marked `@pytest.mark.integration`
and auto-skip unless `SYNAPSE_INTEGRATION=1` is exported **and** the services are up:

```bash
docker compose up -d neo4j qdrant kafka
export SYNAPSE_INTEGRATION=1
pytest -m integration
```

## Style

- **Format:** `ruff format` (100-col). **Lint:** `ruff check`. Types: `mypy src`.
- Public functions get docstrings; agents/stores keep their dependency-injection
  constructor style (`llm`, `graph`, `vectors` all injectable) so tests stay hermetic.
- Prompts live in `src/models/prompts.py` only — never inline prompt text in agent code.
- Config keys go in `src/config/settings.yaml` with matching `.env.example` entries.

## Pull requests

1. Fork → feature branch (`feat/graph-visualizer`).
2. Add/adjust tests for any behavior change; keep coverage of `src/` non-decreasing.
3. `make ci` green before pushing.
4. Descriptive PR body: what changed, why, how you verified it.
5. New heavy dependencies need justification in the PR body (extras > core deps).

## Reporting bugs

Open an issue with: what you ran, full traceback, your `synapse status` output,
and whether MockLLM or vLLM was active. Security issues: email the maintainer
privately instead of opening a public issue.

## License

By contributing, you agree your contributions are licensed under the MIT License.
