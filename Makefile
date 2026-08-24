.PHONY: help setup install infra-up infra-full infra-down seed ingest build discover demo test coverage-test gates-crap gates-mutation gates-deps gates lint fmt ci clean

# venv layout differs per OS; every target goes through the venv so local runs
# match CI exactly (CI creates the same venv via `make setup`).
ifeq ($(OS),Windows_NT)
    VENV := .venv/Scripts/
else
    VENV := .venv/bin/
endif
PY := $(VENV)python

GAUNTLET := .claude/skills/code-quality-gauntlet/scripts

help: ## Show available targets
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "\033[36m%-16s\033[0m %s\n", $$1, $$2}'

setup: ## Create .venv and install the package with dev tools
	python -m venv .venv && $(PY) -m pip install --upgrade pip && $(PY) -m pip install -e ".[dev]"

install: ## Install core package into current environment
	pip install -e .

infra-up: ## Start Neo4j + Qdrant + Kafka (detached)
	docker compose up -d neo4j qdrant kafka

infra-full: ## Also start vLLM (GPU) and Airflow profiles
	docker compose --profile gpu --profile airflow up -d

infra-down: ## Stop everything
	docker compose --profile gpu --profile airflow down -v

seed: ## Seed the demo Alzheimer's x materials corpus into Neo4j + Qdrant
	$(PY) -m scripts.seed_demo_graph

ingest: ## Fetch papers from open APIs -> Kafka (QUERY="...")
	$(PY) -m src.ingestion.kafka_producer --sources arxiv,pubmed,openalex --query "$(QUERY)" --max 100

build: ## Consume cleaned papers -> extract entities -> Neo4j + Qdrant
	$(PY) -m src.graph.ontologist --file $(FILE)

discover: ## Run the Synthesizer<->Skeptic swarm (GOAL="...")
	$(PY) -m src.agents.workflow --goal "$(GOAL)"

demo: ## Zero-infra end-to-end demo (mock LLM, in-memory stores)
	$(PY) -m src.cli demo

test: ## Run unit tests
	$(PY) -m pytest

coverage-test: ## Full suite under coverage.py -> coverage.json
	$(PY) -m coverage run -m pytest
	$(PY) -m coverage json -o coverage.json

gates-crap: coverage-test ## CRAP gate: no function above threshold 6
	$(PY) $(GAUNTLET)/crap_score.py src --coverage coverage.json --threshold 6

gates-mutation: ## Mutation gate: no surviving mutants (scoped per package)
	$(PY) scripts/run_mutation_gate.py

gates-deps: ## Dependency-direction gate against rules.json
	$(PY) $(GAUNTLET)/check_deps.py --rules rules.json

gates: gates-crap gates-mutation gates-deps ## Run all three quality gauntlet gates

lint: ## Ruff lint + format check + mypy
	$(VENV)ruff check . && $(VENV)ruff format --check . && $(VENV)mypy src
	# .claude is excluded from repo-wide discovery, but its gate scripts are
	# tracked AND executed by gates-crap/gates-deps — pass them explicitly.
	$(VENV)ruff check $(GAUNTLET) && $(VENV)ruff format --check $(GAUNTLET)

fmt: ## Auto-format
	$(VENV)ruff check --fix . && $(VENV)ruff format .
	$(VENV)ruff check --fix $(GAUNTLET) && $(VENV)ruff format $(GAUNTLET)

ci: lint gates ## Everything CI runs (lint, types, tests, quality gates)

clean: ## Remove caches and build artifacts
	rm -rf .pytest_cache .ruff_cache .mypy_cache build dist *.egg-info reports coverage.json .coverage
