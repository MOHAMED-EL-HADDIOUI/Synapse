# 🧠 Synapse — Agentic Cross-Domain Scientific Discovery Engine

<p align="center">
  <a href="#-quickstart"><img alt="Python" src="https://img.shields.io/badge/Python-3.10%2B-blue"></a>
  <a href="https://www.langchain.com/langgraph"><img alt="LangGraph" src="https://img.shields.io/badge/LangGraph-multi--agent-8A2BE2"></a>
  <a href="https://neo4j.com"><img alt="Neo4j" src="https://img.shields.io/badge/Neo4j-5-008CC1"></a>
  <a href="https://qdrant.tech"><img alt="Qdrant" src="https://img.shields.io/badge/Qdrant-vector--DB-DC382D"></a>
  <a href="LICENSE"><img alt="License" src="https://img.shields.io/badge/License-MIT-green"></a>
  <a href=".github/workflows/ci.yml"><img alt="CI" src="https://img.shields.io/badge/CI-ruff%20·%20mypy%20·%20pytest%20·%20CRAP%20·%20mutation%20·%20deps-brightgreen"></a>
</p>

**Synapse mines the gaps between scientific fields.** It ingests open-access papers, builds a
knowledge graph + vector index (GraphRAG), hunts for **structural holes** — pairs of entities from
*different* disciplines that share intermediates but have never been directly connected in the
literature — and runs a LangGraph agent swarm that drafts a bridging hypothesis, then subjects it
to an adversarial AI peer-review loop until it survives scrutiny (score ≥ 7/10) or hits the
iteration cap.

> **Demo scenario baked in:** Alzheimer's disease × materials science — metal dyshomeostasis,
> chelating polymers, nanoscale drug delivery. Swap `domain` on any ingestion command to aim the
> engine at any other cross-domain frontier.

---

## ✨ Quickstart (zero infrastructure)

The whole pipeline runs **offline** on your laptop: a deterministic mock LLM stands in for vLLM,
the knowledge graph lives in memory, and Qdrant runs embedded (`:memory:`).

```bash
git clone <your-fork-url> synapse && cd synapse
python -m venv .venv && .venv/Scripts/pip install -e .    # Linux/macOS: .venv/bin/pip
synapse demo
```

You'll see the graph stats, structural holes the engine found, the Synthesizer→Skeptic trace,
and the final hypothesis written to `reports/discovery_<timestamp>.md`:

```
Agent trace:
  [1] Synthesizer > draft 'Bridging hypothesis for Copper (chemistry) and Curcumin (medicine)'
  [1] Skeptic      > score 8.5 (ACCEPT)
```

Other offline-friendly commands:

```bash
synapse seed                 # preview the demo corpus + top structural holes (in-memory)
synapse status               # health-check Neo4j / Qdrant / LLM endpoint
pytest                       # hermetic tests, no services needed
```

## 🚀 Full-stack mode

1. **Start the infrastructure** (Neo4j 5, Qdrant, Kafka KRaft; vLLM behind the `gpu` profile):

   ```bash
   docker compose up -d neo4j qdrant kafka        # add --profile gpu for vLLM
   ```

2. **Point Synapse at real models** via `.env` (see `.env.example`):

   ```bash
   SYNAPSE_LLM__PROVIDER=openai-compatible
   SYNAPSE_LLM__BASE_URL=http://localhost:8000/v1      # vllm serve meta-llama/Meta-Llama-3-8B-Instruct
   SYNAPSE_EMBEDDINGS__PROVIDER=openai-compatible      # vllm serve --task embed thenlper/gte-large
   ```

3. **Ingest → build → discover:**

   ```bash
   synapse ingest --query "copper amyloid beta aggregation" \
                  --domain alzheimers-x-materials --max 100      # Kafka, or --spool fallback
   synapse build --file data/spool/raw_papers.jsonl             # Ontologist -> Neo4j + Qdrant
   synapse seed --persist                                       # ...or load the demo corpus live
   synapse discover --goal "Find non-drug Alzheimer's treatments using material-science principles"
   ```

For terabyte-scale PDF corpora, enable the Spark ETL and Airflow orchestration:

```bash
pip install -e ".[bigdata,airflow]"
docker compose --profile airflow up -d           # Airflow UI at http://localhost:8081
spark-submit -m src.ingestion.spark_processor data/pdfs/*.pdf --output data/spool/cleaned.jsonl
```

---

## 🏗️ Architecture

```mermaid
graph TD
    subgraph "1 · Big Data Ingestion"
        A[arXiv / PubMed / OpenAlex APIs] --> B[(Kafka · raw_papers)]
        P[Bulk PDFs] --> S[PySpark ETL]
        S --> B
        B --> Q[SpoolWriter JSONL<br/>fallback — no broker needed]
    end

    subgraph "2 · GraphRAG Construction"
        B --> AR[Archivist: PDF text + VLM figure extraction]
        AR --> ON[Ontologist Agent]
        ON -->|entities & typed relations| H[(Neo4j Knowledge Graph)]
        ON -->|chunk embeddings| V[(Qdrant Vector DB)]
    end

    subgraph "3 · Agentic Discovery Core (LangGraph)"
        H --> SH[Structural-hole finder<br/>pure Cypher / in-memory]
        SH --> SY[Synthesizer Agent]
        V --> SY
        SY --> SK[Skeptic Agent<br/>contradiction scan + scoring]
        SK -->|score < 7 → refine with critique| SY
        SK -->|score ≥ 7 or max iterations| R[Markdown discovery report]
    end
```

### The GraphRAG trick: structural holes

Cross-domain breakthroughs usually hide where *nobody has drawn the edge yet*. For every pair of
entities from different domains that share ≥ 1 intermediate neighbor but have no direct relation,
Synapse surfaces them as a ranked bridge candidate:

```cypher
MATCH (a), (b) WHERE a.domain <> b.domain
  AND NOT EXISTS { MATCH (a)-[:RELATION]-(b) }          // no direct edge = the hole
  MATCH (a)-[:RELATION]-(c)-[:RELATION]-(b)             // but shared intermediates exist
RETURN a, b, collect(DISTINCT c) ...
```

Pure Cypher — runs on Neo4j Community Edition, no APOC.

### The agent swarm

| Agent | Role | Guardrail |
|---|---|---|
| **Archivist** | PDF/figure extraction (unstructured → pypdf ladder, optional Qwen-VL chart parsing) | repeated-header stripping, de-hyphenation |
| **Ontologist** | LLM entity/relation extraction → validated into Neo4j + Qdrant | type/kind whitelists, unknown endpoints dropped, casing-normalized merges |
| **Synthesizer** | Picks a bridge, gathers vector evidence from both sides, drafts a causal-chain hypothesis | rotates focus across iterations, addresses prior critique |
| **Skeptic** | Independent contradiction scan of the corpus, then scores & critiques | fail-closed: unparseable review ⇒ forced revise; REJECT caps score |

The loop is a LangGraph `StateGraph` with a conditional edge: **accept** (score ≥ 7) → END,
**refine** → back to the Synthesizer with the critique attached, capped at `max_iterations`
(default 4).

---

## 📁 Project layout

```
src/
├── agents/          # LangGraph swarm: state, synthesizer, skeptic, workflow
├── config/          # Typed dataclass settings (YAML + env overrides)
├── graph/           # GraphRAG: Neo4j driver, in-memory store, Qdrant store,
│                    #   Ontologist pipeline, structural-hole queries, demo corpus
├── ingestion/       # arXiv/PubMed/OpenAlex adapters, Kafka producer + spool,
│                    #   PDF extraction, PySpark ETL
└── models/          # vLLM/OpenAI-compatible client, MockLLM, prompts, embedders
dags/                # Airflow DAG (daily ingest → clean → build)
tests/               # 189 hermetic tests (+ 2-test live integration suite)
notebooks/           # GraphRAG playground
```

## ⚙️ Configuration

Defaults in [`src/config/settings.yaml`](src/config/settings.yaml); override any leaf with env
vars using double underscores:

```bash
SYNAPSE_LLM__MODEL=Qwen/Qwen2.5-14B-Instruct
SYNAPSE_NEO4J__URI=bolt://myhost:7687
SYNAPSE_DISCOVERY__ACCEPT_THRESHOLD=8.0
```

Key knobs: `discovery.accept_threshold` (7.0), `discovery.max_iterations` (4),
`discovery.bridge_limit` (8), `kafka.spool_dir`, `qdrant.local_mode`.

## 🧪 Quality gates

```bash
make ci             # lint + types + tests + all three gauntlet gates below
make gates-crap     # coverage run -> CRAP <= 6 for every src function
make gates-mutation # mutation testing: zero surviving mutants (scoped per package)
make gates-deps     # dependency-direction rules (rules.json)
pytest -m integration   # opt-in: needs live Neo4j/Qdrant (docker compose up -d neo4j qdrant)
```

Every test is hermetic by design — mocked HTTP transports, embedded Qdrant, scripted mock LLM —
so CI needs zero services. The same gates run in GitHub Actions
(`.github/workflows/ci.yml`); pre-commit hooks keep formatting honest.

## 🗺️ Roadmap

- [x] **Phase 1:** Core GraphRAG + LangGraph swarm, offline-runnable demo, hermetic test suite
- [x] **Phase 1.5:** Streaming ingestion (Kafka + spool fallback), Airflow DAG, Spark ETL path
- [ ] **Phase 2:** Spark at true terabyte scale (partitioned S3 staging, checkpointing)
- [ ] **Phase 3:** Multi-modal VLM integration (Qwen-VL) parsing scientific charts into graph nodes
- [ ] **Phase 4:** Web UI to visualize the Neo4j graph and agent reasoning traces in real time

## 🤝 Contributing

Issues and PRs welcome — see [CONTRIBUTING.md](CONTRIBUTING.md). Run `make setup && make ci`
before submitting.

## 📜 License

Distributed under the MIT License — see [LICENSE](LICENSE).
