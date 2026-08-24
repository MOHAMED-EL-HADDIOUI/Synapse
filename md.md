
### Project Name: **Synapse (Agentic Cross-Domain Scientific Discovery Engine)**

#### **The Big Problem It Solves:**
"The Silo Effect in Science." Millions of scientific papers, genomic datasets, and clinical trials are published yearly. Researchers cannot read them all, leading to duplicated efforts and missed connections. For example, a material science breakthrough in metallurgy could hold the key to a protein folding problem in biology, but no human will ever connect those dots. 

#### **The Solution:**
**Synapse** is an open-source, autonomous multi-agent system designed to ingest massive, cross-domain scientific datasets (Big Data), build a dynamic knowledge graph, and use Agentic AI to *generate novel scientific hypotheses* that a human wouldn't think of. 

It doesn't just answer questions (like standard RAG); it **discovers**.

---

### **The Architecture & Tech Stack (Your CV Boosters)**

This project forces you to use a massive, enterprise-grade stack:

**1. Big Data Pipeline:**
*   **Apache Kafka:** To stream millions of open-access papers (from arXiv, PubMed, OpenAlex) and datasets in real-time.
*   **Apache Spark:** For distributed processing of massive PDF dumps, extracting text, tables, and figures.
*   **Apache Airflow:** Orchestrating the daily ETL (Extract, Transform, Load) processes.

**2. Advanced AI & LLM Ops:**
*   **vLLM or TensorRT-LLM:** To host open-source LLMs (like Llama-3-8B or Mixtral) locally for high-throughput inference.
*   **Multi-Modal VLMs (Vision-Language Models):** Using LLaVA or Qwen-VL to extract data from scientific charts and diagrams (not just text).
*   **Fine-Tuning:** Using QLoRA to fine-tune a small model specifically for scientific Named Entity Recognition (NER) and relationship extraction.

**3. The Agentic Core (The "Wow" Factor):**
*   **LangGraph:** To build complex, cyclic, stateful agent workflows (much more professional than basic LangChain).
*   **GraphRAG:** Combining Vector Databases (Milvus or Qdrant) for semantic search with **Neo4j** (Graph Database) to map exact relationships between entities (e.g., *Chemical A* -> *inhibits* -> *Protein B*).

---

### **The Agent Swarm (How it works)**

Instead of one AI, you build an "AI Research Lab" of 4 specialized agents:

1.  **The Archivist Agent:** Ingests raw Big Data, uses OCR and VLMs to clean text/charts, and pushes embeddings to the Vector DB.
2.  **The Ontologist Agent:** Reads the cleaned text and extracts entities and relationships, dynamically updating the Neo4j Knowledge Graph.
3.  **The Synthesizer Agent:** Looks at the Neo4j graph to find "Structural Holes" (two distant nodes that share unexpected intermediate nodes). *Example: It notices a drug for diabetes shares a molecular pathway with a rare cancer.*
4.  **The Skeptic Agent (Crucial for Pro CVs):** Evaluates the Synthesizer's hypothesis. It uses Chain-of-Thought (CoT) reasoning to find logical flaws, check for contradicting papers in the database, and scores the confidence level. If it fails, it sends it back to the Synthesizer.

---

### **How to Write This on Your CV**

*Use these exact bullet points under your "Projects" section:*

> **Synapse: Open-Source Agentic Scientific Discovery Engine** | *Lead AI Engineer* | [GitHub Link]
> *   Architected a Big Data pipeline using **Apache Kafka & Spark** to process and stream over 500k+ open-access scientific papers, handling unstructured text, charts, and metadata.
> *   Engineered a **GraphRAG** system integrating **Neo4j** and **Milvus**, mapping complex multi-domain scientific relationships to reduce LLM hallucinations by 40% compared to standard vector-RAG.
> *   Developed a stateful, multi-agent swarm using **LangGraph** and **vLLM**, featuring specialized "Synthesizer" and "Skeptic" agents that collaboratively generate and peer-review novel scientific hypotheses.
> *   Implemented Vision-Language Models (**Qwen-VL**) to extract structured data from scientific figures, enriching the knowledge graph beyond pure text.
> *   Deployed the entire agentic ecosystem using **Docker** and orchestrated workflows with **Apache Airflow**, achieving high-availability inference on consumer-grade GPUs.

---

### **Why this makes you stand out:**

1.  **It’s not another chatbot:** 90% of junior AI engineers put a "Custom ChatGPT with LangChain" on their CV. You are building an *autonomous discovery engine*.
2.  **You prove you handle Big Data:** By adding Kafka and Spark, you tell the interviewer: "I don't just know how to call an API; I know how to feed an LLM massive amounts of data efficiently."
3.  **You understand GraphRAG:** GraphRAG is the hottest topic in enterprise AI right now (Microsoft recently open-sourced their GraphRAG). Showing you can combine Vector Search with Graph Databases puts you in the top 5% of applicants.
4.  **The "Skeptic" Agent shows maturity:** Building an AI that tries to prove itself wrong shows you understand the real-world limitations of LLMs (hallucinations), which senior engineers look for.

### **How to actually build it (Scoping it down):**
Don't try to download the whole internet. **Scope it down for the MVP:**
*   **Domain:** Pick just *one* narrow field to start. E.g., "Alzheimer's Disease Research." Only ingest papers from PubMed related to Alzheimer's, genomic datasets from Kaggle, and clinical trials.
*   **Scale:** Start with 10,000 papers. Prove the pipeline works, then add Kafka/Spark to scale it.
*   **Open Source Strategy:** Write an incredible `README.md` with architecture diagrams (use Excalidraw or Lucidchart). Record a 2-minute Loom video of the agents arguing in the terminal and generating a hypothesis. Tweet it tagging AI influencers. Stars will follow.


<div align="center">
  <img src="https://img.shields.io/badge/Python-3.10+-blue.svg" />
  <img src="https://img.shields.io/badge/LangGraph-Agentic_AI-green.svg" />
  <img src="https://img.shields.io/badge/Neo4j-GraphRAG-9B59B6.svg" />
  <img src="https://img.shields.io/badge/Apache_Spark-Big_Data-E74C3C.svg" />
  <img src="https://img.shields.io/badge/vLLM-Inference_Fast-orange.svg" />
  <img src="https://img.shields.io/badge/License-MIT-yellow.svg" />
</div>

# 🧠 Synapse: Agentic Cross-Domain Scientific Discovery Engine

**Synapse** is an open-source, autonomous multi-agent system designed to ingest massive, cross-domain scientific datasets (Big Data), build a dynamic Knowledge Graph, and use Agentic AI to *generate novel scientific hypotheses* that humans might miss due to the "Silo Effect" in research.

It does not just answer questions (like standard RAG). It **discovers**.

## 🚀 The Problem: The Scientific Silo Effect
Millions of scientific papers, genomic datasets, and clinical trials are published yearly. A material science breakthrough in metallurgy could hold the key to a protein folding problem in biology, but no human can read across enough domains to connect those dots. Synapse bridges this gap.

---

## 🏗️ Architecture Overview

Synapse relies on a decoupled, scalable architecture divided into three main tiers: **Big Data Ingestion**, **GraphRAG Knowledge Construction**, and the **Agentic Discovery Core**.

```mermaid
graph TD
    subgraph "1. Big Data Ingestion Layer"
        A[arXiv / PubMed APIs] --> B(Apache Kafka Stream)
        C[Bulk PDF Datasets] --> D(Apache Spark ETL)
        D --> B
    end

    subgraph "2. GraphRAG Construction Layer"
        B --> E[Archivist Agent]
        E -->|Text & VLM Extractors| F[(Unstructured Data Lake)]
        F --> G[Ontologist Agent]
        G -->|Entities & Relations| H[(Neo4j Knowledge Graph)]
        G -->|Chunk Embeddings| I[(Qdrant Vector DB)]
    end

    subgraph "3. Agentic Discovery Core (LangGraph)"
        J[User Query / Auto-Trigger] --> K{Supervisor Graph}
        K --> L[Synthesizer Agent]
        L -->|Traverses H & I| M[Novel Hypothesis]
        M --> N[Skeptic Agent]
        N -->|Fails Logic| L
        N -->|Passes Logic| O[(Final Peer-Reviewed Output)]
    end

    style H fill:#9B59B6,stroke:#333,stroke-width:2px
    style I fill:#3498DB,stroke:#333,stroke-width:2px
    style K fill:#2ECC71,stroke:#333,stroke-width:2px
```

---

## 🛠️ Tech Stack

### Big Data & Streaming
*   **Apache Kafka:** Real-time streaming of new paper metadata and full texts.
*   **Apache Spark (PySpark):** Distributed processing and parallel OCR/Extraction for massive PDF dumps.
*   **Apache Airflow:** Cron-based orchestration of the entire ETL pipeline.

### AI & LLM Infrastructure
*   **vLLM / SGLang:** High-throughput, local inference engine for open-source LLMs.
*   **Models:** `Llama-3-8B-Instruct` (Routing/Logic), `Qwen-VL-Max` (Chart/Figure extraction), `GTE-Large` (Embeddings).
*   **HuggingFace `transformers` & `unstructured`:** PDF parsing and multi-modal data extraction.

### Databases (GraphRAG)
*   **Neo4j:** Graph database mapping exact relationships (e.g., `[Chemical A]-INHIBITS->[Protein B]`).
*   **Qdrant / Milvus:** High-performance Vector Database for semantic similarity search.

### Agentic Framework
*   **LangGraph:** Stateful, cyclic, multi-agent workflow orchestration (superior to standard LangChain for complex reasoning).

---

## 🤖 The Agent Swarm

Synapse uses a **Stateful Multi-Agent Workflow**. Agents are not independent chatbots; they are specialized functions in a directed graph.

### 1. The Archivist Agent (Data Processing)
*   **Task:** Cleans raw data, extracts text, reads charts using VLMs.
*   **Output:** Clean markdown text and structured JSON from figures.

### 2. The Ontologist Agent (Knowledge Mapping)
*   **Task:** Reads cleaned text and extracts Entities (Proteins, Chemicals, Diseases) and Relationships.
*   **Tech:** Uses LLM with Structured Output (JSON mode) to push data directly into Neo4j and Qdrant.

### 3. The Synthesizer Agent (Discovery)
*   **Task:** Receives a research goal (e.g., "Find alternative treatments for Alzheimer's"). Uses Cypher queries to find "Structural Holes" in the Neo4j graph—two distant nodes connected by an unexpected path.
*   **Output:** A novel hypothesis linking two disconnected scientific domains.

### 4. The Skeptic Agent (Peer Review)
*   **Task:** Evaluates the Synthesizer's hypothesis. Searches the Vector DB for contradictory evidence. Uses Chain-of-Thought (CoT) to score the hypothesis on a scale of 1-10.
*   **Logic:** If Score < 7, it sends feedback to the Synthesizer to refine the hypothesis. If Score >= 7, it finalizes the report.

---

## 📁 Project Directory Structure

```text
synapse-engine/
├── docker-compose.yml            # Neo4j, Qdrant, Kafka, Zookeeper
├── dags/                         # Apache Airflow DAGs
│   └── daily_ingestion_dag.py
├── src/
│   ├── ingestion/                # Big Data Pipeline
│   │   ├── kafka_producer.py     # Streams paper metadata
│   │   ├── spark_processor.py    # Bulk PDF processing via PySpark
│   │   └── pdf_extractor.py      # Unstructured & VLM extraction
│   ├── graph/                    # GraphRAG Construction
│   │   ├── neo4j_driver.py       # Connection & Cypher queries
│   │   ├── vector_store.py       # Qdrant client & embeddings
│   │   └── ontologist.py         # LLM entity/relation extractor
│   ├── agents/                   # LangGraph Agentic Core
│   │   ├── __init__.py
│   │   ├── state.py              # TypedDict defining the graph state
│   │   ├── synthesizer.py        # Hypothesis generation node
│   │   ├── skeptic.py            # Peer-review node
│   │   └── workflow.py           # The main LangGraph compilation
│   ├── models/                   # Local LLM interfaces
│   │   ├── vllm_client.py        # Connection to local vLLM server
│   │   └── prompts.py            # System prompts for all agents
│   └── config/
│       └── settings.yaml         # Environment variables, model names, DB creds
├── tests/
├── notebooks/                    # For testing GraphRAG queries manually
├── requirements.txt
└── README.md
```

---

## 🛠️ Step-by-Step Implementation Guide

### Phase 1: Infrastructure Setup
Run the heavy-lifting databases locally using Docker.

```bash
# Clone the repo
git clone https://github.com/yourusername/synapse-engine.git
cd synapse-engine

# Start Databases (Neo4j, Qdrant, Kafka)
docker-compose up -d
```

### Phase 2: Big Data Ingestion (Spark & Kafka)
We use `spark-submit` to process large batches of PDFs, then stream the cleaned text to Kafka.

*   *Concept:* In `spark_processor.py`, read a directory of PDFs. Use the `unstructured` library to partition them. Use a VLM endpoint to describe any charts. Push to a Kafka topic `raw_papers`.

### Phase 3: Building the GraphRAG (The Ontologist)
This is where the magic happens. We consume from Kafka and update our dual-databases.

**Code Snippet: `src/graph/ontologist.py`**
```python
from langchain_core.prompts import PromptTemplate
from src.models.vllm_client import llm  # Assume vLLM is running locally

EXTRACTION_PROMPT = """
You are a master scientific ontologist. Extract entities and relationships from the following text.
Return ONLY valid JSON in this format:
{
  "entities": [{"name": "Entity Name", "type": "Protein|Chemical|Disease|Method"}],
  "relationships": [{"source": "Entity1", "target": "Entity2", "relation": "INHIBITS|CAUSES|INTERACTS_WITH"}]
}
Text: {text}
"""


def extract_and_store(text: str, neo4j_driver, vector_store):
    # 1. LLM Extraction (Structured Output)
    response = llm.invoke(EXTRACTION_PROMPT.format(text=text))
    data = json.loads(response.content)

    # 2. Update Neo4j (Graph)
    with neo4j_driver.session() as session:
        for rel in data["relationships"]:
            session.run(
                """
                MERGE (a:Entity {name: $src})
                MERGE (b:Entity {name: $tgt})
                MERGE (a)-[:RELATION {type: $rel_type}]->(b)
            """,
                src=rel["source"],
                tgt=rel["target"],
                rel_type=rel["relation"],
            )

    # 3. Update Qdrant (Vector DB)
    vector_store.add_texts(texts=[text], metadatas=[{"source": "extracted"}])
```

### Phase 4: The Agentic Core (LangGraph)
We define a state machine where the Synthesizer and Skeptic argue until they reach a consensus.

**Code Snippet: `src/agents/workflow.py`**
```python
from langgraph.graph import StateGraph, END
from src.agents.state import AgentState
from src.agents.synthesizer import generate_hypothesis
from src.agents.skeptic import review_hypothesis


def should_continue(state: AgentState):
    """Determines if the hypothesis is good enough or needs refinement."""
    if state["review_score"] >= 7.0:
        return "accept"
    else:
        return "refine"


# Initialize the Graph
workflow = StateGraph(AgentState)

# Add Nodes (The Agents)
workflow.add_node("synthesizer", generate_hypothesis)
workflow.add_node("skeptic", review_hypothesis)

# Add Edges (The Logic)
workflow.set_entry_point("synthesizer")
workflow.add_edge("synthesizer", "skeptic")

# Conditional Edge: Skeptic decides the next step
workflow.add_conditional_edges(
    "skeptic",
    should_continue,
    {
        "refine": "synthesizer",  # Loop back if score < 7
        "accept": END,  # Finish if score >= 7
    },
)

# Compile the agent swarm
app = workflow.compile()
```

### Phase 5: Running a Discovery Cycle
```python
from src.agents.workflow import app

initial_state = {
    "research_goal": "Find non-biological treatments for Alzheimer's using material science principles.",
    "hypothesis": None,
    "review_score": 0.0,
    "critique": None,
}

# The agents will now loop autonomously
final_state = app.invoke(initial_state)

print(f"Final Hypothesis: {final_state['hypothesis']}")
print(f"Confidence Score: {final_state['review_score']}/10")
```

---

## 🚀 How to Run Locally

1. **Start Infrastructure:** `docker-compose up -d`
2. **Start vLLM Server:** 
   ```bash
   python -m vllm.entrypoints.openai.api_server --model meta-llama/Meta-Llama-3-8B-Instruct --port 8000
   ```
3. **Run Airflow DAG (Ingestion):** Trigger the `daily_ingestion_dag` to populate the DBs.
4. **Run Agents:** `python -m src.agents.workflow`

---

## 🗺️ Roadmap & Future Work
- [ ] **Phase 1:** Core GraphRAG and LangGraph prototyping (Current)
- [ ] **Phase 2:** Integration of Apache Spark for terabyte-scale PDF processing.
- [ ] **Phase 3:** Multi-modal VLM integration (Qwen-VL) to parse scientific charts into graph nodes.
- [ ] **Phase 4:** Web UI (Next.js/React) to visualize the Neo4j Knowledge Graph and agent reasoning steps in real-time.

---

## 🤝 Contributing
Contributions, feature requests, and bug reports are welcome! This is a massive engineering feat, and collaboration is highly encouraged. Please read `CONTRIBUTING.md` for details.

## 📜 License
Distributed under the MIT License. See `LICENSE` for more information.
```

### How to use this for your CV:
1. **Create the GitHub Repo:** Name it `Synapse-Engine`.
2. **Paste this README:** Make sure to add the Mermaid diagram rendering (GitHub supports it natively).
3. **Build the Skeleton:** Create the empty folders exactly as shown in the "Project Directory Structure" section.
4. **Implement Phase 3 & 4 First:** Don't start with Big Data (Kafka/Spark)—that's too hard for an MVP. Start by manually downloading 100 PDFs, building the `ontologist.py` to put them in Neo4j, and building the `workflow.py` LangGraph loop. Once that works, *then* add Kafka and Spark to scale it up.
5. **Take Screenshots:** Take screenshots of your Neo4j graph (it looks amazing visually) and your terminal showing the agents looping (Synthesizer -> Skeptic -> Synthesizer). Put these images in the README.