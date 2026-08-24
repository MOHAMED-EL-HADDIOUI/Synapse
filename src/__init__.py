"""Synapse — Agentic Cross-Domain Scientific Discovery Engine.

Subpackages
-----------
``src.ingestion``  Big Data pipeline: source fetchers, Kafka streaming, Spark ETL, PDF extraction.
``src.graph``      GraphRAG construction: Neo4j knowledge graph, Qdrant vectors, Ontologist agent.
``src.agents``     LangGraph discovery core: Synthesizer <-> Skeptic hypothesis loop.
``src.models``     LLM/embedding clients and prompt templates.
"""

__version__ = "0.1.0"
