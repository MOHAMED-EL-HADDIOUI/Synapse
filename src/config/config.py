"""Typed configuration with YAML defaults + ``SYNAPSE_*`` env-var overrides.

Resolution order (lowest -> highest precedence):
    1. Dataclass defaults
    2. Packaged ``settings.yaml`` (or a file named by ``$SYNAPSE_CONFIG`` / ``./settings.yaml``)
    3. Environment variables ``SYNAPSE_<SECTION>__<FIELD>`` (``_`` or ``__`` both work as separator)

Example::

    from src.config import load_config

    cfg = load_config("my-settings.yaml")   # explicit path wins
    cfg.llm.base_url                        # http://localhost:8000/v1
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass, field, fields, is_dataclass
from importlib import resources
from pathlib import Path
from typing import Any

import yaml

logger = logging.getLogger(__name__)

ENV_PREFIX = "SYNAPSE_"


class ConfigError(ValueError):
    """Raised when configuration cannot be loaded or parsed."""


@dataclass(slots=True)
class LLMConfig:
    provider: str = "mock"  # "mock" | "openai-compatible"
    base_url: str = "http://localhost:8000/v1"
    model: str = "meta-llama/Meta-Llama-3-8B-Instruct"
    api_key: str = "EMPTY"
    temperature: float = 0.3
    max_tokens: int = 1400
    request_timeout: float = 120.0
    max_retries: int = 3


@dataclass(slots=True)
class EmbeddingsConfig:
    provider: str = "hash"  # "openai-compatible" | "hash"
    model: str = "thenlper/gte-large"
    base_url: str = "http://localhost:8000/v1"  # vLLM ``--task embed`` / Ollama endpoint
    api_key: str = "EMPTY"
    dim: int = 384
    batch_size: int = 64


@dataclass(slots=True)
class Neo4jConfig:
    uri: str = "bolt://localhost:7687"
    username: str = "neo4j"
    password: str = "synapse-password"
    database: str = "neo4j"


@dataclass(slots=True)
class QdrantConfig:
    url: str = "http://localhost:6333"
    api_key: str = ""
    collection: str = "synapse_chunks"
    local_mode: bool = False


@dataclass(slots=True)
class KafkaConfig:
    bootstrap_servers: str = "localhost:9092"
    topic_raw: str = "raw_papers"
    topic_cleaned: str = "cleaned_papers"
    group_id: str = "synapse-ontologist"
    poll_timeout_seconds: float = 5.0
    spool_dir: str = "data/spool"


@dataclass(slots=True)
class IngestionConfig:
    mailto: str = "you@example.edu"
    rate_limit_rps: float = 1.0
    page_size: int = 50
    max_records: int = 200


@dataclass(slots=True)
class DiscoveryConfig:
    accept_threshold: float = 7.0
    max_iterations: int = 4
    bridge_limit: int = 8
    evidence_top_k: int = 4


@dataclass(slots=True)
class LoggingConfig:
    level: str = "INFO"


@dataclass(slots=True)
class Settings:
    llm: LLMConfig = field(default_factory=LLMConfig)
    embeddings: EmbeddingsConfig = field(default_factory=EmbeddingsConfig)
    neo4j: Neo4jConfig = field(default_factory=Neo4jConfig)
    qdrant: QdrantConfig = field(default_factory=QdrantConfig)
    kafka: KafkaConfig = field(default_factory=KafkaConfig)
    ingestion: IngestionConfig = field(default_factory=IngestionConfig)
    discovery: DiscoveryConfig = field(default_factory=DiscoveryConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)


# --------------------------------------------------------------------------- #
# YAML loading
# --------------------------------------------------------------------------- #


def _packaged_yaml() -> Path:
    """Path of settings.yaml shipped inside the package (works for wheel installs)."""
    try:
        return Path(str(resources.files("src.config").joinpath("settings.yaml")))
    except (FileNotFoundError, ModuleNotFoundError):  # pragma: no cover - exotic installs
        return Path(__file__).parent / "settings.yaml"


def resolve_config_path(explicit: str | os.PathLike[str] | None = None) -> Path:
    """Pick the config file to load: explicit arg > $SYNAPSE_CONFIG > ./settings.yaml > packaged."""
    candidates: list[Path] = []
    if explicit is not None:
        candidates.append(Path(explicit))
    if env_path := os.environ.get(f"{ENV_PREFIX}CONFIG"):
        candidates.append(Path(env_path))
    candidates.append(Path.cwd() / "settings.yaml")
    candidates.append(_packaged_yaml())

    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise ConfigError("No settings.yaml found. Pass an explicit path or set $SYNAPSE_CONFIG.")


def _parse_bool(raw: Any, field_name: str) -> bool:
    if isinstance(raw, bool):
        return raw
    lowered = str(raw).strip().lower()
    if lowered in {"1", "true", "yes", "on"}:
        return True
    if lowered in {"0", "false", "no", "off"}:
        return False
    raise ConfigError(f"{field_name}: cannot parse {raw!r} as bool")


def _coerce_scalar(raw: Any, current: bool | int | float, field_name: str) -> Any:
    """Convert a YAML/env string into the declared scalar type."""
    if isinstance(current, bool):
        return _parse_bool(raw, field_name)
    if isinstance(current, int):
        return int(raw)
    return float(raw)


def _coerce_text(raw: Any) -> Any:
    return raw if isinstance(raw, str) else str(raw)


def _coerce_container(raw: Any) -> Any:
    return json.loads(raw) if isinstance(raw, str) else raw


def _coerce(raw: Any, current: Any, field_name: str) -> Any:
    """Convert a YAML/env string into the type of the existing default value."""
    if current is None or isinstance(current, str):
        return _coerce_text(raw)
    if isinstance(current, bool | int | float):
        return _coerce_scalar(raw, current, field_name)
    if isinstance(current, list | dict):
        return _coerce_container(raw)
    return raw


def _apply_section(instance: Any, patch: dict[str, Any], section: str) -> None:
    """Deep-merge a mapping into a dataclass instance in place."""
    for key, value in patch.items():
        if not hasattr(instance, key):
            logger.debug("Ignoring unknown %s.%s", section, key)
            continue
        current = getattr(instance, key)
        if is_dataclass(current) and isinstance(value, dict):
            _apply_section(current, value, f"{section}.{key}")
        else:
            setattr(instance, key, _coerce(value, current, f"{section}.{key}"))


def _apply_env_overrides(settings: Settings) -> None:
    """Apply SYNAPSE_<SECTION>__<FIELD> (also SECTION_FIELD) environment overrides."""
    for section_field in fields(Settings):
        section_name = section_field.name
        section_obj = getattr(settings, section_name)
        if not is_dataclass(section_obj):
            continue
        for item_field in fields(section_obj):
            flat = f"{ENV_PREFIX}{section_name.upper()}_{item_field.name.upper()}"
            nested = f"{ENV_PREFIX}{section_name.upper()}__{item_field.name.upper()}"
            raw = os.environ.get(nested, os.environ.get(flat))
            if raw is not None:
                _apply_section(
                    section_obj,
                    {item_field.name: raw},
                    section_name,
                )
                logger.debug("Env override %s applied", nested)


def load_config(path: str | os.PathLike[str] | None = None) -> Settings:
    """Build a fully-merged :class:`Settings` (defaults <- yaml <- env)."""
    settings = Settings()
    config_path = resolve_config_path(path)
    payload = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    if not isinstance(payload, dict):
        raise ConfigError(f"{config_path}: top-level YAML must be a mapping")
    for section_name, section_value in payload.items():
        if not isinstance(section_value, dict):
            raise ConfigError(f"{config_path}: section '{section_name}' must be a mapping")
        target = getattr(settings, section_name, None)
        if not is_dataclass(target):
            logger.debug("Ignoring unknown config section '%s'", section_name)
            continue
        _apply_section(target, section_value, section_name)

    _apply_env_overrides(settings)
    return settings


_CACHE: dict[tuple[bool, str], Settings] = {}


def get_settings(path: str | os.PathLike[str] | None = None, refresh: bool = False) -> Settings:
    """Cached accessor used across the app; tests pass ``refresh=True`` after mutating env."""
    key = (refresh, str(resolve_config_path(path)))
    if refresh or key not in _CACHE:
        _CACHE[key] = load_config(path)
    return _CACHE[key]


def configure_logging(settings: Settings) -> None:
    """Standard library logging with a compact, grep-friendly format."""
    level = getattr(logging, settings.logging.level.upper(), logging.INFO)
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)-7s %(name)s | %(message)s",
        datefmt="%H:%M:%S",
        force=True,
    )
