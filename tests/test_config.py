"""Config resolution: defaults <- YAML <- env overrides."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import pytest

from src.config import ConfigError, LLMConfig, load_config
from src.config import config as config_mod
from src.config.config import _coerce, get_settings, resolve_config_path


def test_defaults_are_sane():
    settings = load_config()  # packaged settings.yaml ships safe defaults
    assert settings.llm.provider == "mock"
    assert 0 < settings.discovery.accept_threshold <= 10
    assert settings.discovery.max_iterations >= 1
    assert settings.qdrant.collection


def test_yaml_overrides_defaults(tmp_path: Path):
    config_file = tmp_path / "settings.yaml"
    config_file.write_text(
        """
llm:
  model: my-local-model
discovery:
  accept_threshold: 8.5
""",
        encoding="utf-8",
    )
    settings = load_config(config_file)
    assert settings.llm.model == "my-local-model"
    assert settings.discovery.accept_threshold == 8.5
    # untouched sections keep defaults
    assert isinstance(settings.llm, LLMConfig)
    assert settings.neo4j.username == "neo4j"


def test_env_overrides_yaml(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    config_file = tmp_path / "settings.yaml"
    config_file.write_text("llm:\n  model: from-yaml\n", encoding="utf-8")
    monkeypatch.setenv("SYNAPSE_LLM__MODEL", "from-env")
    monkeypatch.setenv("SYNAPSE_DISCOVERY_ACCEPT_THRESHOLD", "9.5")
    monkeypatch.setenv("SYNAPSE_QDRANT_LOCAL_MODE", "true")

    settings = load_config(config_file)
    assert settings.llm.model == "from-env"  # nested __ separator wins
    assert settings.discovery.accept_threshold == 9.5  # flat _ separator + str->float coercion
    assert settings.qdrant.local_mode is True  # bool coercion


def test_invalid_bool_raises(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("SYNAPSE_QDRANT_LOCAL_MODE", "maybe")
    with pytest.raises(ConfigError):
        load_config()


def test_unknown_section_ignored(tmp_path: Path):
    config_file = tmp_path / "settings.yaml"
    config_file.write_text("not_a_section:\n  key: 1\n", encoding="utf-8")
    settings = load_config(config_file)  # must not raise
    assert settings.llm.provider == "mock"


# --------------------------------------------------------------------------- #
# Gauntlet hardening: coercion branches, config-path precedence, cache
# --------------------------------------------------------------------------- #


def test_coerce_string_and_none_targets():
    assert _coerce(42, "", "f") == "42"  # str target stringifies numbers
    assert _coerce("keep", None, "f") == "keep"
    assert _coerce(7, None, "f") == "7"


def test_coerce_scalar_dispatches_by_current_type():
    assert _coerce("on", False, "f") is True
    assert _coerce("42", 0, "f") == 42
    assert _coerce("3.5", 0.0, "f") == 3.5


def test_coerce_int_target_rejects_garbage():
    with pytest.raises(ValueError):
        _coerce("not-a-number", 0, "discovery.iterations")


def test_coerce_list_and_dict_targets_parse_json():
    assert _coerce('[1, "a"]', [], "f") == [1, "a"]
    assert _coerce('{"k": 2}', {}, "f") == {"k": 2}
    assert _coerce([1, 2], [], "f") == [1, 2]  # already-native passthrough


def test_coerce_list_target_rejects_malformed_json():
    with pytest.raises(json.JSONDecodeError):
        _coerce("[broken", [], "f")


def test_resolve_config_path_precedence(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    explicit = tmp_path / "explicit.yaml"
    explicit.write_text("llm:\n  provider: mock\n", encoding="utf-8")
    from_env = tmp_path / "from_env.yaml"
    from_env.write_text("llm:\n  provider: mock\n", encoding="utf-8")
    packaged = tmp_path / "packaged.yaml"
    packaged.write_text("llm:\n  provider: mock\n", encoding="utf-8")

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(config_mod, "_packaged_yaml", lambda: packaged)

    assert resolve_config_path() == packaged  # fallback when nothing else exists

    (tmp_path / "settings.yaml").write_text("llm:\n  provider: mock\n", encoding="utf-8")
    assert resolve_config_path() == tmp_path / "settings.yaml"  # cwd beats packaged

    monkeypatch.setenv("SYNAPSE_CONFIG", str(from_env))
    assert resolve_config_path() == from_env  # env beats cwd

    assert resolve_config_path(explicit) == explicit  # explicit always wins

    monkeypatch.delenv("SYNAPSE_CONFIG")
    (tmp_path / "settings.yaml").unlink()
    packaged.unlink()
    with pytest.raises(ConfigError):
        resolve_config_path()  # nothing exists anywhere now


def test_get_settings_caches_until_refresh():
    first = get_settings()
    second = get_settings()

    assert first is second  # cached instance reused

    refreshed = get_settings(refresh=True)

    assert refreshed is not first


# -- branch coverage: coercion fallbacks, section merge, YAML shape validation --


def test_coerce_fallback_and_bool_false_paths():
    assert _coerce("off", False, "qdrant.local_mode") is False
    sentinel = object()  # non-scalar, non-container default -> pass-through
    assert _coerce(sentinel, 1j, "weird.field") is sentinel


def test_apply_section_unknown_key_and_nested_dataclass():
    llm = LLMConfig()
    config_mod._apply_section(llm, {"bogus_key": 1}, "llm")  # unknown key ignored
    assert llm.model == "meta-llama/Meta-Llama-3-8B-Instruct"

    settings = config_mod.Settings()
    config_mod._apply_section(settings, {"llm": {"temperature": "0.7"}}, "settings")
    assert settings.llm.temperature == pytest.approx(0.7)


def test_apply_env_overrides_skips_non_dataclass_sections(
    monkeypatch: pytest.MonkeyPatch,
):
    @dataclasses.dataclass
    class MixedRoot:
        llm: LLMConfig = dataclasses.field(default_factory=LLMConfig)
        label: str = "keep"

    # _apply_env_overrides walks fields(Settings); point that name at our mixed root
    monkeypatch.setattr(config_mod, "Settings", MixedRoot)
    root = MixedRoot()
    config_mod._apply_env_overrides(root)  # must not choke on the plain-str field
    assert root.label == "keep"


def test_load_config_rejects_non_mapping_yaml(tmp_path: Path):
    bad_top = tmp_path / "bad_top.yaml"
    bad_top.write_text("- one\n- two\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="top-level YAML must be a mapping"):
        load_config(bad_top)

    bad_section = tmp_path / "bad_section.yaml"
    bad_section.write_text("llm: just-a-string\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="section 'llm' must be a mapping"):
        load_config(bad_section)


def test_env_bool_false_override(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("SYNAPSE_QDRANT__LOCAL_MODE", "false")
    settings = get_settings(refresh=True)
    assert settings.qdrant.local_mode is False


# --------------------------------------------------------------------------- #
# Gauntlet survivors: packaged-YAML fallback + non-mapping section payloads
# --------------------------------------------------------------------------- #


def test_packaged_yaml_falls_back_to_module_dir_when_importlib_fails(
    monkeypatch: pytest.MonkeyPatch,
):
    """Exotic installs (zipimport etc.) must fall back to the on-disk module dir."""

    def raise_missing(*_args, **_kwargs):
        raise FileNotFoundError("settings.yaml is not packaged in this install")

    monkeypatch.setattr(config_mod.resources, "files", raise_missing)
    assert config_mod._packaged_yaml() == Path(config_mod.__file__).parent / "settings.yaml"


def test_apply_section_overwrites_dataclass_field_with_non_mapping_value():
    """Only dict payloads deep-merge; scalars replace the field wholesale."""
    settings = config_mod.Settings()
    config_mod._apply_section(settings, {"llm": "oops"}, "settings")
    assert settings.llm == "oops"
