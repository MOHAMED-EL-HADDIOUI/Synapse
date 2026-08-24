"""Prompts render; JSON parsing is bulletproof; MockLLM behaves."""

from __future__ import annotations

import pytest

from src.models.prompts import (
    ENTITY_TYPES,
    RELATION_KINDS,
    SKEPTIC_PROMPT,
    SYNTHESIS_PROMPT,
    render_extraction,
)
from src.models.vllm_client import (
    JSONParseError,
    MockLLM,
    invoke_structured,
    parse_json_block,
)

# --------------------------------------------------------------------------- #
# Prompts (string.Template must never choke on JSON braces)
# --------------------------------------------------------------------------- #


def test_extraction_prompt_renders_with_braces_intact():
    prompt = render_extraction(title="A study", text="Curcumin inhibits Amyloid-beta.")
    assert '"entities":' in prompt
    assert "Curcumin inhibits Amyloid-beta." in prompt
    assert ", ".join(ENTITY_TYPES) in prompt


def test_synthesis_and_skeptic_prompts_render():
    synthesis = SYNTHESIS_PROMPT.substitute(
        goal="g", bridges="b", evidence="e", feedback_block="f", focus_pair="p"
    )
    skeptic = SKEPTIC_PROMPT.substitute(
        hypothesis="h",
        causal_chain="- s",
        cited_entities="x",
        contradiction_evidence="c",
        iteration=2,
    )
    assert '"hypothesis_statement":' in synthesis
    assert '"score":' in skeptic


def test_render_extraction_truncates_huge_text():
    huge = "x" * 50_000
    prompt = render_extraction(title="t", text=huge)
    assert len(prompt) < 15_000  # 12k text cap + template overhead


# --------------------------------------------------------------------------- #
# parse_json_block
# --------------------------------------------------------------------------- #


def test_parse_plain_json():
    assert parse_json_block('{"a": 1}') == {"a": 1}


def test_parse_surrounded_by_prose_and_fences():
    reply = 'Here you go:\n```json\n{"entities": [], "relationships": []}\n```\nDone!'
    assert parse_json_block(reply) == {"entities": [], "relationships": []}


def test_parse_braces_inside_strings_do_not_desync():
    reply = '{"text": "set {curly: braces} inside", "n": 2}'
    assert parse_json_block(reply)["n"] == 2


def test_parse_unbalanced_raises():
    with pytest.raises(JSONParseError):
        parse_json_block('{"a": 1')
    with pytest.raises(JSONParseError):
        parse_json_block("no json at all")


def test_parse_non_object_raises():
    with pytest.raises(JSONParseError):
        parse_json_block("[1, 2, 3]")


# --------------------------------------------------------------------------- #
# invoke_structured retry ladder
# --------------------------------------------------------------------------- #


def test_invoke_structured_repairs_bad_json_then_succeeds():
    llm = MockLLM(script=["I think the answer is... not json", '{"ok": true}'])
    result = invoke_structured(llm, "give me json")
    assert result == {"ok": True}
    assert len(llm.calls) == 2
    assert "could not be parsed as JSON" in llm.calls[1]  # repair suffix appended


def test_invoke_structured_gives_up_after_max_attempts():
    llm = MockLLM(script=["garbage"] * 3)
    with pytest.raises(JSONParseError, match="no valid JSON"):
        invoke_structured(llm, "prompt", max_attempts=3)


# --------------------------------------------------------------------------- #
# MockLLM classification
# --------------------------------------------------------------------------- #


def test_mock_llm_extracts_entities_from_text():
    from src.models.prompts import EXTRACTION_PROMPT

    prompt = EXTRACTION_PROMPT.substitute(
        entity_types=", ".join(ENTITY_TYPES),
        relation_kinds=", ".join(RELATION_KINDS),
        title="Metal dyshomeostasis in Alzheimer's Disease",
        text="Copper interacts with Amyloid-beta and causes Oxidative stress in neurons.",
    )
    data = parse_json_block(MockLLM().invoke(prompt).content)
    names = {entity["name"] for entity in data["entities"]}
    assert {"Copper", "Amyloid-beta"} <= names
    assert all(entity["type"] == "Concept" for entity in data["entities"])
    assert data["relationships"], "consecutive entities should be chained"


def test_mock_llm_review_always_accepts():
    reply = MockLLM().invoke("You are the Skeptic agent of Synapse...")
    review = parse_json_block(reply.content)
    assert review["verdict"] == "ACCEPT"
    assert review["score"] >= 7.0


def test_mock_llm_unknown_prompt_kind_raises_helpfully():
    with pytest.raises(ValueError, match="explicit script"):
        MockLLM().invoke("hello there")


# --------------------------------------------------------------------------- #
# VLLMClient transport behavior (fake OpenAI-shaped client injected)
# --------------------------------------------------------------------------- #

from types import SimpleNamespace  # noqa: E402

from src.config import EmbeddingsConfig, LLMConfig  # noqa: E402
from src.models.embeddings import (  # noqa: E402
    HashEmbedder,
    OpenAICompatibleEmbedder,
    get_embedder,
)
from src.models.vllm_client import VLLMClient, get_llm  # noqa: E402


def _completion(content: str, model: str = "test-model"):
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content=content),
                finish_reason="stop",
            )
        ],
        model=model,
    )


class FakeCompletions:
    def __init__(self, replies: list):
        self.replies = list(replies)
        self.calls: list[dict] = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        reply = self.replies.pop(0)
        if isinstance(reply, BaseException):  # KeyboardInterrupt is BaseException, not Exception
            raise reply
        return reply


def _client_with(replies: list) -> tuple[VLLMClient, FakeCompletions]:
    client = VLLMClient(LLMConfig(base_url="http://fake:9/v1", request_timeout=1.0))
    completions = FakeCompletions(replies)
    client._client = SimpleNamespace(chat=SimpleNamespace(completions=completions))
    return client, completions


class APIConnectionError(Exception):
    """Name matches the OpenAI SDK's transient failure class."""


def test_vllm_client_init_and_get_llm_factory():
    settings = LLMConfig(provider="openai-compatible")
    assert isinstance(get_llm(SimpleNamespace(llm=settings)), VLLMClient)
    assert isinstance(get_llm(SimpleNamespace(llm=SimpleNamespace(provider="mock"))), MockLLM)
    with pytest.raises(ValueError, match="Unknown llm.provider"):
        get_llm(SimpleNamespace(llm=SimpleNamespace(provider="psychic")))
    client = VLLMClient(LLMConfig(api_key=""))
    assert client.model  # constructor wires an OpenAI client without contacting anything
    assert client._client is not None


def test_vllm_client_invoke_success():
    client, completions = _client_with([_completion('{"ok": true}')])
    response = client.invoke("hi")
    assert response.content == '{"ok": true}'
    assert response.model == "test-model"
    assert completions.calls[0]["messages"][0]["content"] == "hi"


def test_vllm_client_permanent_error_surfaces_immediately():
    client, completions = _client_with([RuntimeError("BadRequestError: bad auth")])
    with pytest.raises(RuntimeError, match="BadRequestError"):
        client.invoke("hi")
    assert len(completions.calls) == 1  # no retries for permanent failures


def test_vllm_client_transient_error_is_normalized_for_retry():
    client, completions = _client_with([APIConnectionError("boom"), _completion("recovered")])
    response = client.invoke("hi")  # first attempt fails, tenacity retries and succeeds
    assert response.content == "recovered"
    assert len(completions.calls) == 2


def test_vllm_client_keyboard_interrupt_not_swallowed():
    client, _ = _client_with([KeyboardInterrupt()])
    with pytest.raises(KeyboardInterrupt):
        client.invoke("hi")


def test_vllm_client_vision_payload_carries_image():
    client, completions = _client_with([_completion("chart says up")])
    response = client.invoke_vision("describe", "QUJD")
    assert response.content == "chart says up"
    content = completions.calls[0]["messages"][0]["content"]
    assert content[1]["image_url"]["url"].endswith("base64,QUJD")


# --------------------------------------------------------------------------- #
# parse_json_block edge cases
# --------------------------------------------------------------------------- #


def test_parse_escaped_quotes_and_braces_inside_strings():
    reply = r'{"msg": "she said \"hi {tricky}\" done", "n": 7}'
    assert parse_json_block(reply)["n"] == 7


def test_parse_nested_objects_and_multiple_objects():
    reply = 'prose {"outer": {"inner": [1, 2]}, "k": "v"} trailing {"second": true}'
    parsed = parse_json_block(reply)
    assert parsed["outer"]["inner"] == [1, 2]
    assert "second" not in parsed  # only the FIRST balanced object is returned


def test_parse_unterminated_string_reports_unbalanced():
    with pytest.raises(JSONParseError, match="unbalanced"):
        parse_json_block('{"key": "never closed')


# --------------------------------------------------------------------------- #
# MockLLM hypothesis-reply branches
# --------------------------------------------------------------------------- #


def _synth_prompt(bridges: str, evidence: str) -> str:
    return SYNTHESIS_PROMPT.substitute(
        goal="cross-domain goal",
        bridges=bridges,
        evidence=evidence,
        feedback_block="first draft",
        focus_pair=bridges or "(none)",
    )


def test_mock_llm_hypothesis_uses_bridge_pair_when_present():
    prompt = _synth_prompt("- Copper (chemistry) ~ Curcumin (medicine)", "")
    data = parse_json_block(MockLLM().invoke(prompt).content)
    assert "Copper" in data["title"] and "Curcumin" in data["title"]
    assert data["hypothesis_statement"].startswith("[MOCK]")


def test_mock_llm_hypothesis_falls_back_to_cited_then_concepts():
    evidence = "[EVIDENCE] Zinc paper | chemistry | Zinc disrupts tau |"
    data = parse_json_block(MockLLM().invoke(_synth_prompt("", evidence)).content)
    assert "Zinc paper" in data["title"]  # cited entities drive the pairing

    data = parse_json_block(MockLLM().invoke(_synth_prompt("", "")).content)
    assert "candidate concepts" in data["title"]  # no evidence, no bridges


# --------------------------------------------------------------------------- #
# Embedding backends
# --------------------------------------------------------------------------- #


def test_hash_embedder_rejects_tiny_dim():
    with pytest.raises(ValueError, match=">= 64"):
        HashEmbedder(dim=32)


class FakeEmbeddingsAPI:
    def __init__(self, dim: int):
        self.dim = dim
        self.batches: list[list[str]] = []

    def create(self, model: str, input: list[str]):  # noqa: A002 - SDK signature
        self.batches.append(list(input))
        data = [SimpleNamespace(index=i, embedding=[0.1] * self.dim) for i in range(len(input))]
        return SimpleNamespace(data=data)


def test_openai_compatible_embedder_batches_and_adopts_dim():
    config = EmbeddingsConfig(base_url="http://fake:9/v1", dim=3, batch_size=2)
    embedder = OpenAICompatibleEmbedder(config)
    api = FakeEmbeddingsAPI(dim=5)
    embedder._client = SimpleNamespace(embeddings=api)

    vectors = embedder.embed(["a", "b", "c"])
    assert len(vectors) == 3 and len(vectors[0]) == 5
    assert [len(batch) for batch in api.batches] == [2, 1]
    assert embedder.dim == 5  # endpoint truth wins over config guess


def test_openai_compatible_embedder_empty_input_makes_no_calls():
    embedder = OpenAICompatibleEmbedder(EmbeddingsConfig(dim=4))
    api = FakeEmbeddingsAPI(dim=4)
    embedder._client = SimpleNamespace(embeddings=api)
    assert embedder.embed([]) == []
    assert api.batches == []


def test_get_embedder_factory_branches(settings):
    assert isinstance(get_embedder(settings), HashEmbedder)
    settings.embeddings.provider = "sentence-transformers"
    assert isinstance(get_embedder(settings), OpenAICompatibleEmbedder)
    settings.embeddings.provider = "tea-leaves"
    with pytest.raises(ValueError, match="Unknown embeddings.provider"):
        get_embedder(settings)


def test_vector_store_embedder_property_guardrails(vectors):
    from src.graph.vector_store import SynapseVectorStore

    bare = SynapseVectorStore(config=vectors._config, vector_size=8)
    with pytest.raises(RuntimeError, match="No embedder"):
        _ = bare.embedder


# --------------------------------------------------------------------------- #
# Gauntlet survivors: HashEmbedder math + client fallbacks + JSON scanner
# --------------------------------------------------------------------------- #


def test_hash_embedder_golden_vector_is_stable():
    """Freeze the exact feature-hashing output so sign/scatter regressions die here."""
    expected = [0.0] * 64
    for idx, sign in {1: -1, 20: 1, 24: 1, 30: -1, 46: 1}.items():
        expected[idx] = 0.4472135955 * sign

    vec = HashEmbedder(dim=64).embed(["protein binds zinc"])[0]

    assert len(vec) == 64
    assert vec == pytest.approx(expected, abs=1e-9)
    assert sum(v * v for v in vec) == pytest.approx(1.0)
    assert any(v > 0 for v in vec) and any(v < 0 for v in vec)  # both signs scattered


def test_hash_embedder_pure_punctuation_yields_zero_vector():
    """No alphanumeric tokens -> all-zero features; the norm guard must not divide by zero."""
    vec = HashEmbedder(dim=64).embed(["!!! ..."])[0]
    assert vec == [0.0] * 64


def test_openai_compatible_embedder_api_key_fallback():
    anonymous = OpenAICompatibleEmbedder(EmbeddingsConfig(base_url="http://fake:9/v1", api_key=""))
    assert anonymous._client.api_key == "EMPTY"  # local servers reject empty keys
    keyed = OpenAICompatibleEmbedder(EmbeddingsConfig(base_url="http://fake:9/v1", api_key="sk-x"))
    assert keyed._client.api_key == "sk-x"


def test_vllm_client_missing_finish_reason_defaults_to_stop():
    reply = _completion("ok")
    reply.choices[0].finish_reason = None
    client, _ = _client_with([reply])
    assert client.invoke("hi").finish_reason == "stop"


def test_skip_string_scans_to_closing_quote():
    from src.models.vllm_client import _skip_string

    assert _skip_string('"abc"', 0) == 5  # lands just past the closing quote
    assert _skip_string('"a\\"b"', 0) == 6  # escaped quote stays inside the string
    assert _skip_string('"ab', 0) == 3  # unterminated: consumes to end of text
    assert _skip_string('x "q"', 2) == 5  # honours the caller's start index
