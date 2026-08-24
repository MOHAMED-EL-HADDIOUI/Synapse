"""LLM clients for the swarm.

The production client talks OpenAI-compatible Chat Completions — which covers a
local **vLLM** server (``vllm serve meta-llama/Meta-Llama-3-8B-Instruct``),
SGLang, Ollama, LM Studio, or hosted endpoints. A deterministic :class:`MockLLM`
keeps the whole pipeline runnable offline and makes unit tests hermetic.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from src.config import LLMConfig, Settings
from src.models.prompts import JSON_REPAIR_SUFFIX

logger = logging.getLogger(__name__)


class JSONParseError(ValueError):
    """Raised when a model reply contains no parseable JSON object."""


@dataclass(slots=True)
class LLMResponse:
    content: str
    model: str = "mock"
    finish_reason: str = "stop"


@runtime_checkable
class BaseLLM(Protocol):
    """Minimal interface every agent depends on."""

    def invoke(self, prompt: str) -> LLMResponse: ...


# --------------------------------------------------------------------------- #
# Production client (vLLM / SGLang / Ollama / any OpenAI-compatible server)
# --------------------------------------------------------------------------- #


class VLLMClient:
    """Thin, retry-hardened wrapper over an OpenAI-compatible endpoint."""

    def __init__(self, config: LLMConfig) -> None:
        from openai import OpenAI  # imported lazily so `mock` provider needs no SDK call

        self._config = config
        self._client = OpenAI(
            base_url=config.base_url,
            api_key=config.api_key or "EMPTY",
            timeout=config.request_timeout,
            max_retries=0,  # we own retries via tenacity (consistent backoff/logging)
        )
        self.model = config.model

    # -- internals ---------------------------------------------------------------

    @staticmethod
    def _is_transient(exc: Exception) -> bool:
        """Classify SDK failures: transport hiccups retry, permanent ones surface."""
        name = type(exc).__name__
        return any(tag in name for tag in ("Connection", "Timeout", "APITimeout", "APIConnection"))

    @retry(
        retry=retry_if_exception_type((ConnectionError, TimeoutError)),
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=20),
        reraise=True,
    )
    def invoke(self, prompt: str) -> LLMResponse:
        try:
            completion = self._client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=self._config.temperature,
                max_tokens=self._config.max_tokens,
            )
        except Exception as exc:  # noqa: BLE001 - normalize SDK errors for tenacity
            if isinstance(exc, KeyboardInterrupt | SystemExit):
                raise
            if not self._is_transient(exc):
                raise  # permanent API error (auth, bad request): surface immediately
            name = type(exc).__name__
            raise ConnectionError(f"transient LLM transport failure ({name})") from exc

        choice = completion.choices[0]
        return LLMResponse(
            content=choice.message.content or "",
            model=getattr(completion, "model", self.model),
            finish_reason=choice.finish_reason or "stop",
        )

    def invoke_vision(self, prompt: str, image_png_b64: str) -> LLMResponse:
        """Multi-modal call used by the Archivist's figure-extraction path (Qwen-VL etc.)."""
        completion = self._client.chat.completions.create(
            model=self.model,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/png;base64,{image_png_b64}"},
                        },
                    ],
                }
            ],
            temperature=0.1,
            max_tokens=self._config.max_tokens,
        )
        return LLMResponse(content=completion.choices[0].message.content or "", model=self.model)


# --------------------------------------------------------------------------- #
# Deterministic offline mock
# --------------------------------------------------------------------------- #

_WORD_RE = re.compile(r"\b[A-Z][A-Za-z0-9\-]{2,}\b")
_EVIDENCE_RE = re.compile(r"\[EVIDENCE\]\s*([^|]+?)\s*\|")


class MockLLM:
    """Deterministic stub.

    * Default mode: inspects the prompt kind (extraction / synthesis / review)
      and returns schema-valid JSON assembled from the prompt's own inputs, so
      ``synapse demo`` exercises the full pipeline shape without a GPU.
    * Scripted mode (``MockLLM(script=[...])``): pops queued replies verbatim —
      what the tests use to force refine loops and malformed-JSON paths.
    """

    def __init__(self, script: list[str] | None = None) -> None:
        self.script = list(script or [])
        self.calls: list[str] = []

    def invoke(self, prompt: str) -> LLMResponse:
        self.calls.append(prompt)
        if self.script:
            return LLMResponse(content=self.script.pop(0))
        return LLMResponse(content=self._synthesize_reply(prompt))

    # -- reply builders ------------------------------------------------------

    def _synthesize_reply(self, prompt: str) -> str:
        # Order matters: the Skeptic template *mentions* the Synthesizer,
        # so the Skeptic marker must be tested before the Synthesizer's.
        if "You are the Skeptic agent" in prompt:
            return self._review_reply()
        if "master scientific ontologist" in prompt:
            return self._extraction_reply(prompt)
        if "You are the Synthesizer agent" in prompt:
            return self._hypothesis_reply(prompt)
        raise ValueError("MockLLM cannot classify this prompt; pass an explicit script.")

    def _extraction_reply(self, prompt: str) -> str:
        text = prompt.split("Text:", 1)[-1]
        seen: list[str] = []
        for word in _WORD_RE.findall(text):
            canonical = word.rstrip("s")
            if canonical.lower() in {"the", "this", "that", "return", "only", "json"}:
                continue
            if canonical not in seen:
                seen.append(canonical)
        entities = [{"name": n, "type": "Concept", "domain": "other"} for n in seen[:8]]
        relationships = [
            {
                "source": a["name"],
                "target": b["name"],
                "relation": "ASSOCIATED_WITH",
            }
            for a, b in zip(entities, entities[1:], strict=False)
        ]
        return json.dumps({"entities": entities, "relationships": relationships})

    def _hypothesis_reply(self, prompt: str) -> str:
        goal_match = re.search(r"RESEARCH GOAL\n(.+)", prompt)
        goal = goal_match.group(1).strip() if goal_match else "cross-domain connection"
        cited = list(dict.fromkeys(_EVIDENCE_RE.findall(prompt)))[:4]
        bridge_pair = re.search(r"^-\s*(.+?)\s+~\s+(.+?)\s*$", prompt, re.MULTILINE)
        pair_txt = (
            f"{bridge_pair.group(1)} and {bridge_pair.group(2)}"
            if bridge_pair
            else (" and ".join(cited[:2]) if len(cited) >= 2 else "the candidate concepts")
        )
        return json.dumps(
            {
                "title": f"Bridging hypothesis for {pair_txt}",
                "hypothesis_statement": (
                    f"[MOCK] {pair_txt} share an intermediate mechanism relevant to '{goal}'. "
                    "This offline stub exists so the full Synthesizer->Skeptic loop can be "
                    "exercised without a local LLM; run vLLM for real hypotheses."
                ),
                "causal_chain": [
                    f"{cited[0]} modulates the shared pathway" if cited else "entity A acts",
                    f"{cited[1]} responds to the same pathway"
                    if len(cited) > 1
                    else "entity B responds",
                    "the observable phenotype changes",
                ],
                "cited_entities": cited,
                "novelty_argument": "[MOCK] generated offline; novelty is not assessed.",
                "validation_experiment": "[MOCK] replace with a real experiment once vLLM runs.",
                "risks": "Entirely synthetic content from MockLLM.",
            }
        )

    def _review_reply(self) -> str:
        return json.dumps(
            {
                "score": 8.5,
                "verdict": "ACCEPT",
                "critique": "[MOCK] Offline stub always accepts; run a real model for scrutiny.",
                "flaws": [],
                "improvements": [],
                "contradiction_flags": [],
            }
        )


def get_llm(settings: Settings) -> BaseLLM:
    """Factory honoring ``llm.provider``: 'openai-compatible' -> VLLMClient, 'mock' -> MockLLM."""
    provider = settings.llm.provider.strip().lower()
    if provider == "mock":
        logger.info("Using MockLLM (offline mode)")
        return MockLLM()
    if provider in {"openai-compatible", "openai", "vllm"}:
        return VLLMClient(settings.llm)
    raise ValueError(f"Unknown llm.provider '{provider}' (expected mock | openai-compatible)")


# --------------------------------------------------------------------------- #
# Structured-output helpers
# --------------------------------------------------------------------------- #


def _skip_string(text: str, open_quote_idx: int) -> int:
    """Return the index just past the closing quote of the string literal
    opening at ``open_quote_idx`` (backslash escapes respected)."""
    idx = open_quote_idx + 1
    escaped = False
    while idx < len(text):
        ch = text[idx]
        if escaped:
            escaped = False
        elif ch == "\\":
            escaped = True
        elif ch == '"':
            return idx + 1
        idx += 1
    return idx  # unterminated string: caller's depth counter never closes either


def _object_span(text: str, start: int) -> tuple[int, int]:
    """Find the [start, end] span of the first balanced object from ``start``,
    tracking string literals so braces inside quoted values never desync."""
    depth = 0
    idx = start
    while idx < len(text):
        ch = text[idx]
        if ch == '"':
            idx = _skip_string(text, idx)
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return start, idx
        idx += 1
    raise JSONParseError("unbalanced braces - no complete object found")


def parse_json_block(text: str) -> dict:
    """Extract the first balanced JSON object from arbitrary model output.

    Tolerates markdown fences and surrounding prose; tracks string literals so
    braces inside quoted values never desync the depth counter.
    """
    start = text.find("{")
    if start == -1:
        raise JSONParseError("no '{' found in reply")
    _, end = _object_span(text, start)
    try:
        parsed = json.loads(text[start : end + 1])
    except json.JSONDecodeError as exc:
        raise JSONParseError(f"invalid JSON ({exc.msg})") from exc
    if not isinstance(parsed, dict):
        raise JSONParseError("parsed value is not an object")
    return parsed


def invoke_structured(
    llm: BaseLLM,
    prompt: str,
    *,
    max_attempts: int = 3,
    label: str = "structured-call",
) -> dict:
    """Call the LLM and coerce the reply into a dict, retrying with a repair suffix."""
    last_error: Exception | None = None
    current_prompt = prompt
    for attempt in range(1, max_attempts + 1):
        response = llm.invoke(current_prompt)
        try:
            return parse_json_block(response.content)
        except JSONParseError as exc:
            last_error = exc
            logger.warning(
                "%s: JSON parse failed (attempt %d/%d): %s", label, attempt, max_attempts, exc
            )
            reason = str(exc)
            current_prompt = prompt + JSON_REPAIR_SUFFIX.substitute(reason=reason)
    raise JSONParseError(f"{label}: no valid JSON after {max_attempts} attempts ({last_error})")
