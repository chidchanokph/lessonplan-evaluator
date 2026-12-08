"""Thin wrapper around Google Gemini (``google-genai`` SDK).

The rest of the code only depends on the small :class:`LLM` interface::

    llm.embed(texts, task_type) -> np.ndarray   # shape (n, dim)
    llm.generate_json(prompt, schema, system)  -> dict

so tests can inject a deterministic fake without network access.

Configuration (``st.secrets`` first, then environment variables):
    GEMINI_API_KEY   required for real calls (never printed or stored)
    GEN_MODEL        default "gemini-3.5-flash"
    EMBED_MODEL      default "gemini-embedding-001"
    TEMPERATURE      default 0
"""

from __future__ import annotations

import json
import os
import random
import re
import time
from typing import Protocol

import numpy as np

DEFAULT_GEN_MODEL = "gemini-3.5-flash"
DEFAULT_EMBED_MODEL = "gemini-embedding-001"
DEFAULT_TEMPERATURE = 0.0
EMBED_BATCH_SIZE = 50


class LLMError(RuntimeError):
    """Any failure talking to the model (after retries)."""


class MissingKeyError(LLMError):
    """GEMINI_API_KEY is not configured."""


class LLM(Protocol):
    """The minimal interface the evaluator needs."""

    gen_model: str
    embed_model: str

    def embed(self, texts: list[str], task_type: str = "RETRIEVAL_DOCUMENT") -> np.ndarray: ...

    def generate_json(self, prompt: str, schema: dict, system: str | None = None) -> dict: ...


# --- configuration ---------------------------------------------------------------
def get_setting(name: str, default: str | None = None) -> str | None:
    """Read a setting from Streamlit secrets, then the environment."""
    try:
        import streamlit as st

        if name in st.secrets:
            value = st.secrets[name]
            if value not in (None, ""):
                return str(value)
    except Exception:  # no secrets.toml, or not running under Streamlit
        pass
    value = os.environ.get(name)
    return value if value not in (None, "") else default


def has_api_key() -> bool:
    return bool(get_setting("GEMINI_API_KEY"))


def configured_models() -> dict:
    """Model names and temperature currently in effect (safe to display)."""
    return {
        "GEN_MODEL": get_setting("GEN_MODEL", DEFAULT_GEN_MODEL),
        "EMBED_MODEL": get_setting("EMBED_MODEL", DEFAULT_EMBED_MODEL),
        "TEMPERATURE": float(get_setting("TEMPERATURE", str(DEFAULT_TEMPERATURE))),
    }


# --- helpers -----------------------------------------------------------------------
def _is_retryable(exc: Exception) -> bool:
    code = getattr(exc, "code", None)
    if isinstance(code, int):
        return code == 429 or code >= 500
    # network-level problems (timeouts, resets) are worth another try
    return isinstance(exc, (ConnectionError, TimeoutError)) or "timeout" in type(exc).__name__.lower()


def with_retries(fn, *, max_retries: int = 5, base_delay: float = 2.0, sleep=time.sleep):
    """Call ``fn()``; on HTTP 429 / 5xx / network errors retry with exponential backoff."""
    for attempt in range(max_retries + 1):
        try:
            return fn()
        except Exception as exc:  # noqa: BLE001 - re-raised below if not retryable
            if attempt >= max_retries or not _is_retryable(exc):
                raise
            sleep(base_delay * (2 ** attempt) + random.uniform(0, 1))


def parse_json_text(text: str) -> dict:
    """Parse model output as JSON, tolerating a surrounding ```json fence."""
    if text is None:
        raise LLMError("model returned no text")
    s = text.strip()
    fence = re.match(r"^```(?:json)?\s*(.*?)\s*```$", s, re.DOTALL)
    if fence:
        s = fence.group(1)
    try:
        return json.loads(s)
    except json.JSONDecodeError as e:
        raise LLMError(f"model output is not valid JSON: {e}") from e


def _normalize_rows(m: np.ndarray) -> np.ndarray:
    m = np.asarray(m, dtype=np.float32)
    norms = np.linalg.norm(m, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return m / norms


# --- Gemini implementation --------------------------------------------------------
class GeminiLLM:
    """Real implementation using ``from google import genai``."""

    def __init__(self, api_key: str | None = None, gen_model: str | None = None,
                 embed_model: str | None = None, temperature: float | None = None,
                 max_retries: int = 5):
        cfg = configured_models()
        api_key = api_key or get_setting("GEMINI_API_KEY")
        if not api_key:
            raise MissingKeyError("GEMINI_API_KEY is not set")
        from google import genai  # imported lazily so the app loads without it

        self._client = genai.Client(api_key=api_key)
        self.gen_model = gen_model or cfg["GEN_MODEL"]
        self.embed_model = embed_model or cfg["EMBED_MODEL"]
        self.temperature = cfg["TEMPERATURE"] if temperature is None else temperature
        self.max_retries = max_retries
        self._task_type_ok = True   # set False if the embed model rejects task_type

    def embed(self, texts: list[str], task_type: str = "RETRIEVAL_DOCUMENT") -> np.ndarray:
        """Embed texts in batches; returns L2-normalised float32 rows."""
        from google.genai import errors, types

        out: list[list[float]] = []
        for i in range(0, len(texts), EMBED_BATCH_SIZE):
            batch = texts[i:i + EMBED_BATCH_SIZE]

            def call(use_task_type: bool):
                cfg = types.EmbedContentConfig(task_type=task_type) if use_task_type else None
                return with_retries(
                    lambda: self._client.models.embed_content(
                        model=self.embed_model, contents=batch, config=cfg),
                    max_retries=self.max_retries)

            try:
                try:
                    resp = call(self._task_type_ok)
                except errors.ClientError as exc:
                    if not (self._task_type_ok and exc.code == 400):
                        raise
                    self._task_type_ok = False      # model rejects task_type: retry without
                    resp = call(False)
            except Exception as exc:  # noqa: BLE001
                raise LLMError(f"embedding failed: {exc}") from exc
            out.extend(e.values for e in resp.embeddings)
        if not out:
            return np.zeros((0, 1), dtype=np.float32)
        return _normalize_rows(np.array(out))

    def generate_json(self, prompt: str, schema: dict, system: str | None = None) -> dict:
        """One deterministic call with JSON structured output."""
        from google.genai import types

        config = types.GenerateContentConfig(
            temperature=self.temperature,
            response_mime_type="application/json",
            response_schema=schema,
            system_instruction=system,
        )
        try:
            resp = with_retries(
                lambda: self._client.models.generate_content(
                    model=self.gen_model, contents=prompt, config=config),
                max_retries=self.max_retries)
        except Exception as exc:  # noqa: BLE001
            raise LLMError(f"generation failed: {exc}") from exc
        if getattr(resp, "parsed", None) and isinstance(resp.parsed, dict):
            return resp.parsed
        return parse_json_text(resp.text)


def make_llm() -> GeminiLLM:
    """Create the default LLM from secrets / environment."""
    return GeminiLLM()


def list_models(api_key: str | None = None) -> list[dict]:
    """List models visible to the key (for the connection-check button)."""
    api_key = api_key or get_setting("GEMINI_API_KEY")
    if not api_key:
        raise MissingKeyError("GEMINI_API_KEY is not set")
    from google import genai

    client = genai.Client(api_key=api_key)
    rows = []
    for m in with_retries(lambda: list(client.models.list())):
        rows.append({
            "name": (m.name or "").removeprefix("models/"),
            "display_name": m.display_name,
            "actions": ", ".join(m.supported_actions or []),
        })
    return rows
