"""A deterministic stand-in for GeminiLLM (no network)."""

from __future__ import annotations

import hashlib
import re

import numpy as np

DIM = 256


def hash_embed(text: str, dim: int = DIM) -> np.ndarray:
    """Bag of character trigrams hashed into ``dim`` buckets, L2-normalised.

    Texts that share many trigrams get a high cosine similarity, which is
    enough to test retrieval logic deterministically.
    """
    v = np.zeros(dim, dtype=np.float32)
    t = re.sub(r"\s+", " ", text.lower())
    for i in range(max(len(t) - 2, 1)):
        h = int.from_bytes(hashlib.md5(t[i:i + 3].encode("utf-8")).digest()[:4], "little")
        v[h % dim] += 1.0
    n = np.linalg.norm(v)
    return v / n if n else v


class FakeLLM:
    """Implements the lpe.llm.LLM interface.

    ``responder(prompt, schema, system) -> dict`` produces the JSON answer;
    by default every indicator gets score 2, a quote taken from the plan and
    a citation of its own id.
    """

    gen_model = "fake-gen"
    embed_model = "fake-embed"

    def __init__(self, responder=None):
        self.responder = responder or default_responder
        self.embed_calls: list[tuple[int, str]] = []
        self.prompts: list[tuple[str, str]] = []

    def embed(self, texts, task_type="RETRIEVAL_DOCUMENT"):
        self.embed_calls.append((len(texts), task_type))
        return np.array([hash_embed(t) for t in texts], dtype=np.float32).reshape(len(texts), DIM)

    def generate_json(self, prompt, schema, system=None):
        self.prompts.append((system or "", prompt))
        return self.responder(prompt, schema, system)


def schema_ids(schema: dict) -> list[str]:
    return schema["properties"]["results"]["items"]["properties"]["indicator_id"]["enum"]


def default_responder(prompt, schema, system):
    m = re.search(r"<lesson_plan>\n(.*?)\n</lesson_plan>", prompt, re.DOTALL)
    lines = [ln.strip() for ln in (m.group(1) if m else "").splitlines() if len(ln.strip()) > 10]
    quote = lines[-1] if lines else ""
    return {"results": [{"indicator_id": iid, "score": 2, "evidence_quote": quote,
                         "cited_kb_ids": [iid], "rationale_th": "เหตุผล",
                         "suggestion_th": "ข้อเสนอแนะ"} for iid in schema_ids(schema)]}
