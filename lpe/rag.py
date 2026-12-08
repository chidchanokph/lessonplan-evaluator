"""Retrieval: vector index of KB chunks + lesson-plan chunking and search.

Pipeline (per lesson plan, RAG mode)
1. KB index  -- every KB chunk (13 indicators + reference sections) is embedded
   once with task type RETRIEVAL_DOCUMENT; each indicator also gets a *query*
   vector (RETRIEVAL_QUERY). Vectors are cached in ``.cache/`` keyed by the KB
   hash + embedding model, so they are recomputed only when the KB changes.
2. Plan chunks -- the plan is split into paragraph-based chunks (~900 chars)
   and each chunk is tagged with the 5E phase heading it falls under
   (heuristic keyword matching, as in proposal section 3.1.1).
3. Plan passages per indicator -- cosine(indicator query, plan chunk), with a
   small bonus when the chunk lies in the indicator's own 5E phase; top-k.
4. KB context per evaluation group -- the group query vector is the mean of
   its indicators' query vectors and of the plan passages found in step 3;
   top-k KB chunks by cosine. The group's own indicator chunks are always
   included ("pinned") so the rubric being scored is never missing.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .kb import REPO_ROOT, KBChunk, KnowledgeBase, evaluation_groups

CACHE_DIR = REPO_ROOT / ".cache"
PLAN_CHUNK_CHARS = 900
PLAN_CHUNK_OVERLAP = 120
PHASE_BONUS = 0.05      # added to cosine when a plan chunk is in the indicator's phase
TOP_K_KB = 5
TOP_K_PLAN = 3

# 5E phase headings as they usually appear in Thai lesson plans.
PHASE_KEYWORDS: dict[str, list[str]] = {
    "Engage": ["ขั้นสร้างความสนใจ", "ขั้นกระตุ้นความสนใจ", "engage"],
    "Explore": ["ขั้นสำรวจและค้นหา", "ขั้นสำรวจ", "explore", "exploration"],
    "Explain": ["ขั้นอธิบายและลงข้อสรุป", "ขั้นอธิบาย", "explain", "explanation"],
    "Elaborate": ["ขั้นขยายความรู้", "ขั้นขยายความคิด", "ขั้นขยาย", "elaborate", "elaboration"],
    "Evaluate": ["ขั้นประเมินผล", "ขั้นประเมิน", "ขั้นตรวจสอบผล", "evaluate", "evaluation"],
}
# Section headers of the standard Thai lesson-plan template.
STANDARD_HEADERS = ["มาตรฐานการเรียนรู้", "ตัวชี้วัด", "สาระสำคัญ", "จุดประสงค์การเรียนรู้",
                    "สาระการเรียนรู้", "สมรรถนะสำคัญ", "คุณลักษณะอันพึงประสงค์",
                    "กิจกรรมการเรียนรู้", "สื่อและแหล่งเรียนรู้", "การวัดและประเมินผล"]
MAX_HEADING_LEN = 80


@dataclass
class PlanChunk:
    id: str
    text: str
    start: int
    end: int
    phase: str | None = None


@dataclass
class Hit:
    """A retrieved KB chunk with its cosine similarity and how it got there."""

    chunk: KBChunk
    score: float
    how: str = "similarity"     # "similarity" | "pinned"


@dataclass
class GroupContext:
    """Everything retrieved for one evaluation call."""

    group: str
    indicator_ids: list[str]
    kb_hits: list[Hit] = field(default_factory=list)
    plan_hits: dict[str, list[tuple[PlanChunk, float]]] = field(default_factory=dict)

    @property
    def kb_ids(self) -> set[str]:
        return {h.chunk.id for h in self.kb_hits}


# --- plan structure ------------------------------------------------------------
def detect_phase_headings(text: str) -> list[tuple[int, str]]:
    """Return ``(char_offset, phase)`` for short lines that look like 5E headings."""
    found: list[tuple[int, str]] = []
    offset = 0
    for line in text.splitlines(keepends=True):
        s = line.strip().lower()
        if s and len(s) <= MAX_HEADING_LEN:
            for phase, words in PHASE_KEYWORDS.items():
                if any(w in s for w in words):
                    found.append((offset, phase))
                    break
        offset += len(line)
    return found


def suggest_conditions(text: str) -> dict:
    """Heuristic guess of the 2x2 condition (shown as a hint; the user decides).

    structure = "5E" if at least 4 of the 5 phase headings are found;
    format    = "standard" if at least 5 standard template headers are found.
    """
    phases = sorted({p for _, p in detect_phase_headings(text)},
                    key=list(PHASE_KEYWORDS).index)
    headers = [h for h in STANDARD_HEADERS if h in text]
    return {
        "structure": "5E" if len(phases) >= 4 else "other",
        "format": "standard" if len(headers) >= 5 else "nonstandard",
        "phases_found": phases,
        "standard_headers_found": headers,
    }


def _pack_paragraphs(text: str, base: int, max_chars: int, overlap: int) -> list[tuple[int, int]]:
    """Pack blank-line-separated paragraphs of ``text`` into spans <= max_chars."""
    paras = [(m.start(), m.end())
             for m in re.finditer(r"\S(?:.*?\S)?(?=[ \t]*\n\s*\n|\s*\Z)", text, re.DOTALL)]
    spans: list[tuple[int, int]] = []
    cur: tuple[int, int] | None = None
    for s, e in paras:
        if e - s > max_chars:                 # long paragraph: flush, then cut it
            if cur:
                spans.append(cur)
                cur = None
            pos = s
            while True:
                end = min(pos + max_chars, e)
                spans.append((pos, end))
                if end == e:
                    break
                pos = end - overlap
        elif cur and e - cur[0] <= max_chars:
            cur = (cur[0], e)
        else:
            if cur:
                spans.append(cur)
            cur = (s, e)
    if cur:
        spans.append(cur)
    return [(base + s, base + e) for s, e in spans]


def split_plan(text: str, max_chars: int = PLAN_CHUNK_CHARS,
               overlap: int = PLAN_CHUNK_OVERLAP) -> list[PlanChunk]:
    """Split a plan into chunks of at most ``max_chars`` characters.

    The plan is first cut into sections at every detected 5E phase heading
    (so a chunk never mixes two phases); inside each section, paragraphs
    (separated by blank lines) are packed together, and a single paragraph
    longer than ``max_chars`` is cut with ``overlap`` characters of overlap.
    Each chunk is tagged with its section's phase (None before the first heading).
    """
    headings = detect_phase_headings(text)
    bounds = [(0, None)] + headings + [(len(text), None)]
    chunks: list[PlanChunk] = []
    for (a, phase), (b, _) in zip(bounds[:-1], bounds[1:]):
        for s, e in _pack_paragraphs(text[a:b], a, max_chars, overlap):
            chunks.append(PlanChunk(id=f"P{len(chunks) + 1}", text=text[s:e],
                                    start=s, end=e, phase=phase))
    return chunks


# --- vector maths -----------------------------------------------------------------
def normalize(m: np.ndarray) -> np.ndarray:
    m = np.atleast_2d(np.asarray(m, dtype=np.float32))
    n = np.linalg.norm(m, axis=1, keepdims=True)
    n[n == 0] = 1.0
    return m / n


def cosine_top_k(query: np.ndarray, matrix: np.ndarray, k: int,
                 bonus: np.ndarray | None = None) -> list[tuple[int, float]]:
    """Indices and scores of the ``k`` rows of ``matrix`` most similar to ``query``."""
    if len(matrix) == 0:
        return []
    sims = normalize(matrix) @ normalize(query)[0]
    if bonus is not None:
        sims = sims + bonus
    order = np.argsort(-sims, kind="stable")[:k]
    return [(int(i), float(sims[i])) for i in order]


# --- KB index ----------------------------------------------------------------------
def indicator_query_text(ind: dict) -> str:
    hints = "; ".join(ind.get("evidence_hints_th") or [])
    return f"{ind['name_th']} ({ind['name_en']}). {ind['description_th']} {hints}".strip()


@dataclass
class KBIndex:
    kb: KnowledgeBase
    chunks: list[KBChunk]
    chunk_vecs: np.ndarray          # (n_chunks, dim) RETRIEVAL_DOCUMENT
    query_vecs: dict[str, np.ndarray]   # indicator id -> (dim,) RETRIEVAL_QUERY
    embed_model: str
    from_cache: bool = False


def _cache_path(cache_dir: Path, kb_hash: str, embed_model: str) -> Path:
    safe = re.sub(r"[^0-9A-Za-z._-]+", "_", embed_model)
    return cache_dir / f"kb_{kb_hash}_{safe}.npz"


def build_kb_index(kb: KnowledgeBase, llm, cache_dir: str | Path | None = CACHE_DIR) -> KBIndex:
    """Embed all KB chunks (or load them from the cache)."""
    chunks = kb.chunks
    ids = [c.id for c in chunks]
    ind_ids = [i["id"] for i in kb.indicators]
    path = _cache_path(Path(cache_dir), kb.hash, llm.embed_model) if cache_dir else None

    if path and path.exists():
        data = np.load(path, allow_pickle=False)
        if list(data["chunk_ids"]) == ids and list(data["query_ids"]) == ind_ids:
            return KBIndex(kb, chunks, data["chunk_vecs"],
                           dict(zip(ind_ids, data["query_vecs"])), llm.embed_model, True)

    chunk_vecs = llm.embed([c.text for c in chunks], task_type="RETRIEVAL_DOCUMENT")
    q = llm.embed([indicator_query_text(i) for i in kb.indicators], task_type="RETRIEVAL_QUERY")
    if path:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, chunk_vecs=chunk_vecs, query_vecs=q,
                 chunk_ids=np.array(ids), query_ids=np.array(ind_ids))
    return KBIndex(kb, chunks, chunk_vecs, dict(zip(ind_ids, q)), llm.embed_model, False)


# --- retrieval for one plan ----------------------------------------------------------
def retrieve_for_plan(index: KBIndex, plan_text: str, llm,
                      k_kb: int = TOP_K_KB, k_plan: int = TOP_K_PLAN) -> dict[str, GroupContext]:
    """Retrieve plan passages per indicator and KB chunks per evaluation group."""
    plan_chunks = split_plan(plan_text)
    plan_vecs = (llm.embed([c.text for c in plan_chunks], task_type="RETRIEVAL_DOCUMENT")
                 if plan_chunks else np.zeros((0, 1), dtype=np.float32))
    by_id = {c.id: c for c in index.chunks}
    contexts: dict[str, GroupContext] = {}

    for group, inds in evaluation_groups(index.kb.criteria):
        ctx = GroupContext(group=group, indicator_ids=[i["id"] for i in inds])
        group_vecs = []
        for ind in inds:
            qv = index.query_vecs[ind["id"]]
            group_vecs.append(normalize(qv)[0])
            bonus = np.array([PHASE_BONUS if c.phase == ind["phase"] else 0.0
                              for c in plan_chunks], dtype=np.float32)
            hits = cosine_top_k(qv, plan_vecs, k_plan, bonus=bonus)
            ctx.plan_hits[ind["id"]] = [(plan_chunks[i], s) for i, s in hits]
            group_vecs += [normalize(plan_vecs[i])[0] for i, _ in hits]

        query = normalize(np.mean(group_vecs, axis=0))[0]
        for i, s in cosine_top_k(query, index.chunk_vecs, k_kb):
            ctx.kb_hits.append(Hit(index.chunks[i], s, "similarity"))
        sims = normalize(index.chunk_vecs) @ query
        for iid in ctx.indicator_ids:           # pin the rubric being scored
            if iid not in ctx.kb_ids:
                j = next(n for n, c in enumerate(index.chunks) if c.id == iid)
                ctx.kb_hits.append(Hit(by_id[iid], float(sims[j]), "pinned"))
        contexts[group] = ctx
    return contexts
