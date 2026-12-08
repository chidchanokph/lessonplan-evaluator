"""Knowledge base: evaluation criteria (kb/criteria.json) and reference chunks.

The knowledge base (KB) has two parts:

1. ``kb/criteria.json`` -- the 13 indicators with 0-3 level descriptors
   (schema agreed with Team KB, see SPEC.md).
2. ``kb/references/*.md`` -- background knowledge. Every ``## `` heading starts
   one retrievable chunk; the first body line may be ``id: <slug>``.

Each indicator is also turned into a retrievable chunk, so the vector index
contains ``13 indicator chunks + N reference chunks``.
"""

from __future__ import annotations

import copy
import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
KB_DIR = REPO_ROOT / "kb"

# --- the fixed indicator structure of the research design -------------------
PHASES_5E = ["Engage", "Explore", "Explain", "Elaborate", "Evaluate"]
PHASES_TPACK = ["TK", "CK", "PK"]
PHASE_CODES = {"Engage": "ENG", "Explore": "EXP", "Explain": "EXN",
               "Elaborate": "ELA", "Evaluate": "EVA"}
PHASE_TH = {
    "Engage": "ขั้นสร้างความสนใจ (Engage)",
    "Explore": "ขั้นสำรวจและค้นหา (Explore)",
    "Explain": "ขั้นอธิบายและลงข้อสรุป (Explain)",
    "Elaborate": "ขั้นขยายความรู้ (Elaborate)",
    "Evaluate": "ขั้นประเมิน (Evaluate)",
    "TK": "ความรู้ด้านเทคโนโลยี (TK)",
    "CK": "ความรู้ด้านเนื้อหา (CK)",
    "PK": "ความรู้ด้านวิธีสอน (PK)",
}

EXPECTED_IDS: dict[str, tuple[str, str]] = {}   # id -> (group, phase)
for _phase, _code in PHASE_CODES.items():
    for _n in (1, 2):
        EXPECTED_IDS[f"5E-{_code}-{_n}"] = ("5E", _phase)
for _phase in PHASES_TPACK:
    EXPECTED_IDS[f"TPACK-{_phase}"] = ("TPACK", _phase)

VALID_STATUSES = {"draft_pending_ioc", "ioc_validated"}
LEVEL_KEYS = ["0", "1", "2", "3"]
MAX_SCORE_PER_INDICATOR = 3
MAX_TOTAL = MAX_SCORE_PER_INDICATOR * len(EXPECTED_IDS)  # 39


class CriteriaError(ValueError):
    """Raised when criteria.json does not follow the agreed schema."""


@dataclass
class KBChunk:
    """One retrievable piece of knowledge (an indicator or a reference section)."""

    id: str
    kind: str            # "indicator" | "reference"
    title: str
    text: str            # the text that is embedded and shown to the LLM
    source: str          # file name
    phase: str | None = None


@dataclass
class KnowledgeBase:
    """Validated criteria + reference chunks, with a content hash."""

    criteria: dict
    references: list[KBChunk] = field(default_factory=list)
    source: str = "kb/criteria.json"

    @property
    def indicators(self) -> list[dict]:
        return self.criteria["indicators"]

    @property
    def version(self) -> str:
        return str(self.criteria.get("version", "?"))

    @property
    def status(self) -> str:
        return str(self.criteria.get("status", "?"))

    @property
    def is_validated(self) -> bool:
        return self.status == "ioc_validated"

    def indicator(self, indicator_id: str) -> dict:
        for ind in self.indicators:
            if ind["id"] == indicator_id:
                return ind
        raise KeyError(indicator_id)

    @property
    def chunks(self) -> list[KBChunk]:
        """All retrievable chunks: indicators first, then references."""
        return [indicator_chunk(i) for i in self.indicators] + list(self.references)

    @property
    def hash(self) -> str:
        return kb_hash(self.criteria, self.references)


# --- validation ----------------------------------------------------------------
def _nonempty_str(x) -> bool:
    return isinstance(x, str) and x.strip() != ""


def validate_criteria(data) -> list[str]:
    """Return a list of human-readable problems (empty list = valid)."""
    errs: list[str] = []
    if not isinstance(data, dict):
        return ["criteria must be a JSON object"]
    if not _nonempty_str(data.get("version")):
        errs.append("missing 'version'")
    if data.get("status") not in VALID_STATUSES:
        errs.append(f"'status' must be one of {sorted(VALID_STATUSES)}")
    scale = data.get("scale")
    if not isinstance(scale, dict) or sorted(scale) != LEVEL_KEYS:
        errs.append("'scale' must have keys '0','1','2','3'")
    inds = data.get("indicators")
    if not isinstance(inds, list):
        return errs + ["'indicators' must be a list"]
    if len(inds) != len(EXPECTED_IDS):
        errs.append(f"expected {len(EXPECTED_IDS)} indicators, found {len(inds)}")

    seen: set[str] = set()
    for k, ind in enumerate(inds):
        where = f"indicators[{k}]"
        if not isinstance(ind, dict):
            errs.append(f"{where} is not an object")
            continue
        iid = ind.get("id")
        where = f"indicator {iid!r}"
        if iid not in EXPECTED_IDS:
            errs.append(f"{where}: unknown id (expected one of {list(EXPECTED_IDS)})")
            continue
        if iid in seen:
            errs.append(f"{where}: duplicate id")
        seen.add(iid)
        group, phase = EXPECTED_IDS[iid]
        if ind.get("group") != group:
            errs.append(f"{where}: group must be {group!r}")
        if ind.get("phase") != phase:
            errs.append(f"{where}: phase must be {phase!r}")
        for key in ("name_th", "name_en", "description_th"):
            if not _nonempty_str(ind.get(key)):
                errs.append(f"{where}: missing {key}")
        levels = ind.get("levels")
        if not isinstance(levels, dict) or sorted(levels) != LEVEL_KEYS:
            errs.append(f"{where}: 'levels' must have keys '0'..'3'")
        elif not all(_nonempty_str(levels[x]) for x in LEVEL_KEYS):
            errs.append(f"{where}: every level descriptor must be non-empty")
        hints = ind.get("evidence_hints_th", [])
        if not isinstance(hints, list) or not all(isinstance(h, str) for h in hints):
            errs.append(f"{where}: evidence_hints_th must be a list of strings")
        ioc = ind.get("ioc")
        if ioc is not None and not (isinstance(ioc, (int, float)) and -1 <= ioc <= 1):
            errs.append(f"{where}: ioc must be null or a number in [-1, 1]")
    missing = set(EXPECTED_IDS) - seen
    if missing:
        errs.append(f"missing indicators: {sorted(missing)}")
    return errs


def parse_criteria(data: dict | str | bytes) -> dict:
    """Parse (if needed) and validate criteria; raise CriteriaError if invalid."""
    if isinstance(data, (str, bytes)):
        try:
            data = json.loads(data)
        except json.JSONDecodeError as e:
            raise CriteriaError(f"not valid JSON: {e}") from e
    errs = validate_criteria(data)
    if errs:
        raise CriteriaError("; ".join(errs))
    return data


def load_criteria(path: str | Path | None = None) -> dict:
    """Load and validate ``kb/criteria.json`` (or another path)."""
    path = Path(path) if path else KB_DIR / "criteria.json"
    if not path.exists():
        raise CriteriaError(f"file not found: {path}")
    return parse_criteria(path.read_text(encoding="utf-8"))


# --- chunks --------------------------------------------------------------------
def indicator_chunk(ind: dict) -> KBChunk:
    """Turn one indicator into a self-contained text chunk (rubric + hints)."""
    lines = [
        f"ตัวชี้วัด {ind['id']}: {ind['name_th']} ({ind['name_en']})",
        f"กลุ่ม: {ind['group']} / ขั้น: {ind['phase']}",
        f"คำอธิบาย: {ind['description_th']}",
        "ระดับคะแนน:",
    ]
    lines += [f"  {lv} = {ind['levels'][lv]}" for lv in LEVEL_KEYS]
    hints = ind.get("evidence_hints_th") or []
    if hints:
        lines.append("หลักฐานที่ควรมองหา: " + "; ".join(hints))
    return KBChunk(id=ind["id"], kind="indicator", title=ind["name_th"],
                   text="\n".join(lines), source="criteria.json", phase=ind["phase"])


_ID_LINE = re.compile(r"^\s*id\s*:\s*(\S+)\s*$", re.IGNORECASE)


def _slug(s: str) -> str:
    s = re.sub(r"[^0-9A-Za-z฀-๿]+", "-", s.strip().lower())
    return s.strip("-") or "chunk"


def parse_reference_markdown(text: str, source: str) -> list[KBChunk]:
    """Split one markdown file into chunks at every ``## `` heading.

    Text before the first ``## `` (e.g. a ``# `` file title) is ignored.
    If the first non-empty body line is ``id: <slug>`` it becomes the chunk id,
    otherwise the id is ``<file-stem>-<n>``.
    """
    stem = Path(source).stem
    chunks: list[KBChunk] = []
    parts = re.split(r"(?m)^## ", text)
    for n, part in enumerate(parts[1:], start=1):
        title, _, body = part.partition("\n")
        body_lines = body.strip("\n").splitlines()
        cid = f"{_slug(stem)}-{n}"
        while body_lines and not body_lines[0].strip():
            body_lines.pop(0)
        if body_lines and (m := _ID_LINE.match(body_lines[0])):
            cid = m.group(1)
            body_lines = body_lines[1:]
        body_text = "\n".join(body_lines).strip()
        if not body_text:
            continue
        chunks.append(KBChunk(id=cid, kind="reference", title=title.strip(),
                              text=f"{title.strip()}\n{body_text}", source=source))
    return chunks


def load_references(ref_dir: str | Path | None = None) -> list[KBChunk]:
    """Load all ``*.md`` reference files; duplicate ids get a numeric suffix."""
    ref_dir = Path(ref_dir) if ref_dir else KB_DIR / "references"
    chunks: list[KBChunk] = []
    if not ref_dir.exists():
        return chunks
    seen: set[str] = set(EXPECTED_IDS)
    for path in sorted(ref_dir.glob("*.md")):
        for ch in parse_reference_markdown(path.read_text(encoding="utf-8"), path.name):
            base, k = ch.id, 2
            while ch.id in seen:
                ch.id = f"{base}-{k}"
                k += 1
            seen.add(ch.id)
            chunks.append(ch)
    return chunks


def kb_hash(criteria: dict, references: list[KBChunk]) -> str:
    """Short SHA-256 over the canonical criteria JSON + reference chunks.

    Used to key the embedding cache and to record which KB produced a result.
    """
    h = hashlib.sha256()
    h.update(json.dumps(criteria, ensure_ascii=False, sort_keys=True).encode("utf-8"))
    for ch in references:
        h.update(f"\x00{ch.id}\x00{ch.text}".encode("utf-8"))
    return h.hexdigest()[:12]


def load_kb(kb_dir: str | Path | None = None, criteria: dict | None = None) -> KnowledgeBase:
    """Load the full KB. ``criteria`` overrides the file (e.g. an uploaded one)."""
    kb_dir = Path(kb_dir) if kb_dir else KB_DIR
    if criteria is None:
        crit = load_criteria(kb_dir / "criteria.json")
        source = str(Path("kb") / "criteria.json")
    else:
        crit = parse_criteria(copy.deepcopy(criteria))
        source = "session override"
    return KnowledgeBase(criteria=crit, references=load_references(kb_dir / "references"),
                         source=source)


def evaluation_groups(criteria: dict) -> list[tuple[str, list[dict]]]:
    """The 6 evaluation calls: one per 5E phase (2 indicators each) + TPACK (3)."""
    groups: list[tuple[str, list[dict]]] = []
    for phase in PHASES_5E:
        groups.append((phase, [i for i in criteria["indicators"] if i["phase"] == phase]))
    groups.append(("TPACK", [i for i in criteria["indicators"] if i["group"] == "TPACK"]))
    return groups
