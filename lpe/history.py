"""Evaluation history that survives restarts by living in files the user keeps.

Streamlit Community Cloud wipes its disk on every restart, so the app does not
store history itself. Instead the user downloads a *history file* (JSON) and
uploads it again later; the app merges what is uploaded with this session's
runs. Any of these files can be uploaded:

* a history file made by :func:`to_history_json` (``{"format": "lpe-history", ...}``);
* the single-result JSON offered after each evaluation;
* a plain JSON list of results.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone

from .evaluate import EvaluationResult

HISTORY_FORMAT = "lpe-history"
HISTORY_VERSION = 1


class HistoryError(ValueError):
    """An uploaded file is not a history or result file."""


def to_history_json(results: list[EvaluationResult]) -> str:
    """One JSON file holding every result in full (scores, evidence, plan text)."""
    return json.dumps({
        "format": HISTORY_FORMAT,
        "version": HISTORY_VERSION,
        "exported_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "count": len(results),
        "results": [r.to_dict() for r in sort_results(results)],
    }, ensure_ascii=False, indent=2)


def parse_history(data: bytes | str) -> list[EvaluationResult]:
    """Read a history file, a single result file or a list of results."""
    if isinstance(data, bytes):
        data = data.decode("utf-8-sig")
    try:
        obj = json.loads(data)
    except json.JSONDecodeError as exc:
        raise HistoryError(f"ไม่ใช่ไฟล์ JSON ที่อ่านได้ ({exc.msg})") from exc
    if isinstance(obj, dict) and obj.get("format") == HISTORY_FORMAT:
        items = obj.get("results", [])
    elif isinstance(obj, dict) and "indicators" in obj:
        items = [obj]
    elif isinstance(obj, list):
        items = obj
    else:
        raise HistoryError("ไม่พบผลการประเมินในไฟล์นี้ (ต้องเป็นไฟล์ประวัติหรือไฟล์ JSON ผลการประเมินจากระบบนี้)")
    out = []
    for n, item in enumerate(items, 1):
        if not isinstance(item, dict) or "indicators" not in item:
            raise HistoryError(f"รายการที่ {n} ไม่ใช่ผลการประเมิน")
        try:
            out.append(EvaluationResult.from_dict(item))
        except TypeError as exc:
            raise HistoryError(f"รายการที่ {n} ขาดข้อมูลที่จำเป็น ({exc})") from exc
    return out


def merge(*groups: list[EvaluationResult]) -> list[EvaluationResult]:
    """Union of several lists, one copy per run (same plan, mode, model and time)."""
    seen: dict[str, EvaluationResult] = {}
    for group in groups:
        for r in group:
            seen.setdefault(r.key, r)
    return sort_results(list(seen.values()))


def sort_results(results: list[EvaluationResult]) -> list[EvaluationResult]:
    """Newest first."""
    return sorted(results, key=lambda r: r.timestamp, reverse=True)
