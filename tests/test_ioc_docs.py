import io

import pandas as pd
import pytest

from lpe.docs_io import read_plan
from lpe.ioc import apply_ioc, compute_ioc
from lpe.kb import EXPECTED_IDS, validate_criteria


def _ratings(values: dict[str, list]) -> pd.DataFrame:
    rows = [(iid, f"E{k + 1}", r) for iid, rs in values.items() for k, r in enumerate(rs)]
    return pd.DataFrame(rows, columns=["indicator_id", "expert_id", "rating"])


def test_ioc_values_and_thresholds():
    t = compute_ioc(_ratings({"5E-ENG-1": ["+1", 1, 1], "5E-ENG-2": [1, 1, 0],
                              "TPACK-TK": [1, 0, 0], "5E-EXP-1": [1, -1, 0]})).set_index("indicator_id")
    assert t.loc["5E-ENG-1", "ioc"] == pytest.approx(1.0) and t.loc["5E-ENG-1", "result"] == "ดี"
    assert t.loc["5E-ENG-2", "ioc"] == pytest.approx(2 / 3)
    assert t.loc["5E-ENG-2", "result"] == "ผ่าน"       # 0.667 < 0.67 -> pass, not "good"
    assert t.loc["TPACK-TK", "passed"] == False and t.loc["TPACK-TK", "result"] == "ต้องปรับปรุง"  # noqa: E712
    assert t.loc["5E-EXP-1", "ioc"] == pytest.approx(0.0)
    assert list(t.index) == ["5E-ENG-1", "5E-ENG-2", "5E-EXP-1", "TPACK-TK"]   # indicator order


def test_ioc_rejects_bad_ratings():
    with pytest.raises(ValueError):
        compute_ioc(_ratings({"5E-ENG-1": [2]}))
    with pytest.raises(ValueError, match="missing columns"):
        compute_ioc(pd.DataFrame({"indicator_id": ["x"], "rating": [1]}))


def test_apply_ioc_sets_status(criteria):
    all_pass = compute_ioc(_ratings({iid: [1, 1, 0] for iid in EXPECTED_IDS}))
    new = apply_ioc(criteria, all_pass)
    assert new["status"] == "ioc_validated"
    assert all(i["ioc"] == 0.67 for i in new["indicators"])
    assert validate_criteria(new) == []
    assert criteria["indicators"][0]["ioc"] is None          # original untouched

    one_fails = compute_ioc(_ratings({**{iid: [1, 1, 1] for iid in EXPECTED_IDS}, "TPACK-PK": [0, 0, 1]}))
    assert apply_ioc(criteria, one_fails)["status"] == "draft_pending_ioc"
    partial = compute_ioc(_ratings({"5E-ENG-1": [1, 1, 1]}))
    assert apply_ioc(criteria, partial)["status"] == "draft_pending_ioc"


def test_read_plan_txt_and_docx():
    assert read_plan("a.md", "สวัสดี\r\n\r\n\r\n\r\nPython".encode("utf-8")) == "สวัสดี\n\nPython"
    assert read_plan("a.txt", "ภาษาไทย".encode("cp874")) == "ภาษาไทย"

    from docx import Document
    doc = Document()
    doc.add_paragraph("ขั้นสร้างความสนใจ")
    table = doc.add_table(rows=1, cols=2)
    table.rows[0].cells[0].text = "กิจกรรม"
    table.rows[0].cells[1].text = "สื่อ"
    doc.add_paragraph("ท้ายเอกสาร")
    buf = io.BytesIO()
    doc.save(buf)
    text = read_plan("plan.docx", buf.getvalue())
    assert text.splitlines()[:3] == ["ขั้นสร้างความสนใจ", "กิจกรรม | สื่อ", ""]
    assert text.endswith("ท้ายเอกสาร")
    with pytest.raises(ValueError):
        read_plan("x.pptx", b"")


# ---------------------------------------------------------------- history files
def test_history_round_trip_and_merge():
    from lpe.evaluate import EvaluationResult, IndicatorResult
    from lpe.history import HistoryError, merge, parse_history, to_history_json

    def make(ts, score):
        return EvaluationResult(
            plan_id="p1", condition_format="standard", condition_structure="5E", mode="rag",
            gen_model="m", embed_model="e", kb_version="v", kb_status="draft_pending_ioc",
            kb_hash="h", timestamp=ts, duration_s=1.0, plan_text="แผน",
            indicators=[IndicatorResult("5E-ENG-1", "Engage", "Engage", "ชื่อ", score,
                                        evidence_quote="แผน", evidence_verified=True)])

    a, b = make("2026-12-08T12:00:00+00:00", 2), make("2026-12-08T13:00:00+00:00", 3)
    back = parse_history(to_history_json([a, b]))
    assert [r.timestamp for r in back] == [b.timestamp, a.timestamp]   # newest first
    assert back[0].indicators[0].score == 3 and back[0].plan_text == "แผน"
    assert back[0].total == 3 and back[0].to_dict() == b.to_dict()
    single = parse_history(a.to_json().encode())                       # one result file
    assert len(merge(back, single)) == 2                               # no duplicate
    with pytest.raises(HistoryError):
        parse_history(b'{"hello": 1}')
    with pytest.raises(HistoryError):
        parse_history(b"not json")
