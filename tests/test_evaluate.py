import csv
import io
import json

import pytest

from fake_llm import FakeLLM, schema_ids
from lpe.evaluate import (RESULT_CSV_COLUMNS, SYSTEM_RAG, SYSTEM_ZEROSHOT, evaluate_plan,
                          post_validate, rows_to_csv, verify_quote)
from lpe.llm import LLMError, parse_json_text, with_retries

PLAN = "ครูตั้งคำถามว่า ถ้าต้องพิมพ์ชื่อ\nตัวเอง 100 ครั้งจะทำอย่างไร\nนักเรียนจับคู่ทดลองเขียนโค้ด"
INDS = [{"id": "5E-ENG-1", "phase": "Engage", "name_th": "ก"},
        {"id": "5E-ENG-2", "phase": "Engage", "name_th": "ข"}]


@pytest.mark.parametrize("quote, ok", [
    ("ถ้าต้องพิมพ์ชื่อ ตัวเอง 100 ครั้ง", True),        # newline in plan vs space in quote
    ("ถ้าต้องพิมพ์ชื่อตัวเอง 100 ครั้ง", True),         # spaces removed (Thai PDF case)
    ("“ครูตั้งคำถามว่า”", True),                        # surrounding quote marks
    ("ครูตั้งคำถามว่า ... จับคู่ทดลอง", True),           # ellipsis: both fragments present
    ("ครูตั้งคำถามว่า ... สอบปลายภาค", False),          # one fragment invented
    ("นักเรียนสร้างเกมด้วย Scratch", False),           # not in plan
    ("ครู", False),                                    # too short
    ("", False),
])
def test_verify_quote(quote, ok):
    assert verify_quote(quote, PLAN) is ok


def test_post_validate_clamps_checks_and_filters():
    raw = {"results": [
        {"indicator_id": "5E-ENG-1", "score": 5, "evidence_quote": "นักเรียนจับคู่ทดลองเขียนโค้ด",
         "cited_kb_ids": ["5E-ENG-1", "made-up", "ref-loop"], "rationale_th": "r", "suggestion_th": "s"},
        {"indicator_id": "5E-ENG-2", "score": 2, "evidence_quote": "ข้อความที่ไม่มีอยู่จริงในแผน",
         "cited_kb_ids": [], "rationale_th": "", "suggestion_th": ""},
    ]}
    res = post_validate(raw, "Engage", INDS, PLAN, allowed_kb_ids={"5E-ENG-1", "ref-loop"})
    a, b = res
    assert a.score == 3 and "score_clamped" in a.notes
    assert a.evidence_verified is True
    assert a.cited_kb_ids == ["5E-ENG-1", "ref-loop"]
    assert any(n.startswith("dropped_citations: made-up") for n in a.notes)
    assert b.score == 2 and b.evidence_verified is False
    assert "score_without_verified_evidence" in b.notes


def test_post_validate_missing_and_invalid():
    raw = {"results": [{"indicator_id": "5E-ENG-1", "score": "abc", "evidence_quote": ""}]}
    a, b = post_validate(raw, "Engage", INDS, PLAN, set())
    assert a.score is None and "invalid_score" in a.notes
    assert b.score is None and b.notes == ["missing_in_model_output"]
    neg, _ = post_validate({"results": [{"indicator_id": "5E-ENG-1", "score": -2}]},
                           "Engage", INDS, PLAN, set())
    assert neg.score == 0 and "score_clamped" in neg.notes


def test_evaluate_rag_end_to_end(kb, plan_text, tmp_path):
    llm = FakeLLM()
    res = evaluate_plan(plan_text, kb, llm, mode="rag", plan_id="P01",
                        condition_format="standard", condition_structure="5E", cache_dir=tmp_path)
    assert len(llm.prompts) == 6                       # 5 phases + TPACK
    assert all(s == SYSTEM_RAG for s, _ in llm.prompts)
    assert "<retrieved_knowledge>" in llm.prompts[0][1]
    assert len(res.indicators) == 13
    assert res.total == 26 and res.total_5e == 20 and res.total_tpack == 6
    assert res.group_totals()["TPACK"] == {"score": 6, "max": 9}
    assert all(r.evidence_verified for r in res.indicators)
    assert all(r.cited_kb_ids == [r.indicator_id] for r in res.indicators)   # own id is retrieved
    assert res.kb_status == "draft_pending_ioc" and res.warnings
    assert set(res.retrieval) == {"Engage", "Explore", "Explain", "Elaborate", "Evaluate", "TPACK"}
    json.loads(res.to_json())
    assert "| 5E-ENG-1" in res.to_markdown()

    rows = list(csv.DictReader(io.StringIO(rows_to_csv(res.to_rows()))))
    assert list(rows[0]) == RESULT_CSV_COLUMNS and len(rows) == 13
    assert rows[0]["mode"] == "rag" and rows[0]["model"] == "fake-gen"


def test_evaluate_zeroshot_has_no_context_and_drops_citations(kb, plan_text):
    llm = FakeLLM()
    res = evaluate_plan(plan_text, kb, llm, mode="zeroshot", plan_id="P01")
    assert llm.embed_calls == []                       # no retrieval at all
    assert all(s == SYSTEM_ZEROSHOT for s, _ in llm.prompts)
    assert all("<retrieved_knowledge>" not in p for _, p in llm.prompts)
    assert all("ระดับคะแนน" not in p for _, p in llm.prompts)   # no rubric levels leaked
    assert all(r.cited_kb_ids == [] for r in res.indicators)
    assert res.embed_model is None and res.retrieval == {}


def test_incomplete_output_is_retried_once(kb, plan_text):
    calls = {"n": 0}

    def responder(prompt, schema, system):
        calls["n"] += 1
        ids = schema_ids(schema)
        if calls["n"] == 1:
            ids = ids[:1]                              # first answer misses an indicator
        return {"results": [{"indicator_id": i, "score": 1, "evidence_quote": "",
                             "cited_kb_ids": []} for i in ids]}

    res = evaluate_plan(plan_text, kb, FakeLLM(responder), mode="zeroshot")
    assert calls["n"] == 7
    assert all(r.score == 1 for r in res.indicators)
    assert any("retried" in w for w in res.warnings)


def test_invalid_arguments(kb):
    with pytest.raises(ValueError):
        evaluate_plan("x", kb, FakeLLM(), mode="other")
    with pytest.raises(ValueError):
        evaluate_plan("  ", kb, FakeLLM(), mode="zeroshot")


def test_retry_helper_and_json_parsing():
    class Err(Exception):
        def __init__(self, code):
            self.code = code

    attempts = {"n": 0}

    def flaky():
        attempts["n"] += 1
        if attempts["n"] < 3:
            raise Err(429)
        return "ok"

    assert with_retries(flaky, sleep=lambda s: None) == "ok" and attempts["n"] == 3
    with pytest.raises(Err):
        with_retries(lambda: (_ for _ in ()).throw(Err(400)), sleep=lambda s: None)
    assert parse_json_text('```json\n{"a": 1}\n```') == {"a": 1}
    with pytest.raises(LLMError):
        parse_json_text("not json")
