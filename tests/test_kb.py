import copy
import json

import pytest

from lpe.kb import (EXPECTED_IDS, MAX_TOTAL, CriteriaError, KnowledgeBase, evaluation_groups,
                    indicator_chunk, kb_hash, load_kb, parse_criteria,
                    parse_reference_markdown, validate_criteria)


def test_fixture_is_valid(criteria):
    assert validate_criteria(criteria) == []
    assert len(EXPECTED_IDS) == 13 and MAX_TOTAL == 39


@pytest.mark.parametrize("mutate, message", [
    (lambda c: c["indicators"].pop(), "expected 13 indicators"),
    (lambda c: c.update(status="final"), "'status'"),
    (lambda c: c["indicators"][0].update(id="5E-ENG-9"), "unknown id"),
    (lambda c: c["indicators"][0].update(phase="Explore"), "phase must be"),
    (lambda c: c["indicators"][1].update(id="5E-ENG-1"), "duplicate id"),
    (lambda c: c["indicators"][2]["levels"].pop("3"), "'levels'"),
    (lambda c: c["indicators"][3]["levels"].update({"2": " "}), "non-empty"),
    (lambda c: c["indicators"][4].update(ioc=1.5), "ioc must be"),
    (lambda c: c["indicators"][5].update(name_th=""), "missing name_th"),
])
def test_invalid_criteria_detected(criteria, mutate, message):
    bad = copy.deepcopy(criteria)
    mutate(bad)
    errs = validate_criteria(bad)
    assert any(message in e for e in errs), errs
    with pytest.raises(CriteriaError):
        parse_criteria(bad)


def test_parse_criteria_from_json_text(criteria):
    assert parse_criteria(json.dumps(criteria))["version"] == "fixture-0.1"
    with pytest.raises(CriteriaError):
        parse_criteria("{not json")


def test_reference_chunks(kb):
    ids = [c.id for c in kb.references]
    assert ids == ["ref-loop", "ref-pair", "fixture-refs-3"]
    first = kb.references[0]
    assert first.kind == "reference" and "id:" not in first.text
    assert first.text.startswith("การวนซ้ำในภาษา Python")


def test_reference_parsing_ignores_preamble_and_empty_sections():
    md = "# Title\nintro text\n\n## A\nid: a-1\nbody a\n\n## Empty\n\n## B\nbody b\n"
    chunks = parse_reference_markdown(md, "x.md")
    assert [c.id for c in chunks] == ["a-1", "x-3"]


def test_kb_chunks_and_hash(kb, criteria):
    assert len(kb.chunks) == 13 + 3
    assert kb.chunks[0].kind == "indicator"
    text = indicator_chunk(kb.indicators[0]).text
    assert "5E-ENG-1" in text and "3 =" in text
    h1 = kb.hash
    changed = copy.deepcopy(criteria)
    changed["indicators"][0]["levels"]["3"] = "แก้ไขแล้ว"
    assert kb_hash(changed, kb.references) != h1
    assert KnowledgeBase(criteria=criteria, references=kb.references).hash == h1


def test_evaluation_groups(criteria):
    groups = evaluation_groups(criteria)
    assert [g for g, _ in groups] == ["Engage", "Explore", "Explain", "Elaborate", "Evaluate", "TPACK"]
    assert [len(i) for _, i in groups] == [2, 2, 2, 2, 2, 3]


def test_load_kb_from_directory(tmp_path, criteria):
    (tmp_path / "references").mkdir()
    (tmp_path / "criteria.json").write_text(json.dumps(criteria, ensure_ascii=False), encoding="utf-8")
    (tmp_path / "references" / "r.md").write_text("## H\nid: h\ntext\n", encoding="utf-8")
    kb = load_kb(tmp_path)
    assert kb.status == "draft_pending_ioc" and not kb.is_validated
    assert [c.id for c in kb.references] == ["h"]
    with pytest.raises(CriteriaError):
        load_kb(tmp_path / "missing")
