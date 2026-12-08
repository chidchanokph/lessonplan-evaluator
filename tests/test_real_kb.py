"""Checks against Team KB's real files (kb/, samples/). Skipped if they are absent."""

from pathlib import Path

import pytest

from fake_llm import FakeLLM
from lpe.evaluate import evaluate_plan
from lpe.kb import KB_DIR, load_kb, parse_reference_markdown
from lpe.rag import suggest_conditions
from lpe.ui import SAMPLES_DIR, guess_condition_from_name

pytestmark = pytest.mark.skipif(not (KB_DIR / "criteria.json").exists(),
                                reason="Team KB files not present")


def test_real_kb_loads_and_ids_are_explicit():
    kb = load_kb()
    assert len(kb.indicators) == 13
    assert kb.references, "no reference chunks found"
    ids = [c.id for c in kb.chunks]
    assert len(ids) == len(set(ids))
    # every chunk declared its own id (no auto-generated or de-duplicated ids)
    declared = set()
    for path in sorted((KB_DIR / "references").glob("*.md")):
        text = path.read_text(encoding="utf-8")
        declared |= {c.id for c in parse_reference_markdown(text, path.name)}
    assert {c.id for c in kb.references} == declared
    # Thai has no spaces: measure size in characters, never str.split()
    assert all(len(c.text) > 50 for c in kb.references)


SAMPLES = sorted(SAMPLES_DIR.glob("*.md")) if SAMPLES_DIR.exists() else []


@pytest.mark.parametrize("path", SAMPLES, ids=lambda p: p.name)
def test_samples_condition_and_fake_evaluation(path, tmp_path):
    expected = guess_condition_from_name(path.name)
    assert expected is not None, "sample file name should encode the 2x2 condition"
    text = path.read_text(encoding="utf-8")
    guess = suggest_conditions(text)
    assert (guess["format"], guess["structure"]) == expected   # heuristic agrees with design

    res = evaluate_plan(text, load_kb(), FakeLLM(), mode="rag", plan_id=path.stem,
                        condition_format=expected[0], condition_structure=expected[1],
                        cache_dir=tmp_path)
    assert len(res.indicators) == 13 and res.total == 26
    assert all(r.evidence_verified for r in res.indicators)
