import numpy as np

from fake_llm import FakeLLM
from lpe.rag import (build_kb_index, cosine_top_k, detect_phase_headings, retrieve_for_plan,
                     split_plan, suggest_conditions)


def test_cosine_top_k_orders_by_similarity():
    m = np.array([[1, 0], [0, 1], [1, 1]], dtype=float)
    hits = cosine_top_k(np.array([1.0, 0.1]), m, k=2)
    assert [i for i, _ in hits] == [0, 2]
    assert hits[0][1] > hits[1][1]
    # a bonus can change the order
    hits = cosine_top_k(np.array([1.0, 0.1]), m, k=1, bonus=np.array([0, 0, 0.5]))
    assert hits[0][0] == 2


def test_split_plan_tags_phases_and_keeps_offsets(plan_text):
    chunks = split_plan(plan_text)
    for c in chunks:
        assert plan_text[c.start:c.end] == c.text
    phases = [c.phase for c in chunks]
    assert phases[0] is None
    assert [p for p in phases if p] == ["Engage", "Explore", "Explain", "Elaborate", "Evaluate"]


def test_split_long_paragraph_with_overlap():
    text = "ก" * 2000
    chunks = split_plan(text, max_chars=900, overlap=100)
    assert [(c.start, c.end) for c in chunks] == [(0, 900), (800, 1700), (1600, 2000)]


def test_suggest_conditions(plan_text):
    s = suggest_conditions(plan_text)
    assert s["structure"] == "5E" and len(s["phases_found"]) == 5
    assert suggest_conditions("ขั้นนำ\nขั้นสอน\nขั้นสรุป")["structure"] == "other"
    assert detect_phase_headings("ครูอธิบายยาวมาก " * 20) == []   # long lines are not headings


def test_index_cache_roundtrip(kb, tmp_path):
    llm = FakeLLM()
    idx = build_kb_index(kb, llm, tmp_path)
    assert not idx.from_cache and idx.chunk_vecs.shape[0] == 16
    assert {t for _, t in llm.embed_calls} == {"RETRIEVAL_DOCUMENT", "RETRIEVAL_QUERY"}
    llm2 = FakeLLM()
    idx2 = build_kb_index(kb, llm2, tmp_path)
    assert idx2.from_cache and llm2.embed_calls == []
    np.testing.assert_allclose(idx.chunk_vecs, idx2.chunk_vecs)


def test_retrieval_pins_rubric_and_prefers_own_phase(kb, plan_text, tmp_path):
    llm = FakeLLM()
    idx = build_kb_index(kb, llm, tmp_path)
    ctx = retrieve_for_plan(idx, plan_text, llm, k_kb=3, k_plan=2)
    assert list(ctx) == ["Engage", "Explore", "Explain", "Elaborate", "Evaluate", "TPACK"]
    for group, c in ctx.items():
        assert set(c.indicator_ids) <= c.kb_ids           # rubric always present
        assert all(len(h) == 2 for h in c.plan_hits.values())
        sims = [h.score for h in c.kb_hits if h.how == "similarity"]
        assert sims == sorted(sims, reverse=True)
    # every 5E indicator finds a passage from its own phase among its top-2
    for group in ["Engage", "Explore", "Explain", "Elaborate", "Evaluate"]:
        for iid, hits in ctx[group].plan_hits.items():
            assert group in [pc.phase for pc, _ in hits], (iid, hits)


def test_rubric_is_pinned_when_not_retrieved(kb, plan_text):
    llm = FakeLLM()
    idx = build_kb_index(kb, llm, cache_dir=None)
    ctx = retrieve_for_plan(idx, plan_text, llm, k_kb=1)
    tp = ctx["TPACK"]
    assert len([h for h in tp.kb_hits if h.how == "similarity"]) == 1
    assert {"TPACK-TK", "TPACK-CK", "TPACK-PK"} <= tp.kb_ids
    assert any(h.how == "pinned" for h in tp.kb_hits)
