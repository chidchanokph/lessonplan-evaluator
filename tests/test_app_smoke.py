"""Every page renders without an exception (no API key, no network)."""

import os

import pytest

from conftest import ROOT

streamlit_testing = pytest.importorskip("streamlit.testing.v1")

PAGES = ["app_pages/evaluate.py", "app_pages/knowledge.py", "app_pages/compare.py",
         "app_pages/ioc.py", "app_pages/settings.py", "app_pages/history.py"]


@pytest.mark.parametrize("page", PAGES)
def test_page_renders_without_key(page, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.chdir(ROOT)
    at = streamlit_testing.AppTest.from_file(os.path.join(ROOT, "app.py"), default_timeout=30)
    at.run()
    if page != PAGES[0]:
        at.switch_page(page).run()
    assert not at.exception, [e.value for e in at.exception]
    assert at.title, "page has no title"


def test_evaluate_flow_with_fake_llm(monkeypatch, tmp_path):
    """Pick a sample, run a RAG evaluation with FakeLLM, check results and history render."""
    from fake_llm import FakeLLM
    import lpe.ui
    from lpe.rag import build_kb_index

    if not lpe.ui.list_samples():
        pytest.skip("no samples/")
    fake = FakeLLM()
    monkeypatch.setattr(lpe.ui, "get_llm", lambda: fake)
    monkeypatch.setattr(lpe.ui, "get_index", lambda kb, llm: build_kb_index(kb, llm, tmp_path))
    monkeypatch.chdir(ROOT)
    at = streamlit_testing.AppTest.from_file(os.path.join(ROOT, "app.py"), default_timeout=60)
    at.run()
    at.radio[0].set_value("เลือกแผนตัวอย่าง").run()
    assert at.selectbox[1].value == "standard" and at.selectbox[2].value == "5E"   # from file name
    at.button[0].click().run()
    assert not at.exception, [e.value for e in at.exception]
    assert len(fake.prompts) == 6
    assert any("ผลการประเมิน" in s.value for s in at.subheader)
    assert any(m.value == "26 / 39" for m in at.metric)


class _Upload:
    """Minimal stand-in for Streamlit's UploadedFile."""

    def __init__(self, name, data: bytes):
        import io
        self.name, self._data, self._buf = name, data, io.BytesIO(data)

    def getvalue(self):
        return self._data

    def read(self, *a):
        return self._buf.read(*a)

    def __getattr__(self, item):          # seek/tell/readline/... for pandas
        return getattr(self._buf, item)


def _run_with_uploads(monkeypatch, page, files: dict):
    import streamlit as st
    from streamlit.delta_generator import DeltaGenerator

    def fake_uploader(label, *args, **kwargs):
        for key, upload in files.items():
            if key in label:
                return upload
        return None

    monkeypatch.setattr(st, "file_uploader", fake_uploader)                   # st.file_uploader
    monkeypatch.setattr(DeltaGenerator, "file_uploader",                       # col.file_uploader
                        lambda self, label, *a, **k: fake_uploader(label))
    monkeypatch.chdir(ROOT)
    at = streamlit_testing.AppTest.from_file(os.path.join(ROOT, "app.py"), default_timeout=60)
    at.run()
    at.switch_page(page).run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def test_compare_page_with_uploads(monkeypatch):
    rows_s, rows_e = ["plan_id,condition_format,condition_structure,mode,model,indicator_id,score,"
                      "evidence_verified,timestamp"], ["plan_id,condition_format,condition_structure,"
                                                       "indicator_id,expert_id,score"]
    conds = {"A": ("standard", "5E"), "B": ("nonstandard", "5E"), "C": ("standard", "other"),
             "D": ("nonstandard", "other")}
    for p, (f, s) in conds.items():
        for k, ind in enumerate(["5E-ENG-1", "5E-ENG-2", "TPACK-TK"]):
            for mode in ("rag", "zeroshot"):
                rows_s.append(f"{p},{f},{s},{mode},m,{ind},{(k + len(p) + (mode == 'rag')) % 4},True,t")
            rows_e += [f"{p},{f},{s},{ind},E1,{k % 4}", f"{p},{f},{s},{ind},E2,{(k + 1) % 4}"]
    at = _run_with_uploads(monkeypatch, "app_pages/compare.py", {
        "ผลของระบบ": _Upload("s.csv", "\n".join(rows_s).encode()),
        "คะแนนผู้เชี่ยวชาญ": _Upload("e.csv", "\n".join(rows_e).encode())})
    assert any("ICC" in m.label for m in at.metric)


def test_ioc_page_with_upload(monkeypatch):
    from lpe.kb import EXPECTED_IDS
    csv_text = "indicator_id,expert_id,rating\n" + "\n".join(
        f"{i},E{k},+1" for i in EXPECTED_IDS for k in (1, 2, 3))
    at = _run_with_uploads(monkeypatch, "app_pages/ioc.py",
                           {"ไฟล์คะแนน IOC": _Upload("r.csv", csv_text.encode())})
    assert any("ioc_validated" in s.value for s in at.success)
