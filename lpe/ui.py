"""Small Streamlit helpers shared by the pages (labels, KB / LLM loading, banners)."""

from __future__ import annotations

import re
from pathlib import Path

import streamlit as st

from .kb import REPO_ROOT, CriteriaError, KnowledgeBase, load_kb
from .llm import GeminiLLM, configured_models, has_api_key
from .rag import build_kb_index

SAMPLES_DIR = REPO_ROOT / "samples"

FORMAT_LABELS = {"standard": "มาตรฐาน (Standard format)",
                 "nonstandard": "ไม่มาตรฐาน (Non-standard format)"}
STRUCTURE_LABELS = {"5E": "แบบ 5E (5E-structured)", "other": "อิสระ / แบบอื่น (Free-form)"}
MODE_LABELS = {"rag": "RAG — ใช้ฐานความรู้ (ระบบที่วิจัย)",
               "zeroshot": "Zero-shot — ไม่ใช้ฐานความรู้ (baseline เปรียบเทียบ)"}
QUADRANTS = {"q1": ("standard", "5E"), "q2": ("nonstandard", "5E"),
             "q3": ("standard", "other"), "q4": ("nonstandard", "other")}


def get_kb(show_error: bool = True) -> KnowledgeBase | None:
    """Load the KB (session override if one was uploaded/edited); None on error."""
    try:
        return load_kb(criteria=st.session_state.get("criteria_override"))
    except CriteriaError as exc:
        if show_error:
            st.error(
                "โหลดเกณฑ์ประเมินไม่สำเร็จ: " + str(exc)
                + "\n\nตรวจสอบไฟล์ `kb/criteria.json` ใน repository หรืออัปโหลดเกณฑ์ที่หน้า "
                  "**เกณฑ์และฐานความรู้**"
            )
        return None


def kb_status_banner(kb: KnowledgeBase) -> None:
    if not kb.is_validated:
        st.warning(
            f"เกณฑ์ฉบับ **{kb.version}** ยังเป็นฉบับร่าง (status = `{kb.status}`) "
            "ยังไม่ผ่านการตรวจสอบความตรงเชิงเนื้อหาด้วย IOC — ใช้เพื่อทดลองระบบเท่านั้น "
            "ยังไม่ควรนำผลไปรายงานเป็นผลการวิจัย"
        )
    if st.session_state.get("criteria_override") is not None:
        st.info("กำลังใช้เกณฑ์ที่แก้ไข/อัปโหลดในเซสชันนี้ (ไม่ใช่ไฟล์ใน repository)")


def missing_key_help() -> None:
    st.error("ยังไม่ได้ตั้งค่า **GEMINI_API_KEY** จึงยังประเมินไม่ได้ (หน้าอื่น ๆ ยังใช้งานได้ตามปกติ)")
    st.markdown(
        "**วิธีเพิ่มคีย์**\n"
        "- **Streamlit Community Cloud:** เปิดแอป → เมนู **Manage app** (มุมขวาล่าง) → "
        "**⋮ → Settings → Secrets** แล้ววางบรรทัด\n"
        "  ```toml\n  GEMINI_API_KEY = \"คีย์ของคุณ\"\n  ```\n"
        "  กด Save แอปจะรีสตาร์ตเอง\n"
        "- **รันในเครื่อง:** คัดลอก `.streamlit/secrets.toml.example` เป็น `.streamlit/secrets.toml` "
        "แล้วใส่คีย์ (ไฟล์นี้ถูก .gitignore ไว้ ห้าม commit)\n"
        "- ขอคีย์ได้ที่ Google AI Studio (aistudio.google.com → Get API key)"
    )


@st.cache_resource(show_spinner=False)
def _cached_llm(gen_model: str, embed_model: str, temperature: float) -> GeminiLLM:
    return GeminiLLM(gen_model=gen_model, embed_model=embed_model, temperature=temperature)


def get_llm() -> GeminiLLM | None:
    """The Gemini client, or None if no key is configured."""
    if not has_api_key():
        return None
    cfg = configured_models()
    return _cached_llm(cfg["GEN_MODEL"], cfg["EMBED_MODEL"], cfg["TEMPERATURE"])


@st.cache_resource(show_spinner=False, max_entries=4)
def _cached_index(kb_hash: str, embed_model: str, _kb: KnowledgeBase, _llm):
    return build_kb_index(_kb, _llm)


def get_index(kb: KnowledgeBase, llm):
    """KB vector index, cached in memory per (KB hash, embedding model) and on disk."""
    return _cached_index(kb.hash, llm.embed_model, kb, llm)


def list_samples() -> list[Path]:
    if not SAMPLES_DIR.exists():
        return []
    return sorted(p for p in SAMPLES_DIR.iterdir() if p.suffix.lower() in (".md", ".txt"))


def guess_condition_from_name(name: str) -> tuple[str, str] | None:
    """Read the 2x2 condition from a file name such as ``q2_...md`` or ``..._nonstandard_5e``."""
    s = name.lower()
    m = re.search(r"(?<![a-z0-9])q([1-4])(?![0-9])", s)
    if m:
        return QUADRANTS[f"q{m.group(1)}"]
    fmt = "nonstandard" if re.search(r"non-?standard", s) else ("standard" if "standard" in s else None)
    struct = "5E" if "5e" in s else ("other" if re.search(r"other|free", s) else None)
    return (fmt, struct) if fmt and struct else None
