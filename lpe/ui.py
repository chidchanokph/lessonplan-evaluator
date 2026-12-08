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


# --------------------------------------------------------------------------- brand
# Colours, shape and type follow the TSS design system (โรงเรียนสาธิตแห่งมหาวิทยาลัยธรรมศาสตร์).
# The brand face (Anantasorn Reno) is a licensed font and is not shipped in this public
# repository: it is named first so machines that have it installed use it, then Anuphan.
LOGO = REPO_ROOT / "static" / "tss-lockup-th.jpg"
SEAL = REPO_ROOT / "static" / "thammasat-seal.png"

_BRAND_CSS = """
<style>
:root{
  --ci-red:#c11b32; --ci-red-600:#a30a1a; --ci-red-700:#81000d; --ci-red-800:#5c000d;
  --ci-yellow:#fad157; --bg:#f9f9f9; --white:#fefefe;
  --grey-400:#babdc2; --grey-600:#63666a; --grey-800:#313235; --grey-900:#151617;
}
html, body, [class*="css"], .stApp, .stMarkdown, button, input, textarea, select {
  font-family:"Anantasorn Reno","Anuphan",ui-sans-serif,system-ui,sans-serif !important;
}
.stApp h1, .stApp h2, .stApp h3, .stApp h4 { color:var(--grey-900); letter-spacing:0; }
.stApp h1 { font-weight:700; }
.stApp h2, .stApp h3 { font-weight:600; }
.stApp a { color:var(--ci-red); }
.stApp a:hover { color:var(--ci-red-600); }
/* primary button: brand red, yellow label, darker on hover / press */
.stApp button[kind="primary"], .stApp [data-testid="stBaseButton-primary"] {
  background:var(--ci-red) !important; border-color:var(--ci-red) !important;
  color:var(--ci-yellow) !important; font-weight:600; min-height:48px; padding:0 32px;
  transition:background-color .15s;
}
.stApp [data-testid="stBaseButton-primary"] p { color:var(--ci-yellow) !important; font-weight:600; }
.stApp [data-testid="stBaseButton-primary"]:hover { background:var(--ci-red-700) !important; border-color:var(--ci-red-700) !important; }
.stApp [data-testid="stBaseButton-primary"]:active { background:var(--ci-red-800) !important; }
.stApp [data-testid="stBaseButton-primary"]:disabled { background:#d4d7da !important; border-color:#d4d7da !important; }
.stApp [data-testid="stBaseButton-primary"]:disabled p { color:var(--grey-400) !important; }
/* secondary buttons: red outline pill */
.stApp [data-testid="stBaseButton-secondary"] {
  border:1.5px solid var(--ci-red) !important; color:var(--ci-red) !important; background:transparent !important;
  transition:background-color .15s, color .15s;
}
.stApp [data-testid="stBaseButton-secondary"] p { color:inherit !important; }
.stApp [data-testid="stBaseButton-secondary"]:hover { background:var(--ci-red) !important; color:var(--white) !important; }
.stApp [data-testid="stBaseButton-secondary"]:active { background:var(--ci-red-600) !important; }
/* keyboard focus */
.stApp button:focus-visible, .stApp a:focus-visible, .stApp input:focus-visible,
.stApp textarea:focus-visible { outline:2px solid var(--grey-900) !important; outline-offset:2px; }
/* white cards on the grey page */
.stApp [data-testid="stExpander"] details, .stApp [data-testid="stMetric"] {
  background:var(--white); border:1px solid var(--grey-400);
}
.stApp [data-testid="stMetric"] { padding:16px; }
.stApp [data-testid="stMetricValue"] { color:var(--ci-red); font-weight:700; }
/* sidebar: active page in red */
[data-testid="stSidebarNav"] a[aria-current="page"] span { color:var(--ci-red) !important; font-weight:600; }
[data-testid="stSidebarNav"] a:hover span { color:var(--ci-red) !important; }
/* page title: red rule underneath */
.stApp [data-testid="stHeadingWithActionElements"]:has(h1) { border-bottom:2px solid var(--ci-red); margin-bottom:4px; }
.stApp [data-testid="stCaptionContainer"] { color:var(--grey-600); }
</style>
"""


def apply_brand() -> None:
    """Inject the TSS brand styling (call once per run, from app.py)."""
    st.markdown(_BRAND_CSS, unsafe_allow_html=True)


def page_header(title: str, subtitle: str = "") -> None:
    """Page title (with the brand's red rule, see CSS) and one plain sentence under it."""
    st.title(title)
    if subtitle:
        st.caption(subtitle)


_TH_MONTHS = ["ม.ค.", "ก.พ.", "มี.ค.", "เม.ย.", "พ.ค.", "มิ.ย.", "ก.ค.", "ส.ค.", "ก.ย.", "ต.ค.", "พ.ย.", "ธ.ค."]


def thai_datetime(iso: str) -> str:
    """'2026-12-08T12:40:51+00:00' -> '8 ธ.ค. 2569 19:40' (Bangkok time, Buddhist era)."""
    from datetime import datetime, timedelta, timezone
    try:
        dt = datetime.fromisoformat(iso)
    except (TypeError, ValueError):
        return str(iso)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    dt = dt.astimezone(timezone(timedelta(hours=7)))
    return f"{dt.day} {_TH_MONTHS[dt.month - 1]} {dt.year + 543} {dt:%H:%M}"


# --------------------------------------------------------------------------- results
def render_result(res, kb: KnowledgeBase, key: str = "result", heading: str | None = None) -> None:
    """Full view of one evaluation: totals, per-indicator evidence, retrieval, downloads."""
    import pandas as pd

    from .evaluate import MAX_TOTAL, rows_to_csv
    from .kb import PHASE_TH, indicator_chunk

    st.subheader(heading or f"ผลการประเมิน: {res.plan_id}")
    if res.kb_status != "ioc_validated":
        st.warning("ผลนี้ได้จากเกณฑ์ฉบับร่างที่ยังไม่ผ่าน IOC")
    m = st.columns(4)
    m[0].metric("คะแนนรวม", f"{res.total} / {MAX_TOTAL}")
    m[1].metric("5E", f"{res.total_5e} / 30")
    m[2].metric("TPACK", f"{res.total_tpack} / 9")
    m[3].metric("หลักฐานยืนยันในแผน", f"{sum(r.evidence_verified for r in res.indicators)} / 13")
    st.caption(f"โหมด {res.mode} · โมเดล {res.gen_model}"
               + (f" · embedding {res.embed_model}" if res.embed_model else "")
               + f" · เกณฑ์ {res.kb_version} ({res.kb_status}, hash {res.kb_hash}) · "
               f"{res.duration_s:.1f} วินาที · {thai_datetime(res.timestamp)}")

    left, right = st.columns([1, 2])
    with left:
        gt = pd.DataFrame([{"ขั้น/กลุ่ม": PHASE_TH.get(g, g), "คะแนน": t["score"], "เต็ม": t["max"],
                            "ร้อยละ": 100 * t["score"] / t["max"]} for g, t in res.group_totals().items()])
        st.dataframe(gt, hide_index=True, column_config={
            "ร้อยละ": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%.0f%%")})
    with right:
        tbl = pd.DataFrame([{
            "ตัวชี้วัด": r.indicator_id, "ชื่อ": r.name_th,
            "คะแนน": r.score if r.score is not None else 0,
            "หลักฐานยืนยัน": r.evidence_verified,
            "อ้างอิงเกณฑ์": ", ".join(r.cited_kb_ids),
            "หมายเหตุ": "; ".join(r.notes)} for r in res.indicators])
        st.dataframe(tbl, hide_index=True, column_config={
            "คะแนน": st.column_config.ProgressColumn(min_value=0, max_value=3, format="%d"),
            "หลักฐานยืนยัน": st.column_config.CheckboxColumn()})

    st.markdown("**รายละเอียดรายตัวชี้วัด**")
    for r in res.indicators:
        label = f"{r.indicator_id} · {r.name_th} — {r.score if r.score is not None else '-'}/3"
        with st.expander(label):
            if r.evidence_quote:
                st.markdown(f"> {r.evidence_quote}")
                st.caption("พบข้อความนี้ในแผนการสอน" if r.evidence_verified
                           else "ไม่พบข้อความนี้ในแผนการสอนแบบตรงตัว — ควรตรวจสอบด้วยตนเอง")
            else:
                st.caption("ไม่มีหลักฐานที่ยกมาจากแผน")
            st.markdown(f"**เหตุผล:** {r.rationale_th or '-'}")
            st.markdown(f"**ข้อเสนอแนะ:** {r.suggestion_th or '-'}")
            if r.cited_kb_ids:
                st.markdown("**เกณฑ์/ความรู้ที่อ้างอิง:**")
                chunks = {c.id: c for c in kb.chunks}
                for cid in r.cited_kb_ids:
                    ch = chunks.get(cid)
                    st.markdown(f"- `{cid}` " + (ch.title if ch else "(ไม่พบในฐานความรู้ปัจจุบัน)"))
                    if ch and ch.kind == "indicator":
                        try:
                            st.text(indicator_chunk(kb.indicator(cid)).text)
                        except (KeyError, ValueError):
                            pass
            if r.notes:
                st.caption("การตรวจสอบหลังประมวลผล: " + "; ".join(r.notes))

    if res.retrieval:
        with st.expander("ความโปร่งใสของการสืบค้น (สิ่งที่ส่งให้โมเดลในแต่ละขั้น พร้อมค่าความคล้าย)"):
            for g, items in res.retrieval.items():
                st.markdown(f"**{PHASE_TH.get(g, g)}**")
                st.dataframe(pd.DataFrame(items), hide_index=True)
    if res.warnings:
        with st.expander("คำเตือนระหว่างประมวลผล"):
            for w in res.warnings:
                st.write("- " + w)

    d1, d2, d3 = st.columns(3)
    d1.download_button("ดาวน์โหลด JSON", res.to_json(), f"{res.plan_id}_{res.mode}.json",
                       "application/json", width="stretch", key=f"{key}-json")
    d2.download_button("ดาวน์โหลด CSV", rows_to_csv(res.to_rows()), f"{res.plan_id}_{res.mode}.csv",
                       "text/csv", width="stretch", key=f"{key}-csv")
    d3.download_button("ดาวน์โหลดรายงาน Markdown", res.to_markdown(), f"{res.plan_id}_{res.mode}.md",
                       "text/markdown", width="stretch", key=f"{key}-md")

    if res.plan_text:
        with st.expander("ข้อความแผนการสอนที่ประเมิน"):
            st.text(res.plan_text)


def thai_stamp() -> str:
    """File-name stamp in Bangkok time, e.g. 25691208-1940 (Buddhist-era year)."""
    from datetime import datetime, timedelta, timezone
    now = datetime.now(timezone(timedelta(hours=7)))
    return f"{now.year + 543}{now:%m%d-%H%M}"
