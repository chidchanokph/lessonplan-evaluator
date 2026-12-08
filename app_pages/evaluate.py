"""Page 1: evaluate a lesson plan (paste / upload / sample) and keep a session history."""

import pandas as pd
import streamlit as st

from lpe.docs_io import SUPPORTED, read_plan
from lpe.evaluate import MAX_TOTAL, EvaluationResult, evaluate_plan, rows_to_csv
from lpe.kb import PHASE_TH, indicator_chunk
from lpe.llm import LLMError
from lpe.rag import suggest_conditions
from lpe.ui import (FORMAT_LABELS, MODE_LABELS, STRUCTURE_LABELS, get_index, get_kb, get_llm,
                    guess_condition_from_name, kb_status_banner, list_samples, missing_key_help)

st.title("ประเมินแผนการสอน")
st.caption("ระบบประเมินแผนการจัดการเรียนรู้วิชาการเขียนโปรแกรมตาม 13 ตัวชี้วัด "
           "(5E 10 ตัวชี้วัด + TPACK 3 ตัวชี้วัด) ระดับคะแนน 0–3 คะแนนเต็ม 39")

kb = get_kb()
if kb is None:
    st.stop()
kb_status_banner(kb)
llm = get_llm()
if llm is None:
    missing_key_help()

st.session_state.setdefault("history", [])

# ------------------------------------------------------------------ 1. input
st.subheader("1. แผนการสอน")
source = st.radio("แหล่งข้อมูล", ["วางข้อความ", "อัปโหลดไฟล์", "เลือกแผนตัวอย่าง"],
                  horizontal=True, label_visibility="collapsed")
plan_text, default_id, name_hint = "", "plan-01", None

if source == "วางข้อความ":
    plan_text = st.text_area("วางข้อความแผนการสอน", height=260,
                             placeholder="วางเนื้อหาแผนการจัดการเรียนรู้ที่นี่ ...")
elif source == "อัปโหลดไฟล์":
    up = st.file_uploader("ไฟล์แผนการสอน (.txt .md .docx .pdf)", type=[s[1:] for s in SUPPORTED])
    if up is not None:
        try:
            plan_text = read_plan(up.name, up.getvalue())
            default_id, name_hint = up.name.rsplit(".", 1)[0], up.name
        except Exception as exc:  # noqa: BLE001
            st.error(f"อ่านไฟล์ไม่สำเร็จ: {exc}")
        if plan_text:
            with st.expander(f"ข้อความที่อ่านได้ ({len(plan_text):,} ตัวอักษร)"):
                st.text(plan_text[:6000] + ("\n..." if len(plan_text) > 6000 else ""))
        elif up is not None:
            st.warning("ไม่พบข้อความในไฟล์ (PDF ที่เป็นภาพสแกนต้องแปลงเป็นข้อความก่อน)")
else:
    samples = list_samples()
    if not samples:
        st.info("ยังไม่มีแผนตัวอย่างในโฟลเดอร์ `samples/`")
    else:
        pick = st.selectbox("แผนตัวอย่าง", samples, format_func=lambda p: p.name)
        plan_text = pick.read_text(encoding="utf-8")
        default_id, name_hint = pick.stem, pick.name
        with st.expander("ดูเนื้อหาแผนตัวอย่าง"):
            st.markdown(plan_text)

# ---------------------------------------------------------- 2. run settings
st.subheader("2. ข้อมูลการทดลอง")
guess = suggest_conditions(plan_text) if plan_text.strip() else None
from_name = guess_condition_from_name(name_hint) if name_hint else None
default_fmt, default_struct = from_name or ((guess["format"], guess["structure"]) if guess else ("standard", "5E"))

c1, c2, c3 = st.columns([1.2, 1, 1])
plan_id = c1.text_input("รหัสแผน (plan_id)", value=default_id,
                        help="ใช้รหัสเดียวกับในไฟล์คะแนนผู้เชี่ยวชาญ เพื่อจับคู่ตอนเปรียบเทียบ")
fmt = c2.selectbox("มิติที่ 1: รูปแบบเอกสาร", list(FORMAT_LABELS), format_func=FORMAT_LABELS.get,
                   index=list(FORMAT_LABELS).index(default_fmt), key=f"fmt-{default_id}")
struct = c3.selectbox("มิติที่ 2: โครงสร้างการสอน", list(STRUCTURE_LABELS),
                      format_func=STRUCTURE_LABELS.get,
                      index=list(STRUCTURE_LABELS).index(default_struct), key=f"struct-{default_id}")
if guess:
    st.caption(
        f"ระบบคาดคะเนจากข้อความ: {FORMAT_LABELS[guess['format']]} / {STRUCTURE_LABELS[guess['structure']]} "
        f"(พบหัวข้อขั้น 5E: {', '.join(guess['phases_found']) or '-'}; "
        f"หัวข้อแผนมาตรฐาน {len(guess['standard_headers_found'])} หัวข้อ) — ผู้วิจัยเป็นผู้กำหนดเงื่อนไขจริง")
mode = st.radio("โหมดการประเมิน", list(MODE_LABELS), format_func=MODE_LABELS.get, horizontal=True)

run = st.button("ประเมินแผนการสอน", type="primary",
                disabled=llm is None or not plan_text.strip() or not plan_id.strip())

if run:
    with st.status("กำลังประเมิน ...", expanded=True) as status:
        bar = st.progress(0.0)
        msg = st.empty()

        def progress(frac, text):
            bar.progress(min(max(frac, 0.0), 1.0))
            msg.write(text)

        try:
            index = None
            if mode == "rag":
                progress(0.02, "เตรียมดัชนีเวกเตอร์ของฐานความรู้ (ครั้งแรกอาจใช้เวลาสักครู่)")
                index = get_index(kb, llm)
            res = evaluate_plan(plan_text, kb, llm, mode=mode, plan_id=plan_id.strip(),
                                condition_format=fmt, condition_structure=struct,
                                index=index, progress=progress)
            st.session_state["last_result"] = res
            st.session_state["history"].append(res)
            status.update(label=f"ประเมินเสร็จใน {res.duration_s:.1f} วินาที", state="complete",
                          expanded=False)
        except LLMError as exc:
            status.update(label="เรียกใช้โมเดลไม่สำเร็จ", state="error")
            st.error(f"{exc}\n\nตรวจสอบคีย์/ชื่อโมเดลที่หน้า **ตั้งค่า/ตรวจสอบการเชื่อมต่อ** "
                     "หรือรอสักครู่หากโควตาเต็ม (HTTP 429)")
        except Exception as exc:  # noqa: BLE001
            status.update(label="เกิดข้อผิดพลาด", state="error")
            st.exception(exc)


# ---------------------------------------------------------------- 3. results
def show_result(res: EvaluationResult) -> None:
    st.subheader(f"3. ผลการประเมิน: {res.plan_id}")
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
               f"{res.duration_s:.1f} วินาที · {res.timestamp}")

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
                        st.text(indicator_chunk(kb.indicator(cid)).text)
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
                       "application/json", width="stretch")
    d2.download_button("ดาวน์โหลด CSV", rows_to_csv(res.to_rows()), f"{res.plan_id}_{res.mode}.csv",
                       "text/csv", width="stretch")
    d3.download_button("ดาวน์โหลดรายงาน Markdown", res.to_markdown(), f"{res.plan_id}_{res.mode}.md",
                       "text/markdown", width="stretch")


if st.session_state.get("last_result") is not None:
    show_result(st.session_state["last_result"])

# ---------------------------------------------------------------- 4. history
history: list[EvaluationResult] = st.session_state["history"]
if history:
    st.subheader("ประวัติการประเมินในเซสชันนี้")
    st.dataframe(pd.DataFrame([{
        "plan_id": h.plan_id, "รูปแบบ": h.condition_format, "โครงสร้าง": h.condition_structure,
        "โหมด": h.mode, "โมเดล": h.gen_model, "คะแนนรวม": h.total, "5E": h.total_5e,
        "TPACK": h.total_tpack, "เวลา (วินาที)": h.duration_s, "timestamp": h.timestamp,
    } for h in history]), hide_index=True)
    rows = [row for h in history for row in h.to_rows()]
    c1, c2 = st.columns([2, 1])
    c1.download_button("ดาวน์โหลด CSV รวมทุกครั้ง (ใช้กับหน้าเทียบผู้เชี่ยวชาญ)", rows_to_csv(rows),
                       "system_results.csv", "text/csv", type="primary")
    if c2.button("ล้างประวัติ"):
        st.session_state["history"] = []
        st.session_state.pop("last_result", None)
        st.rerun()
    st.caption("หมายเหตุ: Streamlit Community Cloud ไม่เก็บข้อมูลถาวร ประวัติจะหายเมื่อปิดแท็บหรือแอปรีสตาร์ต "
               "กรุณาดาวน์โหลด CSV/JSON เก็บไว้ทุกครั้ง")
