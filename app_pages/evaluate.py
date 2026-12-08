"""Page 1: evaluate a lesson plan (paste / upload / sample) and keep a session history."""

import streamlit as st

from lpe.docs_io import SUPPORTED, read_plan
from lpe.evaluate import EvaluationResult, evaluate_plan
from lpe.history import merge, to_history_json
from lpe.llm import LLMError
from lpe.rag import suggest_conditions
from lpe.ui import (FORMAT_LABELS, MODE_LABELS, STRUCTURE_LABELS, get_index, get_kb, get_llm,
                    guess_condition_from_name, kb_status_banner, list_samples, missing_key_help,
                    page_header, render_result, thai_stamp)

page_header("ประเมินแผนการสอน",
            "ประเมินแผนการจัดการเรียนรู้วิชาการเขียนโปรแกรมตาม 13 ตัวชี้วัด "
            "(5E 10 ตัวชี้วัด และ TPACK 3 ตัวชี้วัด) ระดับคะแนน 0–3 คะแนนเต็ม 39")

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
            st.error(f"{exc}\n\nตรวจสอบคีย์/ชื่อโมเดลที่หน้า **ตั้งค่าและการเชื่อมต่อ** "
                     "หรือรอสักครู่หากโควตาเต็ม (HTTP 429)")
        except Exception as exc:  # noqa: BLE001
            status.update(label="เกิดข้อผิดพลาด", state="error")
            st.exception(exc)


# ---------------------------------------------------------------- 3. results
if st.session_state.get("last_result") is not None:
    render_result(st.session_state["last_result"], kb, key="last",
                  heading=f"3. ผลการประเมิน: {st.session_state['last_result'].plan_id}")

# ---------------------------------------------------------------- 4. history
history: list[EvaluationResult] = st.session_state["history"]
if history:
    st.subheader("4. บันทึกประวัติ")
    st.markdown(
        f"เซสชันนี้ประเมินไปแล้ว **{len(history)} ครั้ง** ระบบออนไลน์ไม่เก็บข้อมูลถาวร "
        "จึงควรดาวน์โหลด **ไฟล์ประวัติ** เก็บไว้หลังประเมินทุกครั้ง "
        "แล้วอัปโหลดไฟล์นั้นที่หน้า **ประวัติการประเมิน** เมื่อต้องการดูย้อนหลัง")
    merged = merge(history, st.session_state.get("history_loaded", []))
    c1, c2 = st.columns([2, 1])
    c1.download_button(f"ดาวน์โหลดไฟล์ประวัติ ({len(merged)} รายการ)", to_history_json(merged),
                       f"lpe_history_{thai_stamp()}.json", "application/json", type="primary",
                       key="hist-dl-eval")
    c2.page_link("app_pages/history.py", label="ไปหน้าประวัติการประเมิน", icon=":material/history:")
