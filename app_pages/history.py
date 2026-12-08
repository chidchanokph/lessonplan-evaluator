"""Page: evaluation history — this session's runs plus history files uploaded again later."""

import pandas as pd
import streamlit as st

from lpe.evaluate import rows_to_csv
from lpe.history import HistoryError, merge, parse_history, to_history_json
from lpe.ui import (FORMAT_LABELS, STRUCTURE_LABELS, get_kb, page_header, render_result,
                    thai_datetime, thai_stamp)

page_header("ประวัติการประเมิน",
            "ดูผลการประเมินย้อนหลังจากไฟล์ประวัติที่ดาวน์โหลดเก็บไว้ รวมกับผลที่ประเมินในเซสชันนี้")

st.session_state.setdefault("history", [])
st.session_state.setdefault("history_loaded", [])

# ------------------------------------------------------------- load old files
with st.container(border=True):
    st.markdown("**เปิดไฟล์ประวัติที่เก็บไว้**")
    st.caption("เลือกไฟล์ประวัติ (lpe_history_….json) หรือไฟล์ JSON ผลการประเมินรายครั้ง "
               "เลือกพร้อมกันหลายไฟล์ได้ รายการที่ซ้ำกันจะนับเพียงครั้งเดียว")
    ups = st.file_uploader("ไฟล์ประวัติ", type=["json"], accept_multiple_files=True,
                           label_visibility="collapsed", key="hist-upload")
    if ups:
        loaded, problems = [], []
        for up in ups:
            try:
                loaded += parse_history(up.getvalue())
            except HistoryError as exc:
                problems.append(f"{up.name}: {exc}")
        st.session_state["history_loaded"] = merge(loaded)
        for p in problems:
            st.error(p)

all_results = merge(st.session_state["history"], st.session_state["history_loaded"])
session_keys = {r.key for r in st.session_state["history"]}

if not all_results:
    st.info("ยังไม่มีประวัติ ประเมินแผนการสอนที่หน้า **ประเมินแผนการสอน** "
            "หรือเปิดไฟล์ประวัติที่เคยดาวน์โหลดไว้ด้านบน")
    st.page_link("app_pages/evaluate.py", label="ไปหน้าประเมินแผนการสอน", icon=":material/fact_check:")
    st.stop()

# ------------------------------------------------------------------ filters
st.subheader(f"รายการทั้งหมด {len(all_results)} ครั้ง")
plans = sorted({r.plan_id for r in all_results})
f1, f2, f3 = st.columns(3)
pick_plans = f1.multiselect("รหัสแผน", plans, placeholder="ทุกแผน")
pick_modes = f2.multiselect("โหมด", ["rag", "zeroshot"], placeholder="ทุกโหมด",
                            format_func={"rag": "RAG", "zeroshot": "Zero-shot"}.get)
pick_src = f3.selectbox("ที่มา", ["ทั้งหมด", "ประเมินในเซสชันนี้", "จากไฟล์ที่เปิด"])

shown = [r for r in all_results
         if (not pick_plans or r.plan_id in pick_plans)
         and (not pick_modes or r.mode in pick_modes)
         and (pick_src == "ทั้งหมด"
              or (pick_src == "ประเมินในเซสชันนี้") == (r.key in session_keys))]

table = pd.DataFrame([{
    "วันเวลา": thai_datetime(r.timestamp),
    "รหัสแผน": r.plan_id,
    "รูปแบบ": FORMAT_LABELS.get(r.condition_format, r.condition_format).split(" (")[0],
    "โครงสร้าง": STRUCTURE_LABELS.get(r.condition_structure, r.condition_structure).split(" (")[0],
    "โหมด": "RAG" if r.mode == "rag" else "Zero-shot",
    "คะแนนรวม": r.total, "5E": r.total_5e, "TPACK": r.total_tpack,
    "เกณฑ์": r.kb_version, "โมเดล": r.gen_model,
} for r in shown])
event = st.dataframe(table, hide_index=True, on_select="rerun", selection_mode="single-row",
                     key="hist-table", column_config={
                         "คะแนนรวม": st.column_config.ProgressColumn(min_value=0, max_value=39, format="%d"),
                     })
st.caption("คลิกแถวเพื่อดูรายละเอียดของการประเมินครั้งนั้น")

# -------------------------------------------------------------- save / export
c1, c2, c3 = st.columns([1.4, 1.2, 0.8])
c1.download_button(f"ดาวน์โหลดไฟล์ประวัติ ({len(all_results)} รายการ)", to_history_json(all_results),
                   f"lpe_history_{thai_stamp()}.json", "application/json", type="primary",
                   key="hist-dl", help="เก็บไฟล์นี้ไว้ แล้วเปิดที่หน้านี้อีกครั้งเมื่อต้องการดูย้อนหลัง")
c2.download_button("ดาวน์โหลด CSV คะแนน (หน้าเทียบผู้เชี่ยวชาญ)",
                   rows_to_csv([row for r in shown for row in r.to_rows()]),
                   "system_results.csv", "text/csv", key="hist-csv")
if c3.button("ล้างประวัติในเซสชัน", key="hist-clear"):
    st.session_state["history"] = []
    st.session_state["history_loaded"] = []
    st.session_state.pop("last_result", None)
    st.rerun()
st.caption("ระบบออนไลน์ไม่เก็บข้อมูลถาวร ประวัติจะหายเมื่อปิดแท็บหรือแอปรีสตาร์ต "
           "ไฟล์ประวัติที่ดาวน์โหลดไว้คือสำเนาถาวรของคุณ")

# ------------------------------------------------------------------- detail
rows = event.selection.rows if event and event.selection else []
if rows:
    res = shown[rows[0]]
    kb = get_kb(show_error=False)
    if kb is not None:
        st.divider()
        render_result(res, kb, key=f"hist-{rows[0]}",
                      heading=f"{res.plan_id} · {thai_datetime(res.timestamp)}")
