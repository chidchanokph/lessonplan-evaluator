"""Page 4: compute IOC from expert ratings and write it back into criteria.json."""

import json

import pandas as pd
import streamlit as st

from lpe.ioc import GOOD_THRESHOLD, PASS_THRESHOLD, RATING_COLUMNS, apply_ioc, compute_ioc
from lpe.kb import EXPECTED_IDS
from lpe.ui import get_kb, page_header

page_header("คำนวณ IOC")
st.caption("ดัชนีความสอดคล้องระหว่างตัวชี้วัดกับวัตถุประสงค์ (Index of Item-Objective Congruence): "
           "ผู้เชี่ยวชาญให้ +1 (สอดคล้อง), 0 (ไม่แน่ใจ), −1 (ไม่สอดคล้อง) ต่อตัวชี้วัด; "
           "IOC = ค่าเฉลี่ย")
st.markdown(f"- IOC ≥ {GOOD_THRESHOLD:.2f} → **ดี**  \n- {PASS_THRESHOLD:.2f} ≤ IOC < {GOOD_THRESHOLD:.2f} → **ผ่าน**  \n"
            f"- IOC < {PASS_THRESHOLD:.2f} → **ต้องปรับปรุงหรือตัดออก**")

template = pd.DataFrame([(iid, f"E{k}", "") for k in (1, 2, 3) for iid in EXPECTED_IDS],
                        columns=RATING_COLUMNS)
st.download_button("ดาวน์โหลดแม่แบบ CSV (3 ผู้เชี่ยวชาญ)", template.to_csv(index=False),
                   "ioc_ratings_template.csv", "text/csv")

up = st.file_uploader(f"ไฟล์คะแนน IOC (คอลัมน์ {', '.join(RATING_COLUMNS)})", type=["csv"])
if up is None:
    st.stop()

try:
    table = compute_ioc(pd.read_csv(up, encoding="utf-8-sig", dtype=str))
except ValueError as exc:
    st.error(str(exc))
    st.stop()

unknown = sorted(set(table["indicator_id"]) - set(EXPECTED_IDS))
missing = [i for i in EXPECTED_IDS if i not in set(table["indicator_id"])]
if unknown:
    st.warning(f"พบ indicator_id ที่ไม่รู้จัก: {unknown}")
if missing:
    st.warning(f"ยังไม่มีคะแนนของตัวชี้วัด: {missing}")

c = st.columns(3)
c[0].metric("ผู้เชี่ยวชาญ (สูงสุดต่อข้อ)", int(table["n_experts"].max()))
c[1].metric("ผ่าน", f"{int(table['passed'].sum())} / {len(table)}")
c[2].metric("ต้องปรับปรุง", int((~table["passed"]).sum()))
st.dataframe(table.rename(columns={"indicator_id": "ตัวชี้วัด", "ioc": "IOC", "n_experts": "จำนวนผู้เชี่ยวชาญ",
                                   "passed": "ผ่านเกณฑ์", "result": "ผล"}),
             hide_index=True, column_config={
                 "IOC": st.column_config.ProgressColumn(min_value=-1, max_value=1, format="%.2f"),
                 "ผ่านเกณฑ์": st.column_config.CheckboxColumn()})

kb = get_kb(show_error=False)
if kb is None:
    st.info("ไม่สามารถเขียนค่า IOC กลับได้เพราะยังโหลด criteria.json ไม่ได้")
    st.stop()

updated = apply_ioc(kb.criteria, table)
st.subheader("บันทึกค่า IOC ลงในเกณฑ์")
if updated["status"] == "ioc_validated":
    st.success("ทุกตัวชี้วัดผ่านเกณฑ์ → status จะเป็น `ioc_validated`")
else:
    st.warning("ยังมีตัวชี้วัดที่ไม่ผ่านหรือไม่มีคะแนน → status คงเป็น `draft_pending_ioc` "
               "(ปรับปรุงตัวชี้วัดแล้วให้ผู้เชี่ยวชาญประเมินรอบใหม่)")
b1, b2 = st.columns(2)
b1.download_button("ดาวน์โหลด criteria.json ที่มีค่า IOC", json.dumps(updated, ensure_ascii=False, indent=2),
                   "criteria.json", "application/json", type="primary")
if b2.button("ใช้เกณฑ์นี้ในเซสชัน"):
    st.session_state["criteria_override"] = updated
    st.success("ใช้เกณฑ์ที่มีค่า IOC ในเซสชันนี้แล้ว")
st.caption("เพื่อใช้ถาวร: นำไฟล์ที่ดาวน์โหลดไปแทนที่ `kb/criteria.json` ใน GitHub แล้ว commit "
           "แอปบน Streamlit Cloud จะอัปเดตและสร้างเวกเตอร์ใหม่ให้อัตโนมัติ")
