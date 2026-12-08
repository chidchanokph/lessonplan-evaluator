"""Page 2: view / edit the criteria and reference knowledge."""

import copy
import json

import pandas as pd
import streamlit as st

from lpe.kb import (LEVEL_KEYS, PHASE_TH, VALID_STATUSES, CriteriaError, load_criteria,
                    parse_criteria)
from lpe.ui import get_kb, kb_status_banner, page_header

page_header("เกณฑ์และฐานความรู้")
st.caption("ฐานความรู้ของระบบ RAG = เกณฑ์ 13 ตัวชี้วัด (kb/criteria.json) + ความรู้อ้างอิง "
           "(kb/references/*.md แบ่งเป็นชิ้นตามหัวข้อ ##)")

kb = get_kb()

tab_view, tab_refs, tab_edit, tab_upload = st.tabs(
    ["ตัวชี้วัด", "ความรู้อ้างอิง", "แก้ไขเกณฑ์", "อัปโหลดเกณฑ์"])

# ------------------------------------------------------------------- upload
with tab_upload:
    st.markdown("อัปโหลด `criteria.json` ฉบับใหม่เพื่อใช้ **เฉพาะในเซสชันนี้** "
                "(เช่น ฉบับปรับปรุงหลัง IOC) หากต้องการใช้ถาวร ให้แทนที่ไฟล์ `kb/criteria.json` "
                "ใน GitHub แล้วแอปบน Streamlit Cloud จะอัปเดตเอง")
    up = st.file_uploader("criteria.json", type=["json"])
    if up is not None:
        try:
            crit = parse_criteria(up.getvalue().decode("utf-8-sig"))
            st.success(f"ไฟล์ถูกต้องตาม schema: version {crit['version']}, status {crit['status']}")
            if st.button("ใช้เกณฑ์นี้ในเซสชัน", type="primary"):
                st.session_state["criteria_override"] = crit
                st.rerun()
        except (CriteriaError, UnicodeDecodeError) as exc:
            st.error(f"ไฟล์ไม่ถูกต้อง: {exc}")
    if st.session_state.get("criteria_override") is not None:
        if st.button("กลับไปใช้ไฟล์ใน repository (kb/criteria.json)"):
            st.session_state.pop("criteria_override")
            st.rerun()

if kb is None:
    st.stop()

with tab_view:
    kb_status_banner(kb)
    c = st.columns(4)
    c[0].metric("ฉบับ (version)", kb.version)
    c[1].metric("สถานะ", "ผ่าน IOC" if kb.is_validated else "ฉบับร่าง")
    c[2].metric("ชิ้นความรู้ทั้งหมด", len(kb.chunks))
    c[3].metric("KB hash", kb.hash)
    st.markdown("**ความหมายทั่วไปของระดับคะแนน**")
    st.dataframe(pd.DataFrame([{"ระดับ": k, "ความหมาย": v} for k, v in sorted(kb.criteria["scale"].items())]),
                 hide_index=True)
    st.dataframe(pd.DataFrame([{
        "id": i["id"], "ขั้น/องค์ประกอบ": PHASE_TH.get(i["phase"], i["phase"]),
        "ชื่อตัวชี้วัด": i["name_th"], "IOC": i.get("ioc")} for i in kb.indicators]),
        hide_index=True)
    for ind in kb.indicators:
        with st.expander(f"{ind['id']} · {ind['name_th']} ({ind['name_en']})"):
            st.write(ind["description_th"])
            for lv in LEVEL_KEYS:
                st.markdown(f"- **{lv}** — {ind['levels'][lv]}")
            if ind.get("evidence_hints_th"):
                st.caption("หลักฐานที่ควรมองหา: " + " · ".join(ind["evidence_hints_th"]))

with tab_refs:
    if not kb.references:
        st.info("ยังไม่มีไฟล์ใน `kb/references/` — ระบบจะใช้เฉพาะเกณฑ์ 13 ตัวชี้วัดเป็นฐานความรู้")
    for ch in kb.references:
        with st.expander(f"`{ch.id}` · {ch.title}  ({ch.source}, {len(ch.text):,} ตัวอักษร)"):
            st.markdown(ch.text)

# --------------------------------------------------------------------- edit
FLAT_COLS = ["id", "group", "phase", "name_th", "name_en", "description_th",
             "level_0", "level_1", "level_2", "level_3", "evidence_hints_th", "ioc"]


def flatten(criteria: dict) -> pd.DataFrame:
    rows = []
    for i in criteria["indicators"]:
        rows.append({**{k: i.get(k) for k in ("id", "group", "phase", "name_th", "name_en",
                                              "description_th", "ioc")},
                     **{f"level_{lv}": i["levels"][lv] for lv in LEVEL_KEYS},
                     "evidence_hints_th": " | ".join(i.get("evidence_hints_th") or [])})
    return pd.DataFrame(rows)[FLAT_COLS]


def unflatten(df: pd.DataFrame, base: dict, version: str, status: str) -> dict:
    new = copy.deepcopy(base)
    new["version"], new["status"] = version, status
    new["indicators"] = []
    for r in df.to_dict("records"):
        ioc = r.get("ioc")
        new["indicators"].append({
            "id": r["id"], "group": r["group"], "phase": r["phase"],
            "name_th": str(r["name_th"] or ""), "name_en": str(r["name_en"] or ""),
            "description_th": str(r["description_th"] or ""),
            "levels": {lv: str(r[f"level_{lv}"] or "") for lv in LEVEL_KEYS},
            "evidence_hints_th": [h.strip() for h in str(r["evidence_hints_th"] or "").split("|") if h.strip()],
            "ioc": None if ioc is None or pd.isna(ioc) else float(ioc),
        })
    return new


with tab_edit:
    st.session_state.setdefault("editor_nonce", 0)
    r1, r2 = st.columns([3, 1.3])
    r1.info("การแก้ไขในตารางนี้มีผลเฉพาะเซสชันของคุณเท่านั้น ไฟล์เกณฑ์ใน repository ไม่ถูกแก้ "
            "ถ้าลบหรือแก้ผิด กด **คืนค่าเกณฑ์ตั้งต้น** หรือโหลดหน้าใหม่ เกณฑ์ 13 ตัวชี้วัดจะกลับมาครบ")
    if r2.button("คืนค่าเกณฑ์ตั้งต้น", key="reset-criteria", width="stretch",
                 help="ล้างการแก้ไขทั้งหมด แล้วใช้ไฟล์ kb/criteria.json ใน repository"):
        st.session_state.pop("criteria_override", None)
        st.session_state["editor_nonce"] += 1
        st.rerun()
    st.markdown("แก้ไขคำอธิบายตัวชี้วัด/ระดับคะแนนได้ในตาราง (คั่นหลักฐานหลายข้อด้วย `|`) "
                "แล้วกด **ตรวจสอบและใช้ในเซสชัน** หรือดาวน์โหลดไฟล์ไปแทนที่ `kb/criteria.json` ใน GitHub")
    c1, c2 = st.columns(2)
    version = c1.text_input("version", value=kb.version)
    status = c2.selectbox("status", sorted(VALID_STATUSES), index=sorted(VALID_STATUSES).index(kb.status))
    edited = st.data_editor(flatten(kb.criteria), hide_index=True, num_rows="fixed",
                            disabled=["id", "group", "phase"], key=f"editor-{kb.hash}-{st.session_state['editor_nonce']}",
                            column_config={"ioc": st.column_config.NumberColumn(min_value=-1.0, max_value=1.0,
                                                                                 step=0.01)})
    new = unflatten(edited, kb.criteria, version, status)
    try:
        parse_criteria(new)
        ok = True
    except CriteriaError as exc:
        ok = False
        st.error(f"ยังไม่ถูกต้อง: {exc}")
    b1, b2 = st.columns(2)
    if b1.button("ตรวจสอบและใช้ในเซสชัน", type="primary", disabled=not ok):
        st.session_state["criteria_override"] = new
        st.rerun()
    b2.download_button("ดาวน์โหลด criteria.json", json.dumps(new, ensure_ascii=False, indent=2),
                       "criteria.json", "application/json", disabled=not ok)
    try:
        load_criteria()
    except CriteriaError:
        st.caption("หมายเหตุ: ยังไม่พบ/อ่านไม่ได้ `kb/criteria.json` ใน repository")
