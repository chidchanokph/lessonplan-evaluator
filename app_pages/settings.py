"""Page 5: settings and connection check (the API key itself is never shown)."""

import pandas as pd
import streamlit as st

from lpe import __version__
from lpe.llm import configured_models, has_api_key, list_models
from lpe.rag import CACHE_DIR
from lpe.ui import get_kb, missing_key_help, page_header

page_header("ตั้งค่าและการเชื่อมต่อ")

cfg = configured_models()
st.subheader("โมเดลที่ใช้")
st.dataframe(pd.DataFrame([
    {"ค่า": "GEN_MODEL", "ใช้งาน": cfg["GEN_MODEL"], "หน้าที่": "ประเมินและให้คะแนน (JSON)"},
    {"ค่า": "EMBED_MODEL", "ใช้งาน": cfg["EMBED_MODEL"], "หน้าที่": "สร้างเวกเตอร์สำหรับการสืบค้น"},
    {"ค่า": "TEMPERATURE", "ใช้งาน": str(cfg["TEMPERATURE"]), "หน้าที่": "ความสุ่มของคำตอบ (0 = คงที่ที่สุด)"},
]), hide_index=True)
st.caption("เปลี่ยนค่าได้ใน Secrets เช่น `GEN_MODEL = \"gemini-2.5-flash\"` (ไม่ต้องแก้โค้ด)")

st.subheader("คีย์ API")
if has_api_key():
    st.success("พบ GEMINI_API_KEY แล้ว (ระบบไม่แสดงค่าคีย์เพื่อความปลอดภัย)")
    if st.button("ทดสอบการเชื่อมต่อ: แสดงรายชื่อโมเดล"):
        try:
            with st.spinner("กำลังเชื่อมต่อ Gemini ..."):
                models = pd.DataFrame(list_models())
            names = set(models["name"]) if len(models) else set()
            for key in ("GEN_MODEL", "EMBED_MODEL"):
                if cfg[key] in names:
                    st.success(f"{key} = `{cfg[key]}` พร้อมใช้งาน")
                else:
                    st.warning(f"ไม่พบ {key} = `{cfg[key]}` ในรายชื่อ — ตรวจสอบชื่อโมเดลใน Secrets")
            st.dataframe(models, hide_index=True)
        except Exception as exc:  # noqa: BLE001
            st.error(f"เชื่อมต่อไม่สำเร็จ: {type(exc).__name__}: {exc}")
else:
    missing_key_help()

st.subheader("โควตาการใช้งาน Gemini")
st.markdown(
    "คีย์ของ Gemini ไม่ได้มียอดเงินหรือ token ที่ใช้แล้วหมดไป แต่มี **ขีดจำกัดอัตราการเรียกใช้** "
    "ต่อนาทีและต่อวัน (นับต่อโปรเจกต์ ไม่ใช่ต่อคีย์) โควตารายวันเริ่มใหม่ทุกเที่ยงคืนเวลาแปซิฟิก "
    "(ประมาณ 14:00–15:00 น. เวลาไทย) ถ้าใช้เกิน ระบบจะแจ้งข้อผิดพลาด 429 ให้รอแล้วลองใหม่\n\n"
    "**การประเมิน 1 แผนใช้** การเรียกโมเดลให้คะแนน 6 ครั้ง (5 ขั้นของ 5E + TPACK) "
    "บวกการสร้างเวกเตอร์ของแผนในโหมด RAG (เวกเตอร์ของฐานความรู้สร้างครั้งเดียวแล้วเก็บแคช)")
st.link_button("ดูโควตาและการใช้งานจริงใน Google AI Studio",
               "https://aistudio.google.com/rate-limit?timeRange=last-28-days")

st.subheader("แคชเวกเตอร์ของฐานความรู้")
files = sorted(CACHE_DIR.glob("*.npz")) if CACHE_DIR.exists() else []
st.write(f"{len(files)} ไฟล์ใน `.cache/` (สร้างใหม่อัตโนมัติเมื่อเกณฑ์/ความรู้อ้างอิงหรือโมเดล embedding เปลี่ยน)")
if files and st.button("ล้างแคช"):
    for f in files:
        f.unlink(missing_ok=True)
    st.cache_resource.clear()
    st.rerun()

kb = get_kb(show_error=False)
st.subheader("เวอร์ชัน")
st.write(f"lpe {__version__} · เกณฑ์ "
         + (f"{kb.version} ({kb.status}) · KB hash `{kb.hash}`" if kb else "โหลดไม่ได้"))
