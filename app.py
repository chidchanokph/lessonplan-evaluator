"""Streamlit entry point: ระบบตัวแทนปัญญาประดิษฐ์เชิงความรู้สำหรับประเมินแผนการสอนวิชาการเขียนโปรแกรม.

Run locally:  streamlit run app.py
"""

import streamlit as st

from lpe.ui import LOGO, SEAL, apply_brand

st.set_page_config(page_title="ประเมินแผนการสอนการเขียนโปรแกรม (RAG)", layout="wide",
                   page_icon=str(SEAL))
apply_brand()
st.logo(str(LOGO), size="large", icon_image=str(SEAL))

pages = [
    st.Page("app_pages/evaluate.py", title="ประเมินแผนการสอน", icon=":material/fact_check:", default=True),
    st.Page("app_pages/history.py", title="ประวัติการประเมิน", icon=":material/history:"),
    st.Page("app_pages/knowledge.py", title="เกณฑ์และฐานความรู้", icon=":material/menu_book:"),
    st.Page("app_pages/compare.py", title="เทียบกับผู้เชี่ยวชาญ", icon=":material/compare_arrows:"),
    st.Page("app_pages/ioc.py", title="คำนวณ IOC", icon=":material/rule:"),
    st.Page("app_pages/settings.py", title="ตั้งค่าและการเชื่อมต่อ", icon=":material/settings:"),
]

with st.sidebar:
    st.caption("ต้นแบบงานวิจัย: ตัวแทนปัญญาประดิษฐ์เชิงความรู้สำหรับประเมินแผนการสอน"
               "วิชาการเขียนโปรแกรม ด้วยการสืบค้นเสริม (RAG) และ Google Gemini")

st.navigation(pages).run()
