"""Streamlit entry point: ระบบตัวแทนปัญญาประดิษฐ์เชิงความรู้สำหรับประเมินแผนการสอนวิชาการเขียนโปรแกรม.

Run locally:  streamlit run app.py
"""

import streamlit as st

st.set_page_config(page_title="ประเมินแผนการสอนการเขียนโปรแกรม (RAG)", layout="wide",
                   page_icon=":material/school:")

pages = [
    st.Page("app_pages/evaluate.py", title="ประเมินแผนการสอน", icon=":material/fact_check:", default=True),
    st.Page("app_pages/knowledge.py", title="เกณฑ์และฐานความรู้", icon=":material/menu_book:"),
    st.Page("app_pages/compare.py", title="เทียบกับผู้เชี่ยวชาญ", icon=":material/compare_arrows:"),
    st.Page("app_pages/ioc.py", title="คำนวณ IOC", icon=":material/rule:"),
    st.Page("app_pages/settings.py", title="ตั้งค่า/ตรวจสอบการเชื่อมต่อ", icon=":material/settings:"),
]

with st.sidebar:
    st.caption("ต้นแบบงานวิจัย: ตัวแทน AI เชิงความรู้ประเมินแผนการสอนวิชาการเขียนโปรแกรม "
               "ด้วย Retrieval-Augmented Generation (Google Gemini)")

st.navigation(pages).run()
