"""Page 3: compare system scores with human expert scores (RMSE, MAE, Pearson r, ...)."""

import altair as alt
import pandas as pd
import streamlit as st

from lpe.evaluate import rows_to_csv
from lpe.stats import EXPERT_COLUMNS, SYSTEM_COLUMNS, compare, condition_effect, inter_rater
from lpe.ui import page_header

page_header("เทียบกับผู้เชี่ยวชาญ")
st.caption("คำนวณความสอดคล้องระหว่างคะแนนของระบบกับคะแนนเฉลี่ยของผู้เชี่ยวชาญ "
           "ต่อแผน × ตัวชี้วัด: RMSE, MAE, สหสัมพันธ์เพียร์สัน (r), ร้อยละความตรงกัน")

with st.expander("รูปแบบไฟล์ที่ต้องใช้"):
    st.markdown(f"- **ผลของระบบ** (ดาวน์โหลดจากหน้าประเมิน): `{','.join(SYSTEM_COLUMNS)}`\n"
                f"- **คะแนนผู้เชี่ยวชาญ** (หนึ่งแถวต่อผู้เชี่ยวชาญ × แผน × ตัวชี้วัด): `{','.join(EXPERT_COLUMNS)}`\n"
                "- `plan_id` และ `indicator_id` ต้องตรงกันทั้งสองไฟล์; เงื่อนไข 2×2 ใช้ค่าจากไฟล์ผู้เชี่ยวชาญ\n"
                "- คะแนนอ้างอิงของแต่ละแผน × ตัวชี้วัด = ค่าเฉลี่ยของผู้เชี่ยวชาญ; "
                "ความตรงกันแบบพอดี = คะแนนระบบเท่ากับค่าเฉลี่ยผู้เชี่ยวชาญที่ปัดเศษ (0.5 ปัดขึ้น), "
                "แบบใกล้เคียง = ต่างกันไม่เกิน 1 คะแนน\n"
                "- ถ้าแผนเดียวกันถูกประเมินซ้ำ (โหมดและโมเดลเดียวกัน) จะใช้ผลครั้งล่าสุด")

c1, c2 = st.columns(2)
history = st.session_state.get("history", [])
use_history = c1.checkbox(f"ใช้ผลจากประวัติในเซสชันนี้ ({len(history)} ครั้ง)", value=False,
                          disabled=not history)
sys_file = None if use_history else c1.file_uploader("ผลของระบบ (system_results.csv)", type=["csv"])
exp_file = c2.file_uploader("คะแนนผู้เชี่ยวชาญ (expert_scores.csv)", type=["csv"])

system_df = None
if use_history:
    system_df = pd.DataFrame([row for h in history for row in h.to_rows()])
elif sys_file is not None:
    system_df = pd.read_csv(sys_file, encoding="utf-8-sig")
expert_df = pd.read_csv(exp_file, encoding="utf-8-sig") if exp_file is not None else None

if expert_df is None or system_df is None:
    st.info("อัปโหลดไฟล์ทั้งสองเพื่อเริ่มคำนวณ")
    st.stop()

try:
    out = compare(system_df, expert_df)
except ValueError as exc:
    st.error(str(exc))
    st.stop()

merged = out["merged"]
if merged.empty:
    st.warning("ไม่พบคู่ข้อมูลที่ตรงกัน — ตรวจสอบว่า plan_id และ indicator_id ตรงกันทั้งสองไฟล์")
    st.stop()

fmt = {c: "{:.3f}" for c in ["RMSE", "MAE", "pearson_r", "p_value", "exact_agreement",
                             "adjacent_agreement", "bias", "mean_system", "mean_expert"]}

st.subheader("ภาพรวม (แยกตามโหมด/โมเดล)")
st.dataframe(out["overall"].style.format(fmt, na_rep="–"), hide_index=True)
st.caption("RMSE/MAE ยิ่งต่ำยิ่งดี · r ยิ่งใกล้ 1 ยิ่งดี · bias > 0 หมายถึงระบบให้คะแนนสูงกว่าผู้เชี่ยวชาญ "
           "· r และ p จะว่าง (–) เมื่อข้อมูลน้อยกว่า 3 คู่หรือคะแนนไม่แปรผัน")

modes = sorted(merged["mode"].unique())
mode = st.radio("เลือกโหมดสำหรับกราฟและการทดสอบ", modes, horizontal=True) if len(modes) > 1 else modes[0]
sub = merged[merged["mode"] == mode]

left, right = st.columns(2)
with left:
    st.markdown("**คะแนนระบบ เทียบ คะแนนเฉลี่ยผู้เชี่ยวชาญ**")
    pts = sub.groupby(["expert_mean", "system", "condition"], as_index=False).size()
    scatter = alt.Chart(pts).mark_circle(opacity=0.7).encode(
        x=alt.X("expert_mean:Q", title="ผู้เชี่ยวชาญ (เฉลี่ย)", scale=alt.Scale(domain=[0, 3])),
        y=alt.Y("system:Q", title="ระบบ", scale=alt.Scale(domain=[0, 3])),
        size=alt.Size("size:Q", title="จำนวน"), color=alt.Color("condition:N", title="เงื่อนไข"),
        tooltip=["condition", "expert_mean", "system", "size"])
    diag = alt.Chart(pd.DataFrame({"x": [0, 3], "y": [0, 3]})).mark_line(
        strokeDash=[4, 4], color="gray").encode(x="x", y="y")
    st.altair_chart(diag + scatter, width="stretch")
with right:
    st.markdown("**ความคลาดเคลื่อนแยกตามเงื่อนไข 2×2**")
    bc = out["by_condition"]
    bc = bc[bc["mode"] == mode].melt(id_vars=["condition"], value_vars=["RMSE", "MAE"],
                                     var_name="ตัวชี้วัดสถิติ", value_name="ค่า")
    bars = alt.Chart(bc).mark_bar().encode(
        x=alt.X("condition:N", title=None), y=alt.Y("ค่า:Q"),
        xOffset="ตัวชี้วัดสถิติ:N", color=alt.Color("ตัวชี้วัดสถิติ:N", title=None),
        tooltip=["condition", "ตัวชี้วัดสถิติ", alt.Tooltip("ค่า:Q", format=".3f")])
    st.altair_chart(bars, width="stretch")

st.subheader("แยกตามเงื่อนไข 2×2")
st.dataframe(out["by_condition"].style.format(fmt, na_rep="–"), hide_index=True)
st.subheader("แยกตามตัวชี้วัด")
st.dataframe(out["by_indicator"].style.format(fmt, na_rep="–"), hide_index=True)

st.subheader("ความคลาดเคลื่อนต่างกันระหว่าง 4 เงื่อนไขหรือไม่")
level = st.radio("หน่วยการวิเคราะห์", ["indicator", "plan"], horizontal=True,
                 format_func={"indicator": "แผน × ตัวชี้วัด (n มากกว่า แต่ข้อมูลในแผนเดียวกันไม่อิสระต่อกัน)",
                              "plan": "ค่าเฉลี่ยต่อแผน (อิสระต่อกัน แต่ n น้อย)"}.get)
eff = condition_effect(sub, level=level)
k1, k2 = st.columns(2)
with k1:
    st.markdown("**Kruskal–Wallis** (ไม่ต้องสมมติการแจกแจงปกติ) บน |error|")
    if eff["kruskal"]:
        kw = eff["kruskal"]
        st.write(f"H = {kw['H']:.3f}, p = {kw['p_value']:.4f}, กลุ่ม = {kw['k_groups']}, n = {kw['n']}")
    else:
        st.caption("คำนวณไม่ได้ (ต้องมีอย่างน้อย 2 เงื่อนไขและค่าที่แปรผัน)")
with k2:
    st.markdown("**Two-way ANOVA** รูปแบบ × โครงสร้าง (Type II SS) บน |error|")
    if eff["anova"] is not None:
        st.dataframe(eff["anova"].style.format({"SS": "{:.3f}", "F": "{:.3f}", "p_value": "{:.4f}"},
                                               na_rep="–"), hide_index=True)
    else:
        st.caption("คำนวณไม่ได้ (ต้องมีครบทั้ง 2 ระดับในแต่ละมิติและมีข้อมูลซ้ำในเซลล์)")
st.caption("รายงานทั้งสองวิธีเพื่อความโปร่งใส: ANOVA ทดสอบผลหลักและปฏิสัมพันธ์ของสองมิติ "
           "ส่วน Kruskal–Wallis เทียบ 4 เงื่อนไขโดยไม่สมมติความปกติ (เหมาะกับคะแนนแบบลำดับและ n น้อย)")

st.subheader("ความสอดคล้องระหว่างผู้เชี่ยวชาญ")
ir = inter_rater(expert_df)
if ir["n_experts"] < 2:
    st.caption("ต้องมีผู้เชี่ยวชาญอย่างน้อย 2 คน")
else:
    i1, i2, i3 = st.columns(3)
    i1.metric("ICC(2,1)", "–" if pd.isna(ir["ICC(2,1)"]) else f"{ir['ICC(2,1)']:.3f}")
    i2.metric("ICC(2,k)", "–" if pd.isna(ir["ICC(2,k)"]) else f"{ir['ICC(2,k)']:.3f}")
    i3.metric("r เฉลี่ยรายคู่", "–" if pd.isna(ir["mean_pairwise_r"]) else f"{ir['mean_pairwise_r']:.3f}")
    st.dataframe(ir["pairwise"].style.format({"pearson_r": "{:.3f}", "exact_agreement": "{:.3f}"},
                                             na_rep="–"), hide_index=True)
    st.caption(f"ICC แบบ two-way random, absolute agreement (Shrout & Fleiss) จาก {ir['n_items_complete']} "
               "รายการที่ผู้เชี่ยวชาญให้คะแนนครบทุกคน")

st.subheader("ดาวน์โหลด")
d1, d2, d3 = st.columns(3)
d1.download_button("ข้อมูลจับคู่ (merged.csv)", merged.to_csv(index=False), "merged.csv", "text/csv")
d2.download_button("สถิติแยกเงื่อนไข", out["by_condition"].to_csv(index=False), "metrics_by_condition.csv",
                   "text/csv")
d3.download_button("สถิติแยกตัวชี้วัด", out["by_indicator"].to_csv(index=False), "metrics_by_indicator.csv",
                   "text/csv")
if use_history:
    st.download_button("ผลของระบบจากประวัติ (system_results.csv)",
                       rows_to_csv([r for h in history for r in h.to_rows()]), "system_results.csv", "text/csv")
