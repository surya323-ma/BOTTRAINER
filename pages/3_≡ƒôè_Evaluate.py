"""
BotTrainer — Page 3: Evaluate
Detailed model evaluation: metrics, confusion matrix, CV, per-intent breakdown.
"""

import sys
import pandas as pd
import streamlit as st
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from utils.charts import (
    confusion_matrix_chart, per_intent_metrics_chart,
    radar_chart, cv_scores_chart, confidence_distribution_chart
)

st.set_page_config(page_title="Evaluate", page_icon="📊", layout="wide")
st.markdown("""
<style>
.main { background-color: #0E1117; }
section[data-testid="stSidebar"] { background-color: #0A0F1A; border-right: 1px solid #1E2A3A; }
div[data-testid="metric-container"] {
    background: #131C2E; border: 1px solid #1E2A3A; border-radius: 10px; padding: 16px !important;
}
h1, h2 { color: #00B4D8 !important; }
</style>
""", unsafe_allow_html=True)

st.title("📊 Model Evaluation")
st.markdown("Comprehensive performance metrics for your NLU classifier.")
st.markdown("---")

if "train_result" not in st.session_state or st.session_state.train_result is None:
    st.warning("⚠️ No trained model found. Go to **⚡ Train Model** first.")
    st.stop()

res = st.session_state.train_result
report = res["report"]
classes = res["classes"]

# ─── Top Metrics ──────────────────────────────────────────────────────────────
st.markdown("#### 🎯 Overall Metrics")

macro = report.get("macro avg", {})
weighted = report.get("weighted avg", {})

m1, m2, m3, m4, m5, m6 = st.columns(6)
m1.metric("Accuracy",         f"{res['accuracy']*100:.2f}%")
m2.metric("Macro Precision",  f"{macro.get('precision', 0)*100:.2f}%")
m3.metric("Macro Recall",     f"{macro.get('recall', 0)*100:.2f}%")
m4.metric("Macro F1",         f"{macro.get('f1-score', 0)*100:.2f}%")
m5.metric("CV Mean",          f"{res['cv_mean']*100:.2f}%")
m6.metric("CV Std",           f"±{res['cv_std']*100:.2f}%")

st.markdown("---")

# ─── Confusion Matrix + Radar ─────────────────────────────────────────────────
col1, col2 = st.columns([3, 2])

with col1:
    st.markdown("#### 🔲 Confusion Matrix")
    cm_fig = confusion_matrix_chart(res["confusion_matrix"], classes)
    st.plotly_chart(cm_fig, use_container_width=True)

with col2:
    st.markdown("#### 🕸️ F1 Score Radar")
    radar_fig = radar_chart(report, classes)
    st.plotly_chart(radar_fig, use_container_width=True)

st.markdown("---")

# ─── Per-Intent Bar Chart ─────────────────────────────────────────────────────
st.markdown("#### 📐 Per-Intent Metrics")
bar_fig = per_intent_metrics_chart(report, classes)
st.plotly_chart(bar_fig, use_container_width=True)

# ─── Per-Intent Table ─────────────────────────────────────────────────────────
rows = []
for cls in classes:
    if cls in report:
        p  = report[cls]["precision"]
        r  = report[cls]["recall"]
        f1 = report[cls]["f1-score"]
        sup = int(report[cls]["support"])
        status = "✅ Good" if f1 >= 0.8 else "⚠️ Fair" if f1 >= 0.5 else "❌ Poor"
        rows.append({"Intent": cls, "Precision": round(p,4), "Recall": round(r,4),
                     "F1 Score": round(f1,4), "Support": sup, "Status": status})
st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

st.markdown("---")

# ─── Cross-Validation ─────────────────────────────────────────────────────────
col_cv, col_conf = st.columns(2)

with col_cv:
    st.markdown("#### 🔁 5-Fold Cross-Validation")
    cv_fig = cv_scores_chart(res["cv_scores"])
    st.plotly_chart(cv_fig, use_container_width=True)
    st.markdown(f"""
    | Fold | Score |
    |------|-------|
    """ + "\n".join([f"| Fold {i+1} | `{s:.4f}` |" for i, s in enumerate(res["cv_scores"])]) + f"""
    | **Mean** | **`{res['cv_mean']:.4f}`** |
    | **Std**  | **`{res['cv_std']:.4f}`** |
    """)

with col_conf:
    st.markdown("#### 📈 Confidence Distribution")
    preds_df = res["predictions_df"]
    if preds_df["confidence"].notna().any():
        conf_fig = confidence_distribution_chart(preds_df)
        st.plotly_chart(conf_fig, use_container_width=True)
        correct_conf = preds_df[preds_df["correct"]]["confidence"].mean()
        wrong_conf   = preds_df[~preds_df["correct"]]["confidence"].mean()
        st.metric("Avg Confidence (Correct)", f"{correct_conf*100:.1f}%" if not pd.isna(correct_conf) else "N/A")
        st.metric("Avg Confidence (Wrong)",   f"{wrong_conf*100:.1f}%"   if not pd.isna(wrong_conf)   else "N/A")
    else:
        st.info("Confidence scores not available for this algorithm.")

st.markdown("---")

# ─── Prediction Breakdown ─────────────────────────────────────────────────────
st.markdown("#### 🔍 Test Set Predictions")

preds_df = res["predictions_df"].copy()
preds_df["✓"] = preds_df["correct"].map({True: "✅", False: "❌"})
if preds_df["confidence"].notna().any():
    preds_df["Confidence"] = preds_df["confidence"].apply(lambda x: f"{x*100:.1f}%" if pd.notna(x) else "—")

col_filter1, col_filter2 = st.columns(2)
with col_filter1:
    show_filter = st.selectbox("Show", ["All", "Correct Only", "Incorrect Only"])
with col_filter2:
    intent_filter = st.selectbox("Filter Intent", ["All"] + sorted(classes))

display_df = preds_df.copy()
if show_filter == "Correct Only":
    display_df = display_df[display_df["correct"]]
elif show_filter == "Incorrect Only":
    display_df = display_df[~display_df["correct"]]
if intent_filter != "All":
    display_df = display_df[display_df["actual"] == intent_filter]

cols_show = ["✓", "text", "actual", "predicted"]
if "Confidence" in display_df.columns:
    cols_show.append("Confidence")

st.dataframe(display_df[cols_show].reset_index(drop=True),
             use_container_width=True, height=320, hide_index=True)

total = len(preds_df)
correct = preds_df["correct"].sum()
st.caption(f"Showing {len(display_df)} of {total} predictions | {correct}/{total} correct")

# ─── Export Report ────────────────────────────────────────────────────────────
st.markdown("---")
report_df = pd.DataFrame(rows)
csv = report_df.to_csv(index=False)
st.download_button("⬇️ Download Metrics Report (CSV)", data=csv,
                   file_name="nlu_evaluation_report.csv", mime="text/csv")
