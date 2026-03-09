"""
BotTrainer — Page 5: Compare Algorithms
Benchmark all 5 algorithms on the same dataset side-by-side.
"""

import sys
import pandas as pd
import streamlit as st
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from utils.nlu_engine import compare_algorithms
from utils.charts import algorithm_comparison_chart, INTENT_PALETTE

st.set_page_config(page_title="Compare Algorithms", page_icon="📈", layout="wide")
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

st.title("📈 Compare Algorithms")
st.markdown("Benchmark all available ML algorithms on your dataset to find the best performer.")
st.markdown("---")

if "dataset" not in st.session_state or st.session_state.dataset is None:
    st.warning("⚠️ No dataset loaded. Go to **📁 Dataset Manager** first.")
    st.stop()

df = st.session_state.dataset

st.info(f"📦 Dataset: **{len(df)}** samples · **{df['intent'].nunique()}** intents")

col_cfg, col_run = st.columns([2, 1])
with col_cfg:
    test_size = st.slider("Test Split", 0.1, 0.4, 0.2, 0.05,
                          help="Fraction of data used for testing in each algorithm.")
with col_run:
    st.markdown("")
    st.markdown("")
    run_btn = st.button("🚀 Run Comparison", type="primary", use_container_width=True)

if run_btn:
    st.markdown("---")
    with st.spinner("⏳ Training and evaluating all 5 algorithms... this may take a moment."):
        compare_df = compare_algorithms(df, test_size=test_size)
    st.session_state.compare_df = compare_df

if "compare_df" in st.session_state:
    compare_df = st.session_state.compare_df
    st.markdown("---")

    # Best algorithm highlight
    if "Accuracy" in compare_df.columns:
        best_row = compare_df.loc[compare_df["Accuracy"].idxmax()]
        st.success(f"🏆 Best Algorithm: **{best_row['Algorithm']}** with Accuracy = **{best_row['Accuracy']*100:.2f}%**")

    # Chart
    st.markdown("#### 📊 Performance Comparison")
    fig = algorithm_comparison_chart(compare_df)
    st.plotly_chart(fig, use_container_width=True)

    # Table
    st.markdown("#### 📋 Full Results Table")
    display_df = compare_df.copy()
    for col in ["Accuracy", "Precision", "Recall", "F1 Score", "CV Mean", "CV Std"]:
        if col in display_df.columns:
            display_df[col] = display_df[col].apply(lambda x: f"{x*100:.2f}%")
    st.dataframe(display_df, use_container_width=True, hide_index=True)

    # Metric-wise rankings
    st.markdown("---")
    st.markdown("#### 🥇 Rankings by Metric")

    raw_df = st.session_state.compare_df
    metric_cols = [c for c in ["Accuracy", "F1 Score", "CV Mean"] if c in raw_df.columns]
    rank_cols = st.columns(len(metric_cols))

    for i, metric in enumerate(metric_cols):
        ranked = raw_df[["Algorithm", metric]].sort_values(metric, ascending=False).reset_index(drop=True)
        ranked.index += 1
        ranked[metric] = ranked[metric].apply(lambda x: f"{x*100:.2f}%")
        rank_cols[i].markdown(f"**{metric}**")
        rank_cols[i].dataframe(ranked, use_container_width=True)

    st.markdown("---")
    # Recommendation
    st.markdown("#### 💡 Recommendation")
    best_algo = st.session_state.compare_df.loc[
        st.session_state.compare_df["Accuracy"].idxmax(), "Algorithm"
    ]
    recs = {
        "Logistic Regression": "Great all-around choice. Fast, interpretable, handles multi-class NLU well.",
        "Support Vector Machine": "Excellent for small-to-medium datasets. High precision boundary classification.",
        "Naive Bayes": "Ideal when you need speed over accuracy. Good baseline model.",
        "Random Forest": "Robust choice when data is noisy. Handles imbalanced intents better.",
        "Gradient Boosting": "Best raw accuracy if you have enough data. Computationally heavier.",
    }
    st.info(f"**{best_algo}** is the top performer on your dataset.\n\n{recs.get(best_algo, '')}")

    # Download
    csv = st.session_state.compare_df.to_csv(index=False)
    st.download_button("⬇️ Download Comparison Report (CSV)", data=csv,
                       file_name="algorithm_comparison.csv", mime="text/csv")
