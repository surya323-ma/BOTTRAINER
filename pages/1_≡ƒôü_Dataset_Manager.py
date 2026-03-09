"""
BotTrainer — Page 1: Dataset Manager
Upload, explore, annotate, and manage NLU training datasets.
"""

import json
import io
import pandas as pd
import streamlit as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from utils.nlu_engine import dataset_stats
from utils.charts import intent_distribution_chart

st.set_page_config(page_title="Dataset Manager", page_icon="📁", layout="wide")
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


# ─── Session state defaults ────────────────────────────────────────────────────
if "dataset" not in st.session_state:
    st.session_state.dataset = None

st.title("📁 Dataset Manager")
st.markdown("Upload, explore, and annotate your NLU training data.")
st.markdown("---")

# ─── Upload / Load Section ────────────────────────────────────────────────────
col_upload, col_sample = st.columns([2, 1])

with col_upload:
    st.markdown("#### Upload Dataset")
    uploaded = st.file_uploader(
        "Upload JSON or CSV file",
        type=["json", "csv"],
        help="JSON: list of {text, intent} objects. CSV: columns 'text' and 'intent'."
    )
    if uploaded:
        try:
            if uploaded.name.endswith(".json"):
                data = json.load(uploaded)
                df = pd.DataFrame(data)
            else:
                df = pd.read_csv(uploaded)
            if "text" not in df.columns or "intent" not in df.columns:
                st.error("❌ File must have 'text' and 'intent' columns.")
            else:
                df = df[["text", "intent"]].dropna()
                st.session_state.dataset = df
                st.success(f"✅ Loaded **{len(df)}** samples across **{df['intent'].nunique()}** intents.")
        except Exception as e:
            st.error(f"❌ Error loading file: {e}")

with col_sample:
    st.markdown("#### Quick Load")
    if st.button("📦 Load Sample Dataset", use_container_width=True, type="primary"):
        p = Path(__file__).parent.parent / "data" / "sample_dataset.json"
        with open(p) as f:
            data = json.load(f)
        st.session_state.dataset = pd.DataFrame(data)
        st.success(f"✅ Sample dataset loaded!")
    st.markdown("")
    if st.button("🗑️ Clear Dataset", use_container_width=True):
        st.session_state.dataset = None
        st.rerun()

# ─── Dataset Exploration ──────────────────────────────────────────────────────
if st.session_state.dataset is not None:
    df = st.session_state.dataset
    stats = dataset_stats(df)

    st.markdown("---")
    st.markdown("#### 📊 Dataset Overview")

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Total Samples", stats["total_samples"])
    m2.metric("Unique Intents", stats["num_intents"])
    m3.metric("Avg Samples / Intent", f"{stats['avg_samples_per_intent']:.1f}")
    m4.metric("Avg Word Count", f"{stats['avg_word_count']:.1f}")
    m5.metric("Imbalance Ratio", f"{stats['imbalance_ratio']:.2f}")

    st.markdown("---")
    col_chart, col_table = st.columns([2, 1])

    with col_chart:
        fig = intent_distribution_chart(stats["intent_counts"])
        st.plotly_chart(fig, use_container_width=True)

    with col_table:
        st.markdown("#### Intent Registry")
        ic_df = pd.DataFrame(
            [{"Intent": k, "Samples": v, "% of Total": f"{v/stats['total_samples']*100:.1f}%"}
             for k, v in stats["intent_counts"].items()]
        ).sort_values("Samples", ascending=False)
        st.dataframe(ic_df, use_container_width=True, hide_index=True)

    st.markdown("---")
    st.markdown("#### 🔍 Browse & Edit Samples")

    col_f1, col_f2, col_search = st.columns([2, 2, 3])
    with col_f1:
        intent_filter = st.selectbox("Filter by Intent", ["All"] + sorted(df["intent"].unique().tolist()))
    with col_f2:
        sort_by = st.selectbox("Sort by", ["Default", "Intent A→Z", "Text Length"])
    with col_search:
        search_query = st.text_input("🔎 Search text", placeholder="Search utterances...")

    filtered = df.copy()
    if intent_filter != "All":
        filtered = filtered[filtered["intent"] == intent_filter]
    if search_query:
        filtered = filtered[filtered["text"].str.contains(search_query, case=False, na=False)]
    if sort_by == "Intent A→Z":
        filtered = filtered.sort_values("intent")
    elif sort_by == "Text Length":
        filtered = filtered.assign(_len=filtered["text"].str.len()).sort_values("_len", ascending=False).drop("_len", axis=1)

    st.markdown(f"Showing **{len(filtered)}** of **{len(df)}** samples")
    st.dataframe(
        filtered.reset_index(drop=True),
        use_container_width=True,
        height=340,
    )

    st.markdown("---")
    st.markdown("#### ➕ Add New Sample")

    c1, c2, c3 = st.columns([3, 2, 1])
    with c1:
        new_text = st.text_input("Utterance Text", key="new_text_input")
    with c2:
        existing_intents = sorted(df["intent"].unique().tolist())
        intent_choice = st.selectbox("Intent", ["-- New Intent --"] + existing_intents, key="intent_choice")
    with c3:
        new_intent_custom = st.text_input("New Intent Name", key="new_intent_custom",
                                          disabled=(intent_choice != "-- New Intent --"))

    if st.button("➕ Add Sample", type="primary"):
        text_val = new_text.strip()
        intent_val = (new_intent_custom.strip() if intent_choice == "-- New Intent --" else intent_choice)
        if not text_val:
            st.warning("Please enter utterance text.")
        elif not intent_val:
            st.warning("Please specify an intent.")
        else:
            new_row = pd.DataFrame([{"text": text_val, "intent": intent_val}])
            st.session_state.dataset = pd.concat([st.session_state.dataset, new_row], ignore_index=True)
            st.success(f"✅ Added: '{text_val}' → `{intent_val}`")
            st.rerun()

    st.markdown("---")
    st.markdown("#### 💾 Export Dataset")
    exp_col1, exp_col2 = st.columns(2)
    with exp_col1:
        json_str = json.dumps(df[["text", "intent"]].to_dict(orient="records"), indent=2)
        st.download_button("⬇️ Download JSON", data=json_str, file_name="nlu_dataset.json",
                           mime="application/json", use_container_width=True)
    with exp_col2:
        csv_str = df[["text", "intent"]].to_csv(index=False)
        st.download_button("⬇️ Download CSV", data=csv_str, file_name="nlu_dataset.csv",
                           mime="text/csv", use_container_width=True)

else:
    st.info("👆 Upload a dataset or click **Load Sample Dataset** to get started.")
    st.markdown("#### Expected Format")
    col_j, col_c = st.columns(2)
    with col_j:
        st.markdown("**JSON**")
        st.code('''[
  {"text": "book a flight to paris", "intent": "book_flight"},
  {"text": "what is the weather", "intent": "get_weather"},
  ...
]''', language="json")
    with col_c:
        st.markdown("**CSV**")
        st.code('''text,intent
book a flight to paris,book_flight
what is the weather,get_weather
...''', language="text")
