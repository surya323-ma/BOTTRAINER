"""BotTrainer — Dataset Manager page"""
import json
from pathlib import Path

import streamlit as st

from utils.nlu_core import NLUDataset
from utils.session import init_session


def render():
    init_session()
    st.markdown("# Dataset Manager")
    st.markdown(
        "<div style='color:#7a8299;font-size:0.9rem;margin-bottom:1.5rem;'>"
        "Load, inspect, and edit your NLU training data."
        "</div>",
        unsafe_allow_html=True,
    )

    # ── Load options ─────────────────────────────────────────────
    tab_sample, tab_upload, tab_manual = st.tabs(
        ["📦  Sample Dataset", "📤  Upload JSON", "✏️  Manual Editor"]
    )

    with tab_sample:
        st.markdown("Use the built-in sample dataset with **10 intents** and **~150 examples**.")
        if st.button("Load Sample Dataset"):
            sample_path = Path(__file__).parent.parent / "data" / "sample_dataset.json"
            ds = NLUDataset.from_json(sample_path)
            st.session_state.dataset = ds
            st.success(f"✅ Loaded {ds.stats['total_examples']} examples across {ds.stats['num_intents']} intents.")

    with tab_upload:
        st.markdown("""
        Upload a JSON file in the following format:
        ```json
        {
          "intents": [
            {"intent": "greet", "examples": ["hello", "hi", "hey"]},
            ...
          ],
          "entities": [
            {"entity": "city", "values": ["London", "Paris"]}
          ]
        }
        ```
        """)
        uploaded = st.file_uploader("Choose a JSON file", type=["json"])
        if uploaded:
            try:
                data = json.load(uploaded)
                ds = NLUDataset.from_dict(data)
                st.session_state.dataset = ds
                st.success(f"✅ Loaded {ds.stats['total_examples']} examples across {ds.stats['num_intents']} intents.")
            except Exception as e:
                st.error(f"Failed to parse file: {e}")

    with tab_manual:
        st.markdown("Build a dataset manually by adding intents and examples.")
        if "manual_intents" not in st.session_state:
            st.session_state.manual_intents = {}

        col_add, col_name = st.columns([1, 3])
        with col_name:
            new_intent = st.text_input("New intent name", placeholder="e.g. book_flight")
        with col_add:
            st.markdown("<div style='margin-top:28px'>", unsafe_allow_html=True)
            if st.button("➕ Add Intent") and new_intent.strip():
                st.session_state.manual_intents[new_intent.strip()] = []
            st.markdown("</div>", unsafe_allow_html=True)

        for intent_name in list(st.session_state.manual_intents.keys()):
            with st.expander(f"🏷️  {intent_name}", expanded=True):
                examples_text = st.text_area(
                    "Examples (one per line)",
                    value="\n".join(st.session_state.manual_intents[intent_name]),
                    key=f"ex_{intent_name}",
                    height=120,
                )
                st.session_state.manual_intents[intent_name] = [
                    e.strip() for e in examples_text.split("\n") if e.strip()
                ]
                if st.button(f"🗑️ Remove intent", key=f"del_{intent_name}"):
                    del st.session_state.manual_intents[intent_name]
                    st.rerun()

        if st.session_state.manual_intents:
            if st.button("✅ Build Dataset from Manual Entries"):
                data = {
                    "intents": [
                        {"intent": k, "examples": v}
                        for k, v in st.session_state.manual_intents.items()
                        if v
                    ],
                    "entities": [],
                }
                ds = NLUDataset.from_dict(data)
                st.session_state.dataset = ds
                st.success(f"Dataset built: {ds.stats['total_examples']} examples, {ds.stats['num_intents']} intents.")

    # ── Dataset inspection ────────────────────────────────────────
    ds = st.session_state.get("dataset")
    if ds:
        st.markdown("---")
        st.markdown("## 📊 Dataset Inspection")

        # Stats row
        stats = ds.stats
        s1, s2, s3, s4, s5 = st.columns(5)
        s1.metric("Total Examples",  stats["total_examples"])
        s2.metric("Intent Classes",  stats["num_intents"])
        s3.metric("Entities",        stats["num_entities"])
        s4.metric("Avg Words",       stats["avg_words"])
        s5.metric("Max Words",       stats["max_words"])

        st.markdown("### Class Distribution")
        dist = ds.class_distribution
        try:
            import plotly.graph_objects as go
            import plotly.express as px
            palette = px.colors.qualitative.Bold
            colors = [palette[i % len(palette)] for i in range(len(dist))]
            fig = go.Figure(go.Bar(
                x=list(dist.keys()),
                y=list(dist.values()),
                marker_color=colors,
                text=list(dist.values()),
                textposition="outside",
            ))
            fig.update_layout(
                paper_bgcolor="#161922", plot_bgcolor="#161922",
                font=dict(color="#e8ecf4", family="DM Sans", size=12),
                yaxis=dict(gridcolor="#252a35", title="Examples"),
                xaxis=dict(gridcolor="#252a35"),
                height=300,
                margin=dict(l=10, r=10, t=10, b=10),
            )
            st.plotly_chart(fig, use_container_width=True)
        except ImportError:
            st.write(dist)

        st.markdown("### All Examples")
        import pandas as pd
        rows = [{"Intent": e.intent, "Text": e.text} for e in ds.examples]
        df = pd.DataFrame(rows)

        # Filter
        filter_intent = st.selectbox("Filter by intent", ["All"] + ds.intents)
        if filter_intent != "All":
            df = df[df["Intent"] == filter_intent]

        st.dataframe(df, use_container_width=True, hide_index=True)

        # ── Export ────────────────────────────────────────────────
        st.markdown("### Export")
        export_data = {
            "intents": [
                {"intent": intent, "examples": [e.text for e in ds.examples if e.intent == intent]}
                for intent in ds.intents
            ],
            "entities": [{"entity": e} for e in ds.entities],
        }
        st.download_button(
            "⬇️ Download Dataset JSON",
            data=json.dumps(export_data, indent=2),
            file_name="bottrainer_dataset.json",
            mime="application/json",
        )
