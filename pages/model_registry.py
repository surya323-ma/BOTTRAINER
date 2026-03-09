"""BotTrainer — Model Registry page"""
import pickle
import base64
import streamlit as st
import pandas as pd
from utils.session import init_session, get_pipeline, score_color


def render():
    init_session()
    st.markdown("# 🗂️ Model Registry")
    st.markdown(
        "<div style='color:#7a8299;font-size:0.9rem;margin-bottom:1.5rem;'>"
        "Browse, compare, and manage all trained models."
        "</div>",
        unsafe_allow_html=True,
    )

    reg = st.session_state.get("model_registry", [])
    if not reg:
        st.info("No models registered yet. Train a model in the **Model Trainer** tab.")
        return

    # ── Comparison table ─────────────────────────────────────────
    st.markdown("### All Models")
    rows = []
    for m in sorted(reg, key=lambda x: -x.accuracy):
        rows.append({
            "Model ID":      m.model_id,
            "Classifier":    m.model_name,
            "Accuracy":      f"{m.accuracy*100:.1f}%",
            "Macro F1":      f"{m.macro_f1:.4f}",
            "Intents":       m.num_intents,
            "Train Samples": m.train_samples,
            "Test Samples":  m.test_samples,
            "Train Time":    f"{m.train_time_s*1000:.0f}ms",
            "Created":       m.created_at,
        })
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    # ── Model selector ────────────────────────────────────────────
    st.markdown("---")
    st.markdown("### Model Actions")
    selected_id = st.selectbox(
        "Select a model",
        [m.model_id for m in reg],
        format_func=lambda mid: next(
            (f"{m.model_name} · {mid} · acc={m.accuracy*100:.1f}%" for m in reg if m.model_id == mid), mid
        ),
    )
    selected = next((m for m in reg if m.model_id == selected_id), None)

    if selected:
        col_a, col_b, col_c = st.columns(3)

        with col_a:
            if st.button("🎯 Set as Active Model", use_container_width=True):
                pl = get_pipeline(selected_id)
                if pl:
                    st.session_state.active_pipeline = pl
                    st.session_state.active_model_id = selected_id
                    st.success(f"✅ Active model set to `{selected_id}`")

        with col_b:
            pl = get_pipeline(selected_id)
            if pl:
                pkl_bytes = pickle.dumps(pl)
                st.download_button(
                    "⬇️ Export Model (.pkl)",
                    data=pkl_bytes,
                    file_name=f"bottrainer_{selected_id}.pkl",
                    mime="application/octet-stream",
                    use_container_width=True,
                )

        with col_c:
            if st.button("🗑️ Delete Model", use_container_width=True):
                st.session_state.model_registry = [
                    m for m in reg if m.model_id != selected_id
                ]
                if st.session_state.get("active_model_id") == selected_id:
                    st.session_state.active_pipeline = None
                    st.session_state.active_model_id = None
                st.rerun()

        # Model details card
        st.markdown("#### Model Details")
        d1, d2, d3, d4 = st.columns(4)
        d1.metric("Accuracy",      f"{selected.accuracy*100:.1f}%")
        d2.metric("Macro F1",      f"{selected.macro_f1:.4f}")
        d3.metric("Train Samples", selected.train_samples)
        d4.metric("Test Samples",  selected.test_samples)

        # Vocabulary info
        pl = get_pipeline(selected_id)
        if pl:
            vocab_size = len(pl.vectorizer.vocab_)
            n_classes  = len(pl.classes)
            st.markdown(f"""
            <div style="background:#161922;border:1px solid #252a35;border-radius:8px;
                        padding:1rem;margin-top:0.75rem;font-family:'Space Mono',monospace;
                        font-size:0.78rem;color:#7a8299;line-height:1.8;">
              <b style="color:#e8ecf4;">Vocabulary size:</b> {vocab_size:,} features<br>
              <b style="color:#e8ecf4;">Classes:</b> {', '.join(pl.classes)}<br>
              <b style="color:#e8ecf4;">Classifier:</b> {selected.model_name}<br>
              <b style="color:#e8ecf4;">Created:</b> {selected.created_at}
            </div>
            """, unsafe_allow_html=True)

    # ── Visual comparison ─────────────────────────────────────────
    if len(reg) > 1:
        st.markdown("---")
        st.markdown("### Visual Comparison")
        try:
            import plotly.graph_objects as go
            model_ids   = [m.model_id for m in reg]
            accuracies  = [m.accuracy for m in reg]
            f1s         = [m.macro_f1 for m in reg]

            fig = go.Figure()
            fig.add_trace(go.Bar(x=model_ids, y=accuracies, name="Accuracy",
                                 marker_color="#00e5a0"))
            fig.add_trace(go.Bar(x=model_ids, y=f1s, name="Macro F1",
                                 marker_color="#7c6af7"))
            fig.update_layout(
                barmode="group",
                paper_bgcolor="#161922", plot_bgcolor="#161922",
                font=dict(color="#e8ecf4", family="DM Sans", size=12),
                yaxis=dict(range=[0, 1.1], gridcolor="#252a35"),
                xaxis=dict(gridcolor="#252a35"),
                legend=dict(bgcolor="#161922"),
                height=320, margin=dict(l=10, r=10, t=10, b=10),
            )
            st.plotly_chart(fig, use_container_width=True)
        except ImportError:
            pass
