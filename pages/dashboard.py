"""BotTrainer — Dashboard page"""
import streamlit as st
from utils.session import init_session, score_color, badge


def render():
    init_session()
    ds      = st.session_state.get("dataset")
    reg     = st.session_state.get("model_registry", [])
    result  = st.session_state.get("train_result")

    # ── Header ──────────────────────────────────────────────────
    st.markdown("# BotTrainer NLU")
    st.markdown(
        "<div style='color:#7a8299;font-size:0.9rem;margin-top:-0.6rem;margin-bottom:1.5rem;'>"
        "Train, evaluate and deploy intent classifiers for your chatbot."
        "</div>",
        unsafe_allow_html=True,
    )

    # ── Quick-start cards ───────────────────────────────────────
    if not ds and not reg:
        st.markdown("### Getting Started")
        c1, c2, c3 = st.columns(3)
        with c1:
            st.info("**1 · Load Dataset**\n\nHead to *Dataset Manager* to upload or use the built-in sample NLU dataset.")
        with c2:
            st.info("**2 · Train a Model**\n\nChoose a classifier (Naive Bayes, SVM, k-NN) and configure hyper-parameters.")
        with c3:
            st.info("**3 · Evaluate & Test**\n\nView metrics, confusion matrix, and test the model live in the chat tester.")
        st.markdown("---")

    # ── KPI Row ────────────────────────────────────────────────
    st.markdown("### Overview")
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        n_examples = ds.stats["total_examples"] if ds else 0
        st.metric("Training Examples", n_examples)

    with col2:
        n_intents = ds.stats["num_intents"] if ds else 0
        st.metric("Intent Classes", n_intents)

    with col3:
        st.metric("Trained Models", len(reg))

    with col4:
        best_acc = max((m.accuracy for m in reg), default=0.0)
        st.metric("Best Accuracy", f"{best_acc*100:.1f}%" if reg else "—")

    st.markdown("---")

    # ── Dataset summary ─────────────────────────────────────────
    if ds:
        st.markdown("### Dataset Summary")
        dist = ds.class_distribution
        try:
            import plotly.graph_objects as go
            labels = list(dist.keys())
            values = list(dist.values())
            fig = go.Figure(go.Bar(
                x=labels, y=values,
                marker_color=["#00e5a0" if i % 3 == 0 else "#7c6af7" if i % 3 == 1 else "#f5a623"
                               for i in range(len(labels))],
                text=values, textposition="outside",
            ))
            fig.update_layout(
                paper_bgcolor="#161922", plot_bgcolor="#161922",
                font=dict(color="#e8ecf4", family="DM Sans, sans-serif", size=12),
                yaxis=dict(gridcolor="#252a35"),
                xaxis=dict(gridcolor="#252a35"),
                height=280,
                margin=dict(l=10, r=10, t=10, b=10),
                showlegend=False,
            )
            st.plotly_chart(fig, use_container_width=True)
        except ImportError:
            st.write(dist)

    # ── Model leaderboard ───────────────────────────────────────
    if reg:
        st.markdown("### Model Leaderboard")
        rows = []
        for i, m in enumerate(sorted(reg, key=lambda x: -x.accuracy)):
            rows.append({
                "Rank": i + 1,
                "Model ID": m.model_id,
                "Classifier": m.model_name,
                "Accuracy": f"{m.accuracy*100:.1f}%",
                "Macro F1": f"{m.macro_f1:.4f}",
                "Intents": m.num_intents,
                "Train Samples": m.train_samples,
                "Created": m.created_at,
            })
        import pandas as pd
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    # ── Last training result ────────────────────────────────────
    if result:
        m = result["metrics"]
        st.markdown("### Last Training Run")
        mc1, mc2, mc3, mc4 = st.columns(4)
        color = score_color(m["accuracy"])
        mc1.metric("Accuracy",   f"{m['accuracy']*100:.1f}%")
        mc2.metric("Macro F1",   f"{m['macro_f1']:.4f}")
        mc3.metric("Precision",  f"{m['macro_precision']:.4f}")
        mc4.metric("Recall",     f"{m['macro_recall']:.4f}")
