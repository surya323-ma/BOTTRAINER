"""BotTrainer — Live Testing page"""
import time
import streamlit as st
from utils.session import init_session


def render():
    init_session()
    st.markdown("# 🧪 Live Testing")
    st.markdown(
        "<div style='color:#7a8299;font-size:0.9rem;margin-bottom:1.5rem;'>"
        "Type a message to see intent predictions in real time."
        "</div>",
        unsafe_allow_html=True,
    )

    pipeline = st.session_state.get("active_pipeline")
    if not pipeline:
        reg = st.session_state.get("model_registry", [])
        if reg:
            from utils.session import get_pipeline
            model_id = st.selectbox(
                "Select a model to test",
                [m.model_id for m in reg],
                format_func=lambda mid: next(
                    (f"{m.model_name} · {mid} · acc={m.accuracy*100:.1f}%"
                     for m in reg if m.model_id == mid), mid
                ),
            )
            if st.button("Load Model"):
                pl = get_pipeline(model_id)
                if pl:
                    st.session_state.active_pipeline = pl
                    st.session_state.active_model_id = model_id
                    st.rerun()
        else:
            st.warning("⚠️ No trained model found. Train a model first.")
        return

    active_id = st.session_state.get("active_model_id", "unknown")
    st.markdown(
        f'<span class="badge badge-green">Active model: {active_id}</span>',
        unsafe_allow_html=True,
    )

    # ── Chat history ─────────────────────────────────────────────
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    # Input row
    col_input, col_btn = st.columns([5, 1])
    with col_input:
        user_input = st.text_input(
            "Message", placeholder="Type a message… e.g. 'book me a flight to Paris'",
            label_visibility="collapsed", key="live_input"
        )
    with col_btn:
        send = st.button("Send ↵", use_container_width=True)

    # Batch test
    with st.expander("⚡ Batch Test (paste multiple utterances)"):
        batch_text = st.text_area("One utterance per line", height=120)
        if st.button("Run Batch Test") and batch_text.strip():
            lines = [l.strip() for l in batch_text.strip().split("\n") if l.strip()]
            import pandas as pd
            rows = []
            for line in lines:
                pred = pipeline.predict(line)
                rows.append({
                    "Input": line,
                    "Predicted Intent": pred["intent"],
                    "Confidence": f"{pred['confidence']*100:.1f}%",
                })
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    # ── Process input ─────────────────────────────────────────────
    if (send or user_input) and user_input.strip():
        text = user_input.strip()
        t0 = time.perf_counter()
        pred = pipeline.predict(text)
        elapsed = (time.perf_counter() - t0) * 1000

        st.session_state.chat_history.append({
            "text": text,
            "intent": pred["intent"],
            "confidence": pred["confidence"],
            "all_scores": pred["all_scores"],
            "latency_ms": elapsed,
        })

    # ── Chat display ──────────────────────────────────────────────
    st.markdown("---")
    st.markdown("### Conversation")

    if not st.session_state.chat_history:
        st.markdown(
            "<div style='color:#7a8299;font-size:0.9rem;text-align:center;padding:2rem;'>"
            "No messages yet. Type something above ↑"
            "</div>",
            unsafe_allow_html=True,
        )
    else:
        for entry in reversed(st.session_state.chat_history):
            conf = entry["confidence"]
            conf_color = "#00e5a0" if conf >= 0.7 else "#f5a623" if conf >= 0.4 else "#e84040"
            conf_pct = f"{conf*100:.1f}%"

            st.markdown(f"""
            <div style="background:#161922;border:1px solid #252a35;border-radius:8px;
                        padding:1rem 1.2rem;margin-bottom:0.75rem;">
              <div style="display:flex;align-items:center;gap:0.75rem;margin-bottom:0.5rem;">
                <span style="font-family:'Space Mono',monospace;font-size:0.8rem;color:#e8ecf4;">
                  💬 {entry['text']}
                </span>
              </div>
              <div style="display:flex;gap:0.75rem;align-items:center;flex-wrap:wrap;">
                <span class="badge badge-purple">intent: {entry['intent']}</span>
                <span style="font-family:'Space Mono',monospace;font-size:0.75rem;color:{conf_color};">
                  confidence: {conf_pct}
                </span>
                <span style="font-size:0.7rem;color:#7a8299;">
                  {entry['latency_ms']:.1f}ms
                </span>
              </div>
            </div>
            """, unsafe_allow_html=True)

            # Confidence bar chart
            label = f"All scores for: \"{entry['text'][:40]}...\"" if len(entry['text']) > 40 else f"All scores for: \"{entry['text']}\""
            with st.expander(label):
                scores = dict(sorted(entry["all_scores"].items(), key=lambda x: -x[1]))
                try:
                    import plotly.graph_objects as go
                    colors = ["#00e5a0" if k == entry["intent"] else "#252a35"
                              for k in scores.keys()]
                    fig = go.Figure(go.Bar(
                        x=list(scores.keys()),
                        y=list(scores.values()),
                        marker_color=colors,
                        text=[f"{v*100:.1f}%" for v in scores.values()],
                        textposition="outside",
                    ))
                    fig.update_layout(
                        paper_bgcolor="#0d0f14", plot_bgcolor="#0d0f14",
                        font=dict(color="#e8ecf4", family="DM Sans", size=11),
                        yaxis=dict(range=[0, 1.1], gridcolor="#252a35"),
                        xaxis=dict(gridcolor="#252a35"),
                        height=220, margin=dict(l=5, r=5, t=5, b=5),
                    )
                    st.plotly_chart(fig, use_container_width=True)
                except ImportError:
                    import pandas as pd
                    st.dataframe(pd.DataFrame(
                        [{"Intent": k, "Score": f"{v:.4f}"} for k, v in scores.items()]
                    ), hide_index=True)

        if st.button("🗑️ Clear history"):
            st.session_state.chat_history = []
            st.rerun()
