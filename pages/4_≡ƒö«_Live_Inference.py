"""
BotTrainer — Page 4: Live Inference
Test the trained NLU model with real-time predictions + entity extraction.
"""

import sys
import pandas as pd
import streamlit as st
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from utils.nlu_engine import predict_intent, extract_entities
from utils.charts import all_intents_chart

st.set_page_config(page_title="Live Inference", page_icon="🔮", layout="wide")
st.markdown("""
<style>
.main { background-color: #0E1117; }
section[data-testid="stSidebar"] { background-color: #0A0F1A; border-right: 1px solid #1E2A3A; }
div[data-testid="metric-container"] {
    background: #131C2E; border: 1px solid #1E2A3A; border-radius: 10px; padding: 16px !important;
}
h1, h2 { color: #00B4D8 !important; }
.entity-badge {
    display: inline-block; padding: 3px 10px; border-radius: 20px;
    font-size: 13px; font-weight: 600; font-family: monospace;
    background: #1E2A3A; color: #00B4D8; border: 1px solid #00B4D840;
    margin: 2px 4px;
}
.entity-type {
    display: inline-block; padding: 1px 7px; border-radius: 4px;
    font-size: 10px; font-weight: 700; font-family: monospace;
    background: #00B4D820; color: #00B4D8; margin-left: 4px;
}
</style>
""", unsafe_allow_html=True)

if "inference_history" not in st.session_state:
    st.session_state.inference_history = []

st.title("🔮 Live Inference")
st.markdown("Test your trained NLU model with real-time predictions and entity extraction.")
st.markdown("---")

if "train_result" not in st.session_state or st.session_state.train_result is None:
    st.warning("⚠️ No trained model. Go to **⚡ Train Model** first.")
    st.stop()

res = st.session_state.train_result
pipeline = res["pipeline"]
le = res["label_encoder"]

st.success(f"✅ Model active: `{res['algorithm']}` · Accuracy `{res['accuracy']*100:.1f}%` · {len(res['classes'])} intents")
st.markdown("---")

# ─── Input ────────────────────────────────────────────────────────────────────
col_input, col_quick = st.columns([3, 2])

with col_input:
    st.markdown("#### 💬 Enter Message")
    user_text = st.text_area(
        "Type a message to classify:",
        height=100,
        placeholder="e.g.  book me a flight to tokyo next friday",
        key="inference_input",
    )
    predict_btn = st.button("🔮 PREDICT", type="primary", use_container_width=True)

with col_quick:
    st.markdown("#### ⚡ Quick Tests")
    quick_tests = [
        "will it rain tomorrow in london",
        "book a flight to paris on monday",
        "set an alarm for 7 30 am",
        "play some jazz music please",
        "order two large pepperoni pizzas",
        "call my dentist at 555 1234",
        "navigate to the nearest hospital",
        "what is the temperature in tokyo",
    ]
    for sample in quick_tests:
        if st.button(f"▶ {sample}", key=f"quick_{sample}", use_container_width=True):
            st.session_state["inference_input"] = sample
            user_text = sample
            predict_btn = True

# ─── Prediction ───────────────────────────────────────────────────────────────
if predict_btn and user_text.strip():
    result = predict_intent(pipeline, le, user_text.strip())
    st.session_state.inference_history.insert(0, result)

    st.markdown("---")
    st.markdown("#### 🎯 Prediction Result")

    conf = result["confidence"]
    conf_color = "#06D6A0" if conf > 0.7 else "#FFD166" if conf > 0.4 else "#FF6B6B"
    conf_label = "HIGH" if conf > 0.7 else "MEDIUM" if conf > 0.4 else "LOW"

    col_r1, col_r2, col_r3 = st.columns(3)
    col_r1.metric("🏷️ Intent", result["intent"])
    col_r2.metric("📊 Confidence", f"{conf*100:.1f}%")
    col_r3.metric("🔋 Confidence Level", conf_label)

    st.markdown("---")

    col_left, col_right = st.columns([1, 1])

    with col_left:
        # All intent scores chart
        if result["all_intents"]:
            st.markdown("**All Intent Scores**")
            fig = all_intents_chart(result["all_intents"])
            st.plotly_chart(fig, use_container_width=True)

    with col_right:
        # Entity extraction
        st.markdown("**🏷️ Extracted Entities**")
        entities = result["entities"]
        if entities:
            for ent in entities:
                st.markdown(
                    f'<span class="entity-badge">{ent["value"]}</span>'
                    f'<span class="entity-type">{ent["type"]}</span>',
                    unsafe_allow_html=True
                )
            st.markdown("")
            ent_df = pd.DataFrame(entities)[["type", "value", "start", "end"]]
            st.dataframe(ent_df, use_container_width=True, hide_index=True)
        else:
            st.info("No entities detected in this input.")

        st.markdown("---")
        st.markdown("**📝 Preprocessing**")
        st.code(f"Input:  {result['text']}\nClean:  {result['preprocessed']}", language="text")

elif predict_btn:
    st.warning("Please enter some text to classify.")

# ─── History ──────────────────────────────────────────────────────────────────
if st.session_state.inference_history:
    st.markdown("---")
    st.markdown("#### 🕘 Inference History")

    col_h1, col_h2 = st.columns([4, 1])
    with col_h2:
        if st.button("🗑️ Clear History", use_container_width=True):
            st.session_state.inference_history = []
            st.rerun()

    history_rows = []
    for h in st.session_state.inference_history[:20]:
        history_rows.append({
            "Text": h["text"],
            "Intent": h["intent"],
            "Confidence": f"{h['confidence']*100:.1f}%",
            "Entities": ", ".join(f"{e['value']}({e['type']})" for e in h["entities"]) or "—",
        })
    st.dataframe(pd.DataFrame(history_rows), use_container_width=True, hide_index=True, height=280)

    # Download history
    hist_df = pd.DataFrame(history_rows)
    st.download_button("⬇️ Download History CSV", data=hist_df.to_csv(index=False),
                       file_name="inference_history.csv", mime="text/csv")

# ─── Entity Legend ────────────────────────────────────────────────────────────
st.markdown("---")
with st.expander("📖 Supported Entity Types"):
    entity_types = [
        ("DATE",     "Dates: today, tomorrow, next monday, 12/25"),
        ("TIME",     "Times: 7am, 3:30pm, midnight, noon"),
        ("DURATION", "Durations: 30 minutes, 2 hours, 3 days"),
        ("NUMBER",   "Numeric values: 2, 42, 3.14"),
        ("PHONE",    "Phone numbers: 555-1234, +1 (800) 555-0100"),
        ("EMAIL",    "Email addresses: user@example.com"),
        ("CURRENCY", "Monetary values: $50, 20 dollars"),
        ("LOCATION", "Cities: London, Paris, Tokyo, New York..."),
    ]
    for etype, desc in entity_types:
        st.markdown(f"- **`{etype}`** — {desc}")
