"""
BotTrainer — NLU Model Trainer & Evaluator
Main Streamlit app entry point.
"""

import streamlit as st

st.set_page_config(
    page_title="BotTrainer NLU",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
.main { background-color: #0E1117; }
section[data-testid="stSidebar"] { background-color: #0A0F1A; border-right: 1px solid #1E2A3A; }
div[data-testid="metric-container"] {
    background: #131C2E; border: 1px solid #1E2A3A;
    border-radius: 10px; padding: 16px !important;
}
h1 { color: #00B4D8 !important; letter-spacing: 2px; }
h2 { color: #FAFAFA !important; }
h3 { color: #94A3B8 !important; }
.status-ok   { color: #06D6A0; font-weight: 700; }
.status-warn { color: #FFD166; font-weight: 700; }
</style>
""", unsafe_allow_html=True)

with st.sidebar:
    st.markdown("## 🤖 BotTrainer NLU")
    st.markdown("---")
    st.markdown("**Natural Language Understanding**\nModel Trainer & Evaluator for Chatbots")
    st.markdown("---")
    if "train_result" in st.session_state and st.session_state.train_result:
        res = st.session_state.train_result
        st.markdown(f"**Model:** <span class='status-ok'>● ACTIVE</span>", unsafe_allow_html=True)
        st.markdown(f"**Algorithm:** `{res['algorithm']}`")
        st.markdown(f"**Accuracy:** `{res['accuracy']*100:.1f}%`")
        st.markdown(f"**Intents:** `{len(res['classes'])}`")
    else:
        st.markdown("**Model:** <span class='status-warn'>○ NOT TRAINED</span>", unsafe_allow_html=True)
    st.markdown("---")
    st.caption("BotTrainer v1.0  •  Streamlit + scikit-learn")

st.title("🤖 BOTTRAINER")
st.markdown("### NLU Model Trainer & Evaluator for Chatbots")
st.markdown("---")

col1, col2, col3, col4 = st.columns(4)
with col1:
    st.info("**📁 Dataset Manager**\nUpload, explore & annotate training data.")
with col2:
    st.info("**⚡ Train Model**\nChoose algorithm & hyperparameters.")
with col3:
    st.info("**📊 Evaluate**\nAccuracy, F1, confusion matrix.")
with col4:
    st.info("**🔮 Live Inference**\nTest with live text + entity extraction.")

st.markdown("---")

col_a, col_b = st.columns([2, 1])
with col_a:
    st.markdown("""
#### What is BotTrainer?

BotTrainer is a complete **NLU pipeline** for chatbot development:

- 📌 **Manage** labeled intent datasets (JSON / CSV)
- 🧠 **Train** classifiers: TF-IDF + ML algorithms
- 📐 **Evaluate** with precision, recall, F1, confusion matrices & cross-validation
- ⚡ **Compare** multiple algorithms side-by-side
- 🔮 **Infer** live with rule-based entity extraction
- 💾 **Export** trained models for production use

#### Supported Algorithms
`Logistic Regression` · `SVM` · `Naive Bayes` · `Random Forest` · `Gradient Boosting`
""")
with col_b:
    st.markdown("#### Quick Start")
    st.markdown("1. **📁 Dataset Manager** — load data\n2. **⚡ Train Model** — pick & train\n3. **📊 Evaluate** — review metrics\n4. **🔮 Live Inference** — test messages")
    st.markdown("---")
    if st.button("🚀 Load Sample Dataset", use_container_width=True, type="primary"):
        import json, pandas as pd
        from pathlib import Path
        p = Path(__file__).parent / "data" / "sample_dataset.json"
        with open(p) as f:
            data = json.load(f)
        st.session_state.dataset = pd.DataFrame(data)
        st.success(f"✅ Loaded {len(data)} samples, {pd.DataFrame(data)['intent'].nunique()} intents!")
