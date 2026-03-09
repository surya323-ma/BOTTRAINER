"""
BotTrainer — Page 2: Train Model
Configure hyperparameters and train the NLU intent classifier.
"""

import time
import sys
import pandas as pd
import streamlit as st
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from utils.nlu_engine import train_model, save_model, ALGORITHMS

st.set_page_config(page_title="Train Model", page_icon="⚡", layout="wide")
st.markdown("""
<style>
.main { background-color: #0E1117; }
section[data-testid="stSidebar"] { background-color: #0A0F1A; border-right: 1px solid #1E2A3A; }
div[data-testid="metric-container"] {
    background: #131C2E; border: 1px solid #1E2A3A; border-radius: 10px; padding: 16px !important;
}
h1, h2 { color: #00B4D8 !important; }
.stProgress > div > div { background-color: #00B4D8; }
</style>
""", unsafe_allow_html=True)

if "train_result" not in st.session_state:
    st.session_state.train_result = None

st.title("⚡ Train NLU Model")
st.markdown("Configure your classifier and train on your dataset.")
st.markdown("---")

# ─── Check dataset ────────────────────────────────────────────────────────────
if "dataset" not in st.session_state or st.session_state.dataset is None:
    st.warning("⚠️ No dataset loaded. Go to **📁 Dataset Manager** first.")
    st.stop()

df: pd.DataFrame = st.session_state.dataset
st.success(f"✅ Dataset ready: **{len(df)}** samples · **{df['intent'].nunique()}** intents")
st.markdown("---")

# ─── Config Columns ───────────────────────────────────────────────────────────
col_cfg, col_info = st.columns([1, 1])

with col_cfg:
    st.markdown("#### 🔧 Training Configuration")

    algorithm = st.selectbox(
        "Algorithm",
        list(ALGORITHMS.keys()),
        help="Select the ML classifier to use with TF-IDF features."
    )

    test_size = st.slider(
        "Test Split Ratio",
        min_value=0.1, max_value=0.4, value=0.2, step=0.05,
        help="Fraction of data held out for evaluation."
    )
    st.caption(f"Train: **{int(len(df)*(1-test_size))}** samples  |  Test: **{int(len(df)*test_size)}** samples")

    ngram_min, ngram_max = st.select_slider(
        "N-gram Range",
        options=[1, 2, 3],
        value=(1, 2),
        help="Range of n-grams for TF-IDF. (1,2) = unigrams + bigrams."
    )

    max_features = st.select_slider(
        "Max TF-IDF Features",
        options=[500, 1000, 2000, 5000, 10000],
        value=5000,
    )

    remove_stopwords = st.checkbox(
        "Remove Stopwords",
        value=False,
        help="Strip common words (the, is, a...) before training."
    )

    random_state = st.number_input("Random Seed", value=42, step=1)

with col_info:
    st.markdown("#### 📘 Algorithm Guide")
    algo_descriptions = {
        "Logistic Regression": "⭐ **Best for most NLU tasks.** Fast, interpretable, excellent on short texts. Good default choice.",
        "Support Vector Machine": "💪 **High accuracy on small datasets.** Finds optimal decision boundary. Slower to train.",
        "Naive Bayes": "⚡ **Fastest to train.** Works well for text classification. Assumes feature independence.",
        "Random Forest": "🌲 **Robust ensemble method.** Resistant to overfitting. Good when data is noisy.",
        "Gradient Boosting": "🚀 **High accuracy but slower.** Sequential boosting. Best with well-labeled, clean data.",
    }
    st.info(algo_descriptions.get(algorithm, ""))

    st.markdown("#### 📐 TF-IDF Settings")
    st.markdown(f"""
    | Setting | Value |
    |---|---|
    | N-gram Range | `({ngram_min}, {ngram_max})` |
    | Max Features | `{max_features}` |
    | Sublinear TF | `True` |
    | Remove Stopwords | `{'Yes' if remove_stopwords else 'No'}` |
    """)

st.markdown("---")

# ─── Train Button ─────────────────────────────────────────────────────────────
col_btn, col_status = st.columns([1, 2])

with col_btn:
    train_clicked = st.button("⚡ TRAIN MODEL", type="primary", use_container_width=True)

if train_clicked:
    st.markdown("---")
    st.markdown("#### 🔄 Training Progress")

    progress_bar = st.progress(0)
    status_text  = st.empty()
    log_container = st.empty()
    log_lines = []

    def log(msg):
        log_lines.append(f"`{time.strftime('%H:%M:%S')}` — {msg}")
        log_container.markdown("\n\n".join(log_lines))

    log("🔧 Initializing pipeline...")
    progress_bar.progress(10)
    time.sleep(0.2)

    log(f"📚 Tokenizing {len(df)} samples with TF-IDF (ngram={ngram_min},{ngram_max}, max_features={max_features})...")
    progress_bar.progress(30)
    time.sleep(0.3)

    log(f"⚖️  Splitting: {int(len(df)*(1-test_size))} train / {int(len(df)*test_size)} test...")
    progress_bar.progress(50)
    time.sleep(0.2)

    log(f"🧠 Training `{algorithm}`...")
    progress_bar.progress(65)

    try:
        result = train_model(
            df=df,
            algorithm=algorithm,
            test_size=test_size,
            ngram_range=(ngram_min, ngram_max),
            max_features=max_features,
            remove_stopwords=remove_stopwords,
            random_state=int(random_state),
        )
        progress_bar.progress(85)
        log("📊 Running 5-fold cross-validation...")
        time.sleep(0.3)
        progress_bar.progress(95)
        log(f"✅ Done! Accuracy = **{result['accuracy']*100:.2f}%** | CV Mean = **{result['cv_mean']*100:.2f}%** (±{result['cv_std']*100:.2f}%)")
        progress_bar.progress(100)
        st.session_state.train_result = result
        status_text.success("🚀 Model trained and ready!")
    except Exception as e:
        progress_bar.progress(0)
        st.error(f"❌ Training failed: {e}")
        st.stop()

# ─── Results Summary ──────────────────────────────────────────────────────────
if st.session_state.train_result:
    res = st.session_state.train_result
    st.markdown("---")
    st.markdown("#### 🎯 Training Results")

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Accuracy",   f"{res['accuracy']*100:.2f}%")
    m2.metric("CV Mean",    f"{res['cv_mean']*100:.2f}%")
    m3.metric("CV Std",     f"±{res['cv_std']*100:.2f}%")
    m4.metric("Train Samples", res["train_size"])
    m5.metric("Test Samples",  res["test_size"])

    st.markdown("---")
    # Per-intent report table
    report = res["report"]
    rows = []
    for cls in res["classes"]:
        if cls in report:
            rows.append({
                "Intent": cls,
                "Precision": f"{report[cls]['precision']:.3f}",
                "Recall":    f"{report[cls]['recall']:.3f}",
                "F1 Score":  f"{report[cls]['f1-score']:.3f}",
                "Support":   int(report[cls]["support"]),
            })
    st.markdown("**Per-Intent Classification Report**")
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    st.markdown("---")
    # Export model
    col_save1, col_save2 = st.columns(2)
    with col_save1:
        if st.button("💾 Save Model to Disk", use_container_width=True):
            path = save_model(res, "models/nlu_model.joblib")
            st.success(f"✅ Model saved to `{path}`")
    with col_save2:
        import pickle, io
        buf = io.BytesIO()
        import joblib
        joblib.dump({"pipeline": res["pipeline"], "label_encoder": res["label_encoder"],
                     "classes": res["classes"], "algorithm": res["algorithm"]}, buf)
        buf.seek(0)
        st.download_button("⬇️ Download Model (.joblib)", data=buf,
                           file_name="nlu_model.joblib", use_container_width=True)
