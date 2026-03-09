"""BotTrainer — Model Trainer page"""
import streamlit as st
from utils.nlu_core import train_model, cross_validate, CLASSIFIERS
from utils.session import init_session, register_model


def render():
    init_session()
    st.markdown("# Model Trainer")
    st.markdown(
        "<div style='color:#7a8299;font-size:0.9rem;margin-bottom:1.5rem;'>"
        "Configure and train NLU intent classifiers."
        "</div>",
        unsafe_allow_html=True,
    )

    ds = st.session_state.get("dataset")
    if not ds:
        st.warning("⚠️ No dataset loaded. Please go to **Dataset Manager** first.")
        return

    # ── Config panel ─────────────────────────────────────────────
    with st.container():
        st.markdown("### ⚙️ Training Configuration")
        col_left, col_right = st.columns(2)

        with col_left:
            st.markdown("**Classifier**")
            model_name = st.selectbox("Classifier", list(CLASSIFIERS.keys()), label_visibility="collapsed")

            st.markdown("**Test Split Size**")
            test_size = st.slider("", 0.1, 0.4, 0.2, 0.05, label_visibility="collapsed",
                                  help="Fraction of data held out for testing")

            st.markdown("**TF-IDF Max Features**")
            max_features = st.slider("", 500, 5000, 2000, 250, label_visibility="collapsed")

        with col_right:
            st.markdown("**N-gram Range**")
            ngram_min, ngram_max = st.select_slider(
                "", options=[1, 2, 3], value=(1, 2), label_visibility="collapsed"
            )

            # Classifier-specific params
            clf_params = {}
            if model_name == "Naive Bayes":
                st.markdown("**Smoothing α**")
                clf_params["alpha"] = st.slider("", 0.1, 5.0, 1.0, 0.1, label_visibility="collapsed")
            elif model_name == "Linear SVM":
                st.markdown("**Regularisation C**")
                clf_params["C"] = st.slider("", 0.1, 10.0, 1.0, 0.1, label_visibility="collapsed")
                st.markdown("**Max Iterations**")
                clf_params["max_iter"] = st.slider("", 50, 500, 200, 25, label_visibility="collapsed")
            elif model_name == "k-NN":
                st.markdown("**k Neighbours**")
                clf_params["k"] = st.slider("", 1, 15, 5, 1, label_visibility="collapsed")

        # Cross-validation option
        st.markdown("---")
        do_cv = st.checkbox("Run cross-validation (5-fold) in addition to train/test split")

    # ── Train button ──────────────────────────────────────────────
    st.markdown("")
    if st.button("🚀 Train Model", use_container_width=True):
        with st.spinner("Training…"):
            try:
                result = train_model(
                    dataset=ds,
                    model_name=model_name,
                    ngram_range=(ngram_min, ngram_max),
                    max_features=max_features,
                    test_size=test_size,
                    **clf_params,
                )
                st.session_state.train_result = result
                entry = register_model(result, ds.stats, model_name)
                st.session_state.active_pipeline = result["pipeline"]
                st.session_state.active_model_id = entry.model_id

                if do_cv:
                    with st.spinner("Cross-validating…"):
                        cv = cross_validate(
                            ds, model_name,
                            n_folds=5,
                            vec_params={"ngram_range": (ngram_min, ngram_max), "max_features": max_features},
                            clf_params=clf_params,
                        )
                        st.session_state.cv_result = cv
                else:
                    st.session_state.cv_result = None

                st.success(f"✅ Model `{entry.model_id}` trained in {result['train_time']:.3f}s")
            except Exception as e:
                st.error(f"Training failed: {e}")
                import traceback; st.code(traceback.format_exc())

    # ── Results ───────────────────────────────────────────────────
    result = st.session_state.get("train_result")
    if result:
        st.markdown("---")
        st.markdown("### 📈 Training Results")

        m = result["metrics"]
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Accuracy",      f"{m['accuracy']*100:.1f}%")
        c2.metric("Macro F1",      f"{m['macro_f1']:.4f}")
        c3.metric("Macro Prec.",   f"{m['macro_precision']:.4f}")
        c4.metric("Macro Recall",  f"{m['macro_recall']:.4f}")
        c5.metric("Train Time",    f"{result['train_time']*1000:.0f}ms")

        # Per-class breakdown
        st.markdown("#### Per-class Metrics")
        pc = m["per_class"]
        import pandas as pd
        rows = []
        for cls, v in pc.items():
            rows.append({
                "Intent": cls,
                "Precision": f"{v['precision']:.4f}",
                "Recall":    f"{v['recall']:.4f}",
                "F1 Score":  f"{v['f1']:.4f}",
                "Support":   v["support"],
            })
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

        # Cross-validation
        cv = st.session_state.get("cv_result")
        if cv:
            st.markdown("#### Cross-Validation (5-fold)")
            r1, r2, r3, r4 = st.columns(4)
            r1.metric("Mean Accuracy", f"{cv['mean_accuracy']*100:.1f}%")
            r2.metric("Std Accuracy",  f"±{cv['std_accuracy']*100:.1f}%")
            r3.metric("Mean F1",       f"{cv['mean_f1']:.4f}")
            r4.metric("Std F1",        f"±{cv['std_f1']:.4f}")

            try:
                import plotly.graph_objects as go
                fold_labels = [f"Fold {i+1}" for i in range(len(cv["fold_accuracies"]))]
                fig = go.Figure()
                fig.add_trace(go.Bar(x=fold_labels, y=cv["fold_accuracies"],
                                     name="Accuracy", marker_color="#00e5a0"))
                fig.add_trace(go.Bar(x=fold_labels, y=cv["fold_f1s"],
                                     name="Macro F1", marker_color="#7c6af7"))
                fig.update_layout(
                    barmode="group",
                    paper_bgcolor="#161922", plot_bgcolor="#161922",
                    font=dict(color="#e8ecf4", family="DM Sans", size=12),
                    yaxis=dict(range=[0, 1.1], gridcolor="#252a35"),
                    xaxis=dict(gridcolor="#252a35"),
                    height=300, margin=dict(l=10, r=10, t=10, b=10),
                    legend=dict(bgcolor="#161922"),
                )
                st.plotly_chart(fig, use_container_width=True)
            except ImportError:
                st.write(cv)

        # Top-N vocabulary features
        pipeline = result["pipeline"]
        vocab = pipeline.vectorizer.vocab_
        idf = pipeline.vectorizer.idf_
        if vocab and idf is not None:
            import numpy as np
            top_n = 20
            top_idx = idf.argsort()[-top_n:][::-1]
            inv_vocab = {v: k for k, v in vocab.items()}
            top_terms = [(inv_vocab[i], float(idf[i])) for i in top_idx if i in inv_vocab]

            st.markdown("#### Top TF-IDF Features")
            try:
                import plotly.graph_objects as go
                terms = [t[0] for t in top_terms]
                scores = [t[1] for t in top_terms]
                fig = go.Figure(go.Bar(
                    x=scores, y=terms, orientation="h",
                    marker_color="#7c6af7",
                    text=[f"{s:.2f}" for s in scores], textposition="outside",
                ))
                fig.update_layout(
                    paper_bgcolor="#161922", plot_bgcolor="#161922",
                    font=dict(color="#e8ecf4", family="DM Sans", size=11),
                    xaxis=dict(gridcolor="#252a35"),
                    yaxis=dict(autorange="reversed"),
                    height=420, margin=dict(l=10, r=10, t=10, b=10),
                )
                st.plotly_chart(fig, use_container_width=True)
            except ImportError:
                st.write(dict(top_terms))
