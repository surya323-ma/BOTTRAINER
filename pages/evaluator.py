"""BotTrainer — Evaluator page"""
import streamlit as st
import pandas as pd
import numpy as np
from utils.session import init_session, confusion_matrix_fig, bar_chart_fig


def render():
    init_session()
    st.markdown("# Model Evaluator")
    st.markdown(
        "<div style='color:#7a8299;font-size:0.9rem;margin-bottom:1.5rem;'>"
        "Deep-dive into model performance: confusion matrix, per-class metrics, and error analysis."
        "</div>",
        unsafe_allow_html=True,
    )

    result = st.session_state.get("train_result")
    if not result:
        st.warning("⚠️ No trained model yet. Go to **Model Trainer** to train one.")
        return

    m = result["metrics"]
    classes = m["classes"]
    y_te = result["y_te"]
    y_pred = result["y_pred"]

    # ── Summary KPIs ─────────────────────────────────────────────
    st.markdown("### Overall Metrics")
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Accuracy",       f"{m['accuracy']*100:.1f}%")
    k2.metric("Macro F1",       f"{m['macro_f1']:.4f}")
    k3.metric("Macro Precision",f"{m['macro_precision']:.4f}")
    k4.metric("Macro Recall",   f"{m['macro_recall']:.4f}")

    st.markdown("---")

    # ── Confusion Matrix ─────────────────────────────────────────
    tab1, tab2, tab3, tab4 = st.tabs(
        ["🔲  Confusion Matrix", "📊  Per-class Metrics", "❌  Error Analysis", "📋  Classification Report"]
    )

    with tab1:
        st.markdown("### Confusion Matrix")
        fig = confusion_matrix_fig(m["confusion_matrix"], classes)
        if fig:
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.write("(Install plotly for interactive charts)")
            cm = np.array(m["confusion_matrix"])
            st.dataframe(pd.DataFrame(cm, index=classes, columns=classes))

    with tab2:
        st.markdown("### Per-class Metrics")
        pc = m["per_class"]
        prec_vals = [pc[c]["precision"] for c in classes if c in pc]
        rec_vals  = [pc[c]["recall"]    for c in classes if c in pc]
        f1_vals   = [pc[c]["f1"]        for c in classes if c in pc]

        try:
            import plotly.graph_objects as go
            fig = go.Figure()
            fig.add_trace(go.Bar(x=classes, y=prec_vals, name="Precision", marker_color="#00e5a0"))
            fig.add_trace(go.Bar(x=classes, y=rec_vals,  name="Recall",    marker_color="#7c6af7"))
            fig.add_trace(go.Bar(x=classes, y=f1_vals,   name="F1",        marker_color="#f5a623"))
            fig.update_layout(
                barmode="group",
                paper_bgcolor="#161922", plot_bgcolor="#161922",
                font=dict(color="#e8ecf4", family="DM Sans", size=12),
                yaxis=dict(range=[0, 1.05], gridcolor="#252a35"),
                xaxis=dict(gridcolor="#252a35"),
                legend=dict(bgcolor="#161922"),
                height=350, margin=dict(l=10, r=10, t=10, b=10),
            )
            st.plotly_chart(fig, use_container_width=True)
        except ImportError:
            pass

        # Table
        rows = []
        for c in classes:
            if c in pc:
                v = pc[c]
                rows.append({
                    "Intent": c,
                    "Precision": f"{v['precision']:.4f}",
                    "Recall":    f"{v['recall']:.4f}",
                    "F1 Score":  f"{v['f1']:.4f}",
                    "Support":   v["support"],
                })
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    with tab3:
        st.markdown("### Error Analysis")
        st.markdown("Examples where the model predicted the **wrong** intent.")

        errors = [
            {"True Intent": t, "Predicted": p, "Text": text}
            for t, p, text in zip(y_te, y_pred, result.get("X_te_texts", [""] * len(y_te)))
            if t != p
        ]

        if not errors:
            # Reconstruct from y_te / y_pred only
            errors = [
                {"True Intent": t, "Predicted": p, "Text": "(text not available)"}
                for t, p in zip(y_te, y_pred)
                if t != p
            ]

        if errors:
            err_df = pd.DataFrame(errors)
            st.dataframe(err_df, use_container_width=True, hide_index=True)

            # Most-confused pairs
            st.markdown("#### Most Confused Intent Pairs")
            pairs: dict[tuple, int] = {}
            for e in errors:
                key = (e["True Intent"], e["Predicted"])
                pairs[key] = pairs.get(key, 0) + 1
            sorted_pairs = sorted(pairs.items(), key=lambda x: -x[1])[:10]
            pair_df = pd.DataFrame(
                [{"True": k[0], "Predicted": k[1], "Count": v} for k, v in sorted_pairs]
            )
            st.dataframe(pair_df, use_container_width=True, hide_index=True)
        else:
            st.success("🎉 No errors on the test set!")

    with tab4:
        st.markdown("### Full Classification Report")

        report_rows = []
        for c in classes:
            if c in pc:
                v = pc[c]
                report_rows.append({
                    "Class": c,
                    "Precision": round(v["precision"], 4),
                    "Recall":    round(v["recall"],    4),
                    "F1-Score":  round(v["f1"],        4),
                    "Support":   v["support"],
                })
        # Averages
        report_rows.append({
            "Class": "— macro avg —",
            "Precision": m["macro_precision"],
            "Recall":    m["macro_recall"],
            "F1-Score":  m["macro_f1"],
            "Support":   len(y_te),
        })
        report_rows.append({
            "Class": "— accuracy —",
            "Precision": "—", "Recall": "—",
            "F1-Score":  round(m["accuracy"], 4),
            "Support":   len(y_te),
        })

        st.dataframe(pd.DataFrame(report_rows), use_container_width=True, hide_index=True)

        # Export report
        report_str = "Class,Precision,Recall,F1-Score,Support\n"
        for row in report_rows:
            report_str += f"{row['Class']},{row['Precision']},{row['Recall']},{row['F1-Score']},{row['Support']}\n"

        st.download_button(
            "⬇️ Export Report CSV",
            data=report_str,
            file_name="bottrainer_eval_report.csv",
            mime="text/csv",
        )
