"""
BotTrainer Chart Utilities
Plotly-based visualization helpers for Streamlit pages.
"""

import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import pandas as pd


INTENT_PALETTE = [
    "#00B4D8", "#7B2FBE", "#06D6A0", "#FF6B6B",
    "#FFD166", "#118AB2", "#EF476F", "#26C485",
    "#F4A261", "#A8DADC", "#457B9D", "#E63946"
]

LAYOUT_DEFAULTS = dict(
    paper_bgcolor="#0E1117",
    plot_bgcolor="#0E1117",
    font=dict(color="#FAFAFA", family="monospace"),
    margin=dict(l=30, r=30, t=50, b=30),
)


def intent_distribution_chart(intent_counts: dict) -> go.Figure:
    intents = list(intent_counts.keys())
    counts = list(intent_counts.values())
    colors = INTENT_PALETTE[:len(intents)]
    fig = go.Figure(go.Bar(
        x=intents, y=counts, marker_color=colors,
        text=counts, textposition="outside",
        marker_line_color="rgba(255,255,255,0.1)", marker_line_width=1,
    ))
    fig.update_layout(
        title="Intent Distribution", xaxis_title="Intent", yaxis_title="Sample Count",
        xaxis_tickangle=-30, **LAYOUT_DEFAULTS
    )
    fig.update_xaxes(gridcolor="#1E2A3A", zerolinecolor="#1E2A3A")
    fig.update_yaxes(gridcolor="#1E2A3A", zerolinecolor="#1E2A3A")
    return fig


def confusion_matrix_chart(cm: np.ndarray, labels: list) -> go.Figure:
    # Normalize for color intensity
    cm_norm = cm.astype(float) / (cm.sum(axis=1, keepdims=True) + 1e-9)
    text = [[f"{cm[i][j]}<br>({cm_norm[i][j]*100:.0f}%)" for j in range(len(labels))]
            for i in range(len(labels))]
    fig = go.Figure(go.Heatmap(
        z=cm_norm, x=labels, y=labels,
        text=text, texttemplate="%{text}",
        colorscale="Blues", showscale=True,
        hoverongaps=False,
        colorbar=dict(tickfont=dict(color="#FAFAFA")),
    ))
    fig.update_layout(
        title="Confusion Matrix",
        xaxis_title="Predicted", yaxis_title="Actual",
        xaxis_tickangle=-30,
        **LAYOUT_DEFAULTS
    )
    return fig


def per_intent_metrics_chart(report: dict, classes: list) -> go.Figure:
    precision = [report[c]["precision"] for c in classes if c in report]
    recall    = [report[c]["recall"]    for c in classes if c in report]
    f1        = [report[c]["f1-score"]  for c in classes if c in report]
    valid_classes = [c for c in classes if c in report]

    fig = go.Figure()
    for name, vals, color in [("Precision", precision, "#00B4D8"), ("Recall", recall, "#06D6A0"), ("F1 Score", f1, "#FFD166")]:
        fig.add_trace(go.Bar(name=name, x=valid_classes, y=vals, marker_color=color,
                             text=[f"{v:.2f}" for v in vals], textposition="outside"))
    fig.update_layout(
        title="Per-Intent Metrics", barmode="group",
        yaxis=dict(range=[0, 1.15]), xaxis_tickangle=-30,
        **LAYOUT_DEFAULTS
    )
    fig.update_xaxes(gridcolor="#1E2A3A")
    fig.update_yaxes(gridcolor="#1E2A3A")
    return fig


def radar_chart(report: dict, classes: list) -> go.Figure:
    valid = [c for c in classes if c in report]
    f1_scores = [report[c]["f1-score"] for c in valid]
    # Close the radar loop
    categories = valid + [valid[0]]
    values = f1_scores + [f1_scores[0]]
    fig = go.Figure(go.Scatterpolar(
        r=values, theta=categories, fill="toself",
        line_color="#00B4D8", fillcolor="rgba(0,180,216,0.2)",
        name="F1 Score"
    ))
    fig.update_layout(
        title="F1 Score Radar",
        polar=dict(
            bgcolor="#0E1117",
            radialaxis=dict(visible=True, range=[0, 1], gridcolor="#1E2A3A", color="#FAFAFA"),
            angularaxis=dict(gridcolor="#1E2A3A", color="#FAFAFA"),
        ),
        **LAYOUT_DEFAULTS
    )
    return fig


def cv_scores_chart(cv_scores: np.ndarray) -> go.Figure:
    folds = [f"Fold {i+1}" for i in range(len(cv_scores))]
    mean = cv_scores.mean()
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=folds, y=cv_scores,
        marker_color=["#06D6A0" if s >= mean else "#FF6B6B" for s in cv_scores],
        text=[f"{s:.3f}" for s in cv_scores], textposition="outside",
        name="CV Score"
    ))
    fig.add_hline(y=mean, line_dash="dash", line_color="#FFD166",
                  annotation_text=f"Mean={mean:.3f}", annotation_font_color="#FFD166")
    fig.update_layout(
        title="5-Fold Cross Validation Scores",
        yaxis=dict(range=[0, 1.1]),
        **LAYOUT_DEFAULTS
    )
    fig.update_yaxes(gridcolor="#1E2A3A")
    return fig


def algorithm_comparison_chart(compare_df: pd.DataFrame) -> go.Figure:
    metrics = ["Accuracy", "Precision", "Recall", "F1 Score"]
    fig = go.Figure()
    for i, metric in enumerate(metrics):
        if metric in compare_df.columns:
            fig.add_trace(go.Bar(
                name=metric,
                x=compare_df["Algorithm"],
                y=compare_df[metric],
                marker_color=INTENT_PALETTE[i],
                text=[f"{v:.3f}" for v in compare_df[metric]],
                textposition="outside",
            ))
    fig.update_layout(
        title="Algorithm Comparison",
        barmode="group", yaxis=dict(range=[0, 1.15]),
        xaxis_tickangle=-20,
        **LAYOUT_DEFAULTS
    )
    fig.update_yaxes(gridcolor="#1E2A3A")
    return fig


def confidence_distribution_chart(predictions_df: pd.DataFrame) -> go.Figure:
    correct = predictions_df[predictions_df["correct"]]["confidence"].dropna()
    wrong   = predictions_df[~predictions_df["correct"]]["confidence"].dropna()
    fig = go.Figure()
    if len(correct):
        fig.add_trace(go.Histogram(x=correct, name="Correct", marker_color="#06D6A0",
                                   opacity=0.75, nbinsx=20))
    if len(wrong):
        fig.add_trace(go.Histogram(x=wrong, name="Incorrect", marker_color="#FF6B6B",
                                   opacity=0.75, nbinsx=20))
    fig.update_layout(
        title="Confidence Distribution",
        barmode="overlay", xaxis_title="Confidence", yaxis_title="Count",
        **LAYOUT_DEFAULTS
    )
    fig.update_xaxes(gridcolor="#1E2A3A")
    fig.update_yaxes(gridcolor="#1E2A3A")
    return fig


def confidence_bar(confidence: float, intent: str) -> go.Figure:
    color = "#06D6A0" if confidence > 0.7 else "#FFD166" if confidence > 0.4 else "#FF6B6B"
    fig = go.Figure(go.Bar(
        x=[confidence], y=[intent], orientation="h",
        marker_color=color, text=f"{confidence*100:.1f}%", textposition="outside",
    ))
    fig.update_layout(
        height=80, xaxis=dict(range=[0, 1.15]),
        margin=dict(l=0, r=40, t=0, b=0),
        **LAYOUT_DEFAULTS
    )
    return fig


def all_intents_chart(all_intents: list) -> go.Figure:
    intents = [x["intent"] for x in all_intents][::-1]
    confs   = [x["confidence"] for x in all_intents][::-1]
    colors  = ["#06D6A0" if c == max(confs) else "#1E2A3A" for c in confs]
    fig = go.Figure(go.Bar(
        x=confs, y=intents, orientation="h",
        marker_color=colors,
        text=[f"{c*100:.1f}%" for c in confs], textposition="outside",
    ))
    fig.update_layout(
        title="All Intent Scores", xaxis=dict(range=[0, 1.2]),
        xaxis_title="Confidence",
        height=max(200, len(intents) * 40),
        **LAYOUT_DEFAULTS
    )
    fig.update_xaxes(gridcolor="#1E2A3A")
    return fig
