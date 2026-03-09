"""
BotTrainer — Session State & Model Registry helpers
"""
from __future__ import annotations
import json
import time
import pickle
import base64
from datetime import datetime
from dataclasses import dataclass, field, asdict
from typing import Any

import streamlit as st

# ─────────────────────────────────────────────────────────────────
#  Model Registry (stored in session state)
# ─────────────────────────────────────────────────────────────────

@dataclass
class ModelEntry:
    model_id: str
    model_name: str
    accuracy: float
    macro_f1: float
    train_samples: int
    test_samples: int
    num_intents: int
    train_time_s: float
    created_at: str
    tags: list[str] = field(default_factory=list)
    # pipeline stored as base64-pickled bytes
    pipeline_b64: str = ""

    @property
    def score_str(self) -> str:
        return f"{self.accuracy*100:.1f}%"


def init_session():
    """Initialise all required session state keys."""
    defaults = {
        "dataset": None,          # NLUDataset
        "train_result": None,     # dict returned by train_model()
        "model_registry": [],     # list[ModelEntry]
        "active_pipeline": None,  # NLUPipeline for live testing
        "active_model_id": None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def register_model(result: dict, dataset_stats: dict, model_name: str) -> ModelEntry:
    pipeline = result["pipeline"]
    metrics  = result["metrics"]
    mid = f"model_{int(time.time()*1000) % 1_000_000:06d}"

    entry = ModelEntry(
        model_id=mid,
        model_name=model_name,
        accuracy=metrics["accuracy"],
        macro_f1=metrics["macro_f1"],
        train_samples=pipeline.metadata.get("train_samples", 0),
        test_samples=pipeline.metadata.get("test_samples", 0),
        num_intents=dataset_stats.get("num_intents", 0),
        train_time_s=result["train_time"],
        created_at=datetime.now().strftime("%Y-%m-%d %H:%M"),
        pipeline_b64=base64.b64encode(pickle.dumps(pipeline)).decode(),
    )
    st.session_state.model_registry.append(entry)
    return entry


def get_pipeline(model_id: str):
    for entry in st.session_state.model_registry:
        if entry.model_id == model_id:
            return pickle.loads(base64.b64decode(entry.pipeline_b64))
    return None


# ─────────────────────────────────────────────────────────────────
#  Colour helpers
# ─────────────────────────────────────────────────────────────────

def score_color(val: float) -> str:
    if val >= 0.9:  return "#00e5a0"
    if val >= 0.75: return "#f5a623"
    return "#e84040"


def badge(text: str, kind: str = "green") -> str:
    return f'<span class="badge badge-{kind}">{text}</span>'


# ─────────────────────────────────────────────────────────────────
#  Charting helpers (pure Python / plotly-free — return dicts)
# ─────────────────────────────────────────────────────────────────

def confusion_matrix_fig(cm_data: list[list[int]], classes: list[str]):
    """Return a plotly figure for the confusion matrix."""
    try:
        import plotly.graph_objects as go

        cm = [[cm_data[i][j] for j in range(len(classes))] for i in range(len(classes))]
        # Normalise by row
        cm_norm = []
        for row in cm:
            s = sum(row) or 1
            cm_norm.append([v / s for v in row])

        text = [[f"{cm[i][j]}<br>({cm_norm[i][j]*100:.0f}%)" for j in range(len(classes))]
                for i in range(len(classes))]

        fig = go.Figure(go.Heatmap(
            z=cm_norm,
            x=classes,
            y=classes,
            text=text,
            texttemplate="%{text}",
            colorscale=[[0, "#0d0f14"], [0.5, "#252a35"], [1.0, "#00e5a0"]],
            showscale=False,
        ))
        fig.update_layout(
            xaxis_title="Predicted",
            yaxis_title="Actual",
            paper_bgcolor="#161922",
            plot_bgcolor="#161922",
            font=dict(color="#e8ecf4", family="Space Mono, monospace", size=11),
            height=420,
            margin=dict(l=10, r=10, t=10, b=10),
        )
        fig.update_xaxes(tickangle=-30)
        return fig
    except ImportError:
        return None


def bar_chart_fig(labels: list[str], values: list[float], title: str = "",
                  color: str = "#00e5a0"):
    try:
        import plotly.graph_objects as go
        fig = go.Figure(go.Bar(
            x=labels, y=values,
            marker_color=color,
            text=[f"{v:.3f}" for v in values],
            textposition="outside",
        ))
        fig.update_layout(
            title=dict(text=title, font=dict(color="#e8ecf4", family="Space Mono", size=13)),
            paper_bgcolor="#161922",
            plot_bgcolor="#161922",
            font=dict(color="#e8ecf4", family="DM Sans, sans-serif", size=12),
            yaxis=dict(range=[0, min(max(values) * 1.2, 1.05)] if values else [0, 1],
                       gridcolor="#252a35"),
            xaxis=dict(gridcolor="#252a35"),
            height=320,
            margin=dict(l=10, r=10, t=40, b=10),
        )
        return fig
    except ImportError:
        return None
