"""
BotTrainer NLU Engine
Core ML utilities: preprocessing, training, evaluation, entity extraction
"""

import re
import json
import string
import joblib
import numpy as np
import pandas as pd
from pathlib import Path

from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    precision_recall_fscore_support
)
from sklearn.preprocessing import LabelEncoder


# ─── Text Preprocessing ────────────────────────────────────────────────────────

STOPWORDS = {
    "a", "an", "the", "is", "it", "in", "on", "at", "to", "for", "of",
    "and", "or", "but", "with", "my", "me", "i", "you", "we", "they",
    "this", "that", "are", "was", "be", "do", "did", "will", "can",
    "please", "some", "any", "all", "there", "from", "up", "out", "so"
}


def preprocess_text(text: str, remove_stopwords: bool = False) -> str:
    """Lowercase, strip punctuation, optionally remove stopwords."""
    text = text.lower().strip()
    text = re.sub(r"[^\w\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    if remove_stopwords:
        tokens = [t for t in text.split() if t not in STOPWORDS]
        text = " ".join(tokens)
    return text


def extract_entities(text: str) -> list[dict]:
    """Rule-based entity extraction using regex patterns."""
    entities = []
    patterns = [
        ("DATE",      r"\b(today|tomorrow|yesterday|monday|tuesday|wednesday|thursday|friday|saturday|sunday|next\s+\w+|this\s+\w+|\d{1,2}[\/\-]\d{1,2}(?:[\/\-]\d{2,4})?)\b"),
        ("TIME",      r"\b(\d{1,2}:\d{2}(?:\s?[ap]m)?|\d{1,2}\s?(?:am|pm)|midnight|noon)\b"),
        ("DURATION",  r"\b(\d+\s+(?:second|minute|hour|day|week|month|year)s?)\b"),
        ("NUMBER",    r"\b(\d+(?:\.\d+)?)\b"),
        ("PHONE",     r"\b(\+?1?\s?\(?\d{3}\)?[\s.\-]?\d{3}[\s.\-]?\d{4})\b"),
        ("EMAIL",     r"\b[a-z0-9._%+\-]+@[a-z0-9.\-]+\.[a-z]{2,}\b"),
        ("CURRENCY",  r"\$\d+(?:\.\d{2})?|\b\d+\s?(?:dollars?|euros?|pounds?)\b"),
        ("LOCATION",  r"\b(new york|london|paris|tokyo|berlin|sydney|chicago|los angeles|san francisco|beijing|mumbai|dubai|miami|toronto)\b"),
    ]
    for entity_type, pattern in patterns:
        for match in re.finditer(pattern, text.lower()):
            entities.append({
                "type": entity_type,
                "value": match.group(0),
                "start": match.start(),
                "end": match.end()
            })
    entities.sort(key=lambda e: e["start"])
    return entities


# ─── Dataset Utilities ─────────────────────────────────────────────────────────

def load_dataset(path: str) -> pd.DataFrame:
    """Load dataset from JSON or CSV file."""
    path = Path(path)
    if path.suffix == ".json":
        with open(path) as f:
            data = json.load(f)
        df = pd.DataFrame(data)
    elif path.suffix == ".csv":
        df = pd.read_csv(path)
    else:
        raise ValueError(f"Unsupported file type: {path.suffix}")
    if "text" not in df.columns or "intent" not in df.columns:
        raise ValueError("Dataset must have 'text' and 'intent' columns.")
    return df[["text", "intent"]].dropna()


def dataset_stats(df: pd.DataFrame) -> dict:
    """Compute summary statistics for the dataset."""
    intent_counts = df["intent"].value_counts()
    return {
        "total_samples": len(df),
        "num_intents": df["intent"].nunique(),
        "intents": df["intent"].unique().tolist(),
        "intent_counts": intent_counts.to_dict(),
        "avg_samples_per_intent": intent_counts.mean(),
        "min_samples_per_intent": intent_counts.min(),
        "max_samples_per_intent": intent_counts.max(),
        "avg_text_length": df["text"].str.len().mean(),
        "avg_word_count": df["text"].str.split().str.len().mean(),
        "imbalance_ratio": intent_counts.max() / intent_counts.min() if intent_counts.min() > 0 else 0,
    }


# ─── Model Training ────────────────────────────────────────────────────────────

ALGORITHMS = {
    "Logistic Regression": LogisticRegression(max_iter=1000, C=1.0, solver="lbfgs"),
    "Support Vector Machine": SVC(kernel="linear", C=1.0, probability=True),
    "Naive Bayes": MultinomialNB(alpha=1.0),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
    "Gradient Boosting": GradientBoostingClassifier(n_estimators=100, random_state=42),
}


def build_pipeline(algorithm_name: str, ngram_range: tuple = (1, 2),
                   max_features: int = 5000, remove_stopwords: bool = False) -> Pipeline:
    """Build a sklearn Pipeline: TF-IDF → Classifier."""
    from sklearn.preprocessing import FunctionTransformer
    preprocessor = FunctionTransformer(
        lambda texts: [preprocess_text(t, remove_stopwords) for t in texts]
    )
    tfidf = TfidfVectorizer(
        ngram_range=ngram_range,
        max_features=max_features,
        sublinear_tf=True,
        analyzer="word",
    )
    clf = ALGORITHMS[algorithm_name]
    return Pipeline([
        ("preprocessor", preprocessor),
        ("tfidf", tfidf),
        ("classifier", clf),
    ])


def train_model(df: pd.DataFrame, algorithm: str = "Logistic Regression",
                test_size: float = 0.2, ngram_range: tuple = (1, 2),
                max_features: int = 5000, remove_stopwords: bool = False,
                random_state: int = 42) -> dict:
    """
    Train NLU intent classifier and return full results.
    Returns: dict with model, metrics, split info, label_encoder
    """
    X = df["text"].tolist()
    y = df["intent"].tolist()

    le = LabelEncoder()
    y_enc = le.fit_transform(y)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y_enc, test_size=test_size, random_state=random_state, stratify=y_enc
    )

    pipeline = build_pipeline(algorithm, ngram_range, max_features, remove_stopwords)
    pipeline.fit(X_train, y_train)

    # Predictions
    y_pred = pipeline.predict(X_test)
    y_prob = pipeline.predict_proba(X_test) if hasattr(pipeline["classifier"], "predict_proba") else None

    # Metrics
    accuracy = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred, target_names=le.classes_, output_dict=True)
    cm = confusion_matrix(y_test, y_pred)

    # Cross-val
    cv_scores = cross_val_score(pipeline, X, y_enc, cv=5, scoring="accuracy")

    # Per-sample predictions for inspection
    predictions_df = pd.DataFrame({
        "text": [X_test[i] for i in range(len(X_test))],
        "actual": le.inverse_transform(y_test),
        "predicted": le.inverse_transform(y_pred),
        "correct": y_test == y_pred,
        "confidence": [float(np.max(y_prob[i])) if y_prob is not None else None for i in range(len(y_pred))]
    })

    return {
        "pipeline": pipeline,
        "label_encoder": le,
        "accuracy": accuracy,
        "cv_scores": cv_scores,
        "cv_mean": cv_scores.mean(),
        "cv_std": cv_scores.std(),
        "report": report,
        "confusion_matrix": cm,
        "predictions_df": predictions_df,
        "train_size": len(X_train),
        "test_size": len(X_test),
        "classes": le.classes_.tolist(),
        "algorithm": algorithm,
    }


def predict_intent(pipeline, label_encoder, text: str) -> dict:
    """Run inference on a single text input."""
    preprocessed = preprocess_text(text)
    pred_idx = pipeline.predict([text])[0]
    intent = label_encoder.inverse_transform([pred_idx])[0]

    proba = None
    all_intents = []
    if hasattr(pipeline["classifier"], "predict_proba"):
        proba = pipeline.predict_proba([text])[0]
        all_intents = sorted(
            [{"intent": label_encoder.classes_[i], "confidence": float(proba[i])}
             for i in range(len(proba))],
            key=lambda x: x["confidence"], reverse=True
        )

    return {
        "text": text,
        "preprocessed": preprocessed,
        "intent": intent,
        "confidence": float(np.max(proba)) if proba is not None else 1.0,
        "all_intents": all_intents,
        "entities": extract_entities(text),
    }


def save_model(result: dict, path: str = "models/nlu_model.joblib"):
    """Save trained pipeline and label encoder to disk."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({
        "pipeline": result["pipeline"],
        "label_encoder": result["label_encoder"],
        "classes": result["classes"],
        "algorithm": result["algorithm"],
    }, path)
    return path


def load_model(path: str = "models/nlu_model.joblib") -> dict:
    """Load model from disk."""
    return joblib.load(path)


def compare_algorithms(df: pd.DataFrame, test_size: float = 0.2) -> pd.DataFrame:
    """Train and evaluate all algorithms, return comparison DataFrame."""
    results = []
    X = df["text"].tolist()
    y = df["intent"].tolist()
    le = LabelEncoder()
    y_enc = le.fit_transform(y)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_enc, test_size=test_size, random_state=42, stratify=y_enc
    )
    for name in ALGORITHMS:
        try:
            pipeline = build_pipeline(name)
            pipeline.fit(X_train, y_train)
            y_pred = pipeline.predict(X_test)
            acc = accuracy_score(y_test, y_pred)
            p, r, f1, _ = precision_recall_fscore_support(y_test, y_pred, average="weighted")
            cv = cross_val_score(pipeline, X, y_enc, cv=3, scoring="accuracy")
            results.append({
                "Algorithm": name,
                "Accuracy": round(acc, 4),
                "Precision": round(p, 4),
                "Recall": round(r, 4),
                "F1 Score": round(f1, 4),
                "CV Mean": round(cv.mean(), 4),
                "CV Std": round(cv.std(), 4),
            })
        except Exception as e:
            results.append({"Algorithm": name, "Error": str(e)})
    return pd.DataFrame(results)
