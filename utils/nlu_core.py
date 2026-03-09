"""
BotTrainer — NLU Core Module
Feature extraction, model training, prediction, and evaluation utilities.
"""
from __future__ import annotations

import json
import re
import time
from pathlib import Path
from dataclasses import dataclass, field
from typing import Any

import numpy as np


# ─────────────────────────────────────────────────────────────────
#  Data structures
# ─────────────────────────────────────────────────────────────────

@dataclass
class TrainingExample:
    text: str
    intent: str
    entities: list[dict] = field(default_factory=list)


@dataclass
class NLUDataset:
    examples: list[TrainingExample] = field(default_factory=list)
    intents: list[str] = field(default_factory=list)
    entities: list[str] = field(default_factory=list)

    @classmethod
    def from_json(cls, path: str | Path) -> "NLUDataset":
        data = json.loads(Path(path).read_text())
        ds = cls()
        for intent_block in data.get("intents", []):
            intent_name = intent_block["intent"]
            if intent_name not in ds.intents:
                ds.intents.append(intent_name)
            for text in intent_block["examples"]:
                ds.examples.append(TrainingExample(text=text, intent=intent_name))
        for ent_block in data.get("entities", []):
            ds.entities.append(ent_block["entity"])
        return ds

    @classmethod
    def from_dict(cls, data: dict) -> "NLUDataset":
        ds = cls()
        for intent_block in data.get("intents", []):
            intent_name = intent_block["intent"]
            if intent_name not in ds.intents:
                ds.intents.append(intent_name)
            for text in intent_block["examples"]:
                ds.examples.append(TrainingExample(text=text, intent=intent_name))
        for ent_block in data.get("entities", []):
            ds.entities.append(ent_block["entity"])
        return ds

    def to_arrays(self):
        texts = [e.text for e in self.examples]
        labels = [e.intent for e in self.examples]
        return texts, labels

    @property
    def class_distribution(self) -> dict[str, int]:
        dist: dict[str, int] = {}
        for ex in self.examples:
            dist[ex.intent] = dist.get(ex.intent, 0) + 1
        return dict(sorted(dist.items(), key=lambda x: -x[1]))

    @property
    def stats(self) -> dict:
        texts = [e.text for e in self.examples]
        lengths = [len(t.split()) for t in texts]
        return {
            "total_examples": len(self.examples),
            "num_intents": len(self.intents),
            "num_entities": len(self.entities),
            "avg_words": round(np.mean(lengths), 1) if lengths else 0,
            "min_words": min(lengths) if lengths else 0,
            "max_words": max(lengths) if lengths else 0,
        }


# ─────────────────────────────────────────────────────────────────
#  Simple TF-IDF vectorizer (no external deps beyond numpy)
# ─────────────────────────────────────────────────────────────────

STOPWORDS = {
    "a", "an", "the", "and", "or", "but", "in", "on", "at", "to", "for",
    "of", "with", "by", "from", "is", "it", "i", "me", "my", "you", "your",
    "can", "could", "would", "will", "do", "does", "did", "be", "been",
    "being", "have", "has", "had", "this", "that", "these", "those"
}


def _tokenize(text: str) -> list[str]:
    tokens = re.findall(r"[a-z']+", text.lower())
    return [t for t in tokens if t not in STOPWORDS and len(t) > 1]


class TFIDFVectorizer:
    """Lightweight TF-IDF with n-gram support (no sklearn required)."""

    def __init__(self, ngram_range=(1, 2), max_features=2000):
        self.ngram_range = ngram_range
        self.max_features = max_features
        self.vocab_: dict[str, int] = {}
        self.idf_: np.ndarray | None = None

    def _get_ngrams(self, tokens: list[str]) -> list[str]:
        grams = []
        for n in range(self.ngram_range[0], self.ngram_range[1] + 1):
            grams += [" ".join(tokens[i:i+n]) for i in range(len(tokens)-n+1)]
        return grams

    def fit(self, corpus: list[str]) -> "TFIDFVectorizer":
        tokenized = [self._get_ngrams(_tokenize(d)) for d in corpus]
        # Document frequency
        df: dict[str, int] = {}
        for doc_tokens in tokenized:
            for tok in set(doc_tokens):
                df[tok] = df.get(tok, 0) + 1
        # Select top features by df
        sorted_terms = sorted(df.items(), key=lambda x: -x[1])[:self.max_features]
        self.vocab_ = {term: idx for idx, (term, _) in enumerate(sorted_terms)}
        # IDF
        N = len(corpus)
        self.idf_ = np.array([
            np.log((N + 1) / (df[term] + 1)) + 1
            for term, _ in sorted_terms
        ], dtype=np.float32)
        return self

    def transform(self, corpus: list[str]) -> np.ndarray:
        X = np.zeros((len(corpus), len(self.vocab_)), dtype=np.float32)
        for i, doc in enumerate(corpus):
            tokens = self._get_ngrams(_tokenize(doc))
            tf: dict[str, int] = {}
            for t in tokens:
                if t in self.vocab_:
                    tf[t] = tf.get(t, 0) + 1
            for term, count in tf.items():
                j = self.vocab_[term]
                X[i, j] = (count / max(len(tokens), 1)) * self.idf_[j]
        # L2 norm
        norms = np.linalg.norm(X, axis=1, keepdims=True)
        norms[norms == 0] = 1
        return X / norms

    def fit_transform(self, corpus: list[str]) -> np.ndarray:
        return self.fit(corpus).transform(corpus)


# ─────────────────────────────────────────────────────────────────
#  Classifiers
# ─────────────────────────────────────────────────────────────────

class NaiveBayesClassifier:
    """Multinomial Naive Bayes."""

    def __init__(self, alpha: float = 1.0):
        self.alpha = alpha
        self.classes_: list[str] = []
        self.log_priors_: np.ndarray | None = None
        self.log_likelihoods_: np.ndarray | None = None

    def fit(self, X: np.ndarray, y: list[str]) -> "NaiveBayesClassifier":
        self.classes_ = sorted(set(y))
        n_classes = len(self.classes_)
        n_features = X.shape[1]
        class_idx = {c: i for i, c in enumerate(self.classes_)}

        counts = np.zeros((n_classes, n_features), dtype=np.float64)
        class_counts = np.zeros(n_classes, dtype=np.float64)

        for xi, yi in zip(X, y):
            ci = class_idx[yi]
            counts[ci] += xi
            class_counts[ci] += 1

        self.log_priors_ = np.log(class_counts / class_counts.sum())
        smoothed = counts + self.alpha
        self.log_likelihoods_ = np.log(smoothed / smoothed.sum(axis=1, keepdims=True))
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        log_probs = X @ self.log_likelihoods_.T + self.log_priors_
        # Softmax
        log_probs -= log_probs.max(axis=1, keepdims=True)
        probs = np.exp(log_probs)
        return probs / probs.sum(axis=1, keepdims=True)

    def predict(self, X: np.ndarray) -> list[str]:
        proba = self.predict_proba(X)
        return [self.classes_[i] for i in proba.argmax(axis=1)]


class SVMClassifier:
    """Linear SVM via SGD (Pegasos algorithm)."""

    def __init__(self, C: float = 1.0, max_iter: int = 200, lr: float = 0.01):
        self.C = C
        self.max_iter = max_iter
        self.lr = lr
        self.classes_: list[str] = []
        self.W: np.ndarray | None = None
        self.b: np.ndarray | None = None

    def fit(self, X: np.ndarray, y: list[str]) -> "SVMClassifier":
        self.classes_ = sorted(set(y))
        n_samples, n_features = X.shape
        n_classes = len(self.classes_)
        class_idx = {c: i for i, c in enumerate(self.classes_)}

        self.W = np.zeros((n_classes, n_features))
        self.b = np.zeros(n_classes)
        Y = np.array([class_idx[yi] for yi in y])

        rng = np.random.default_rng(42)
        for _ in range(self.max_iter):
            idx = rng.permutation(n_samples)
            for i in idx:
                xi, yi = X[i], Y[i]
                scores = self.W @ xi + self.b
                scores[yi] += 1
                wrong = scores.argmax()
                if wrong != yi:
                    self.W[yi]  += self.lr * self.C * xi
                    self.W[wrong] -= self.lr * self.C * xi
                    self.b[yi]  += self.lr * self.C
                    self.b[wrong] -= self.lr * self.C
                # L2 regularization
                self.W -= self.lr * self.W
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        scores = X @ self.W.T + self.b
        # Softmax
        scores -= scores.max(axis=1, keepdims=True)
        exp_s = np.exp(scores)
        return exp_s / exp_s.sum(axis=1, keepdims=True)

    def predict(self, X: np.ndarray) -> list[str]:
        return [self.classes_[i] for i in self.predict_proba(X).argmax(axis=1)]


class KNNClassifier:
    """k-Nearest Neighbours (cosine similarity)."""

    def __init__(self, k: int = 5):
        self.k = k
        self.X_train: np.ndarray | None = None
        self.y_train: list[str] = []
        self.classes_: list[str] = []

    def fit(self, X: np.ndarray, y: list[str]) -> "KNNClassifier":
        self.X_train = X.copy()
        self.y_train = list(y)
        self.classes_ = sorted(set(y))
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        # Cosine similarity
        sims = X @ self.X_train.T
        n_classes = len(self.classes_)
        class_idx = {c: i for i, c in enumerate(self.classes_)}
        proba = np.zeros((len(X), n_classes))
        for i, row in enumerate(sims):
            knn_idx = np.argsort(row)[-self.k:]
            for j in knn_idx:
                ci = class_idx[self.y_train[j]]
                proba[i, ci] += row[j]
        row_sums = proba.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1
        return proba / row_sums

    def predict(self, X: np.ndarray) -> list[str]:
        return [self.classes_[i] for i in self.predict_proba(X).argmax(axis=1)]


# ─────────────────────────────────────────────────────────────────
#  NLU Pipeline
# ─────────────────────────────────────────────────────────────────

CLASSIFIERS = {
    "Naive Bayes":  NaiveBayesClassifier,
    "Linear SVM":   SVMClassifier,
    "k-NN":         KNNClassifier,
}


@dataclass
class NLUPipeline:
    vectorizer: TFIDFVectorizer
    classifier: Any
    label_map: dict[str, int]
    classes: list[str]
    metadata: dict = field(default_factory=dict)

    def predict(self, text: str) -> dict:
        vec = self.vectorizer.transform([text])
        proba = self.classifier.predict_proba(vec)[0]
        top_idx = proba.argmax()
        return {
            "intent": self.classes[top_idx],
            "confidence": float(proba[top_idx]),
            "all_scores": {cls: float(p) for cls, p in zip(self.classes, proba)},
        }


# ─────────────────────────────────────────────────────────────────
#  Training
# ─────────────────────────────────────────────────────────────────

def train_model(
    dataset: NLUDataset,
    model_name: str = "Naive Bayes",
    ngram_range: tuple = (1, 2),
    max_features: int = 2000,
    test_size: float = 0.2,
    **clf_kwargs,
) -> dict:
    texts, labels = dataset.to_arrays()
    n = len(texts)

    # Shuffle + split
    rng = np.random.default_rng(42)
    idx = rng.permutation(n)
    split = int(n * (1 - test_size))
    train_idx, test_idx = idx[:split], idx[split:]

    X_all = list(np.array(texts)[idx])
    y_all = list(np.array(labels)[idx])
    X_tr = [texts[i] for i in train_idx]
    y_tr = [labels[i] for i in train_idx]
    X_te = [texts[i] for i in test_idx]
    y_te = [labels[i] for i in test_idx]

    # Vectorise
    vec = TFIDFVectorizer(ngram_range=ngram_range, max_features=max_features)
    X_tr_v = vec.fit_transform(X_tr)
    X_te_v = vec.transform(X_te)

    # Train
    clf_cls = CLASSIFIERS[model_name]
    clf = clf_cls(**clf_kwargs)
    t0 = time.perf_counter()
    clf.fit(X_tr_v, y_tr)
    train_time = time.perf_counter() - t0

    # Evaluate
    y_pred = clf.predict(X_te_v)
    metrics = compute_metrics(y_te, y_pred, dataset.intents)

    pipeline = NLUPipeline(
        vectorizer=vec,
        classifier=clf,
        label_map={c: i for i, c in enumerate(clf.classes_)},
        classes=clf.classes_,
        metadata={
            "model_name": model_name,
            "ngram_range": ngram_range,
            "max_features": max_features,
            "train_samples": len(X_tr),
            "test_samples": len(X_te),
            "train_time_s": round(train_time, 3),
            **metrics,
        },
    )
    return {
        "pipeline": pipeline,
        "metrics": metrics,
        "train_time": train_time,
        "X_te": X_te_v,
        "y_te": y_te,
        "y_pred": y_pred,
    }


# ─────────────────────────────────────────────────────────────────
#  Metrics
# ─────────────────────────────────────────────────────────────────

def compute_metrics(y_true: list[str], y_pred: list[str], classes: list[str]) -> dict:
    classes = list(classes)
    n = len(y_true)

    # Accuracy
    accuracy = sum(t == p for t, p in zip(y_true, y_pred)) / n if n else 0.0

    # Per-class stats
    per_class: dict[str, dict] = {c: {"tp": 0, "fp": 0, "fn": 0} for c in classes}
    for t, p in zip(y_true, y_pred):
        if t == p:
            if t in per_class:
                per_class[t]["tp"] += 1
        else:
            if p in per_class:
                per_class[p]["fp"] += 1
            if t in per_class:
                per_class[t]["fn"] += 1

    per_class_metrics: dict[str, dict] = {}
    for c, v in per_class.items():
        tp, fp, fn = v["tp"], v["fp"], v["fn"]
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec  = tp / (tp + fn) if (tp + fn) else 0.0
        f1   = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        support = sum(1 for t in y_true if t == c)
        per_class_metrics[c] = {"precision": prec, "recall": rec, "f1": f1, "support": support}

    macro_f1 = np.mean([v["f1"] for v in per_class_metrics.values()])
    macro_prec = np.mean([v["precision"] for v in per_class_metrics.values()])
    macro_rec  = np.mean([v["recall"] for v in per_class_metrics.values()])

    # Confusion matrix
    idx = {c: i for i, c in enumerate(classes)}
    cm = np.zeros((len(classes), len(classes)), dtype=int)
    for t, p in zip(y_true, y_pred):
        if t in idx and p in idx:
            cm[idx[t], idx[p]] += 1

    return {
        "accuracy": round(accuracy, 4),
        "macro_f1": round(float(macro_f1), 4),
        "macro_precision": round(float(macro_prec), 4),
        "macro_recall": round(float(macro_rec), 4),
        "per_class": per_class_metrics,
        "confusion_matrix": cm.tolist(),
        "classes": classes,
    }


def cross_validate(dataset: NLUDataset, model_name: str, n_folds: int = 5, **kwargs) -> dict:
    texts, labels = dataset.to_arrays()
    n = len(texts)
    rng = np.random.default_rng(42)
    idx = rng.permutation(n)
    fold_size = n // n_folds

    fold_metrics = []
    for fold in range(n_folds):
        val_start = fold * fold_size
        val_end   = val_start + fold_size if fold < n_folds - 1 else n
        val_idx   = idx[val_start:val_end]
        tr_idx    = np.concatenate([idx[:val_start], idx[val_end:]])

        X_tr = [texts[i] for i in tr_idx]
        y_tr = [labels[i] for i in tr_idx]
        X_val = [texts[i] for i in val_idx]
        y_val = [labels[i] for i in val_idx]

        vec = TFIDFVectorizer(**kwargs.get("vec_params", {}))
        X_tr_v  = vec.fit_transform(X_tr)
        X_val_v = vec.transform(X_val)

        clf = CLASSIFIERS[model_name](**kwargs.get("clf_params", {}))
        clf.fit(X_tr_v, y_tr)
        y_pred = clf.predict(X_val_v)

        m = compute_metrics(y_val, y_pred, dataset.intents)
        fold_metrics.append(m)

    accs = [m["accuracy"] for m in fold_metrics]
    f1s  = [m["macro_f1"] for m in fold_metrics]
    return {
        "fold_accuracies": accs,
        "fold_f1s": f1s,
        "mean_accuracy": round(float(np.mean(accs)), 4),
        "std_accuracy":  round(float(np.std(accs)),  4),
        "mean_f1":       round(float(np.mean(f1s)),  4),
        "std_f1":        round(float(np.std(f1s)),   4),
    }
