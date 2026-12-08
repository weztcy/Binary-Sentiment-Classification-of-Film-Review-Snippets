"""Model builders, scoring helpers, and candidate definitions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

from src.config import ID_TO_LABEL, LABEL_ORDER
from src.preprocessing import WORD_TOKEN_PATTERN, preprocess_text


class MajorityBaselineClassifier(BaseEstimator, ClassifierMixin):
    """Featureless majority-class predictor fitted on training labels."""

    def fit(self, X: Any, y: Any) -> "MajorityBaselineClassifier":
        y_arr = np.asarray(y, dtype=np.int64)
        values, counts = np.unique(y_arr, return_counts=True)
        self.classes_ = np.asarray([0, 1], dtype=np.int64)
        self.class_counts_ = {int(v): int(c) for v, c in zip(values, counts)}
        # Tie-break deterministically toward smallest class index if equal
        best_idx = int(np.argmax(counts))
        self.majority_class_ = int(values[best_idx])
        total = int(counts.sum())
        self.majority_prior_ = float(counts[best_idx] / total) if total > 0 else 0.5
        self.class_priors_ = {
            int(c): float(self.class_counts_.get(int(c), 0) / total) if total > 0 else 0.5
            for c in self.classes_
        }
        return self

    def predict(self, X: Any) -> np.ndarray:
        n = len(X)
        return np.full(n, self.majority_class_, dtype=np.int64)

    def predict_proba(self, X: Any) -> np.ndarray:
        n = len(X)
        row = np.array([self.class_priors_[0], self.class_priors_[1]], dtype=np.float64)
        return np.tile(row, (n, 1))


@dataclass(frozen=True)
class CandidateSpec:
    """Configuration for a baseline or candidate model."""

    name: str
    family: str
    complexity_rank: int
    params: dict[str, Any]
    is_baseline: bool = False


def get_candidate_specs(seed: int) -> list[CandidateSpec]:
    """Return baseline and candidate specifications in deterministic order."""
    return [
        CandidateSpec(
            name="majority_baseline",
            family="majority_class",
            complexity_rank=0,
            params={"strategy": "most_frequent"},
            is_baseline=True,
        ),
        CandidateSpec(
            name="tfidf_word_logreg_c0.5",
            family="word_tfidf_logreg",
            complexity_rank=1,
            params={
                "word_ngram_range": [1, 2],
                "word_min_df": 2,
                "sublinear_tf": True,
                "C": 0.5,
                "max_iter": 1000,
                "solver": "lbfgs",
                "random_state": seed,
            },
        ),
        CandidateSpec(
            name="tfidf_word_logreg_c2.0",
            family="word_tfidf_logreg",
            complexity_rank=1,
            params={
                "word_ngram_range": [1, 2],
                "word_min_df": 2,
                "sublinear_tf": True,
                "C": 2.0,
                "max_iter": 1000,
                "solver": "lbfgs",
                "random_state": seed,
            },
        ),
        CandidateSpec(
            name="tfidf_word_char_logreg_c2.0",
            family="word_char_tfidf_logreg",
            complexity_rank=2,
            params={
                "word_ngram_range": [1, 2],
                "word_min_df": 2,
                "char_analyzer": "char_wb",
                "char_ngram_range": [3, 5],
                "char_min_df": 3,
                "sublinear_tf": True,
                "C": 2.0,
                "max_iter": 1000,
                "solver": "lbfgs",
                "random_state": seed,
            },
        ),
        CandidateSpec(
            name="tfidf_word_char_linearsvc_c0.5",
            family="word_char_tfidf_linearsvc",
            complexity_rank=2,
            params={
                "word_ngram_range": [1, 2],
                "word_min_df": 2,
                "char_analyzer": "char_wb",
                "char_ngram_range": [3, 5],
                "char_min_df": 3,
                "sublinear_tf": True,
                "C": 0.5,
                "max_iter": 3000,
                "random_state": seed,
            },
        ),
        CandidateSpec(
            name="tfidf_word_char_linearsvc_c1.0",
            family="word_char_tfidf_linearsvc",
            complexity_rank=2,
            params={
                "word_ngram_range": [1, 2],
                "word_min_df": 2,
                "char_analyzer": "char_wb",
                "char_ngram_range": [3, 5],
                "char_min_df": 3,
                "sublinear_tf": True,
                "C": 1.0,
                "max_iter": 3000,
                "random_state": seed,
            },
        ),
    ]


def build_estimator(spec: CandidateSpec) -> Any:
    """Construct an unfitted sklearn estimator/Pipeline for the given spec."""
    if spec.family == "majority_class":
        return MajorityBaselineClassifier()

    word_vec = TfidfVectorizer(
        preprocessor=preprocess_text,
        token_pattern=WORD_TOKEN_PATTERN,
        lowercase=False,  # handled inside preprocess_text
        ngram_range=tuple(spec.params["word_ngram_range"]),
        min_df=spec.params["word_min_df"],
        sublinear_tf=spec.params["sublinear_tf"],
        dtype=np.float32,
    )

    if spec.family == "word_tfidf_logreg":
        features: Any = word_vec
        clf = LogisticRegression(
            C=spec.params["C"],
            max_iter=spec.params["max_iter"],
            solver=spec.params["solver"],
            random_state=spec.params["random_state"],
        )
        return Pipeline([("features", features), ("classifier", clf)])

    char_vec = TfidfVectorizer(
        preprocessor=preprocess_text,
        lowercase=False,
        analyzer=spec.params["char_analyzer"],
        ngram_range=tuple(spec.params["char_ngram_range"]),
        min_df=spec.params["char_min_df"],
        sublinear_tf=spec.params["sublinear_tf"],
        dtype=np.float32,
    )
    features = FeatureUnion([("word", word_vec), ("char", char_vec)])

    if spec.family == "word_char_tfidf_logreg":
        clf = LogisticRegression(
            C=spec.params["C"],
            max_iter=spec.params["max_iter"],
            solver=spec.params["solver"],
            random_state=spec.params["random_state"],
        )
        return Pipeline([("features", features), ("classifier", clf)])

    if spec.family == "word_char_tfidf_linearsvc":
        clf = LinearSVC(
            C=spec.params["C"],
            max_iter=spec.params["max_iter"],
            random_state=spec.params["random_state"],
        )
        return Pipeline([("features", features), ("classifier", clf)])

    raise ValueError(f"Unknown candidate family: {spec.family}")


def predict_with_scores(
    estimator: Any, texts: list[str]
) -> tuple[np.ndarray, np.ndarray, str, np.ndarray]:
    """Return (pred_ids, pred_score, score_type, positive_score) consistently."""
    pred_ids = np.asarray(estimator.predict(texts), dtype=np.int64)
    if hasattr(estimator, "predict_proba"):
        probs = np.asarray(estimator.predict_proba(texts), dtype=np.float64)
        # Ensure columns align with [0, 1] == ["negative", "positive"]
        classes = list(getattr(estimator, "classes_", [0, 1]))
        pos_col = classes.index(1)
        pos_scores = probs[:, pos_col]
        pred_scores = np.array(
            [probs[i, classes.index(int(pred_ids[i]))] for i in range(len(pred_ids))],
            dtype=np.float64,
        )
        score_type = (
            "prior_probability"
            if isinstance(estimator, MajorityBaselineClassifier)
            else "probability"
        )
        return pred_ids, pred_scores, score_type, pos_scores

    if hasattr(estimator, "decision_function"):
        margins = np.asarray(estimator.decision_function(texts), dtype=np.float64)
        pred_scores = np.abs(margins)
        return pred_ids, pred_scores, "margin", margins

    raise RuntimeError("Estimator supports neither predict_proba nor decision_function")


def explain_linear_prediction(
    estimator: Pipeline, text: str, top_k: int = 8
) -> list[dict[str, Any]]:
    """Extract top contributing positive/negative n-gram features for a linear Pipeline."""
    if not isinstance(estimator, Pipeline):
        return []
    features = estimator.named_steps.get("features")
    clf = estimator.named_steps.get("classifier")
    if features is None or clf is None or not hasattr(clf, "coef_"):
        return []

    X = features.transform([text])
    coef = clf.coef_[0]
    feature_names = features.get_feature_names_out()
    row_indices = X.nonzero()[1]
    contributions = []
    for idx in row_indices:
        val = float(X[0, idx])
        weight = float(coef[idx])
        contrib = val * weight
        contributions.append(
            {
                "feature": str(feature_names[idx]),
                "tfidf": round(val, 4),
                "weight": round(weight, 4),
                "contribution": round(contrib, 4),
                "direction": "positive" if contrib >= 0 else "negative",
            }
        )
    contributions.sort(key=lambda d: abs(d["contribution"]), reverse=True)
    return contributions[:top_k]


def format_label(label_id: int) -> str:
    return ID_TO_LABEL[int(label_id)]


def get_label_order() -> list[str]:
    return list(LABEL_ORDER)
