"""Training and prediction utilities for the CodeAlpha disease prediction project.

Dataset: Wisconsin Diagnostic Breast Cancer (WDBC), distributed with scikit-learn.
This educational demo predicts whether a tumor sample is malignant or benign.
It is not a medical diagnostic tool.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


RANDOM_STATE = 42
TEST_SIZE = 0.20


@dataclass
class TrainingResult:
    model: Pipeline
    X_test: pd.DataFrame
    y_test: pd.Series
    metrics: dict[str, float]
    report: dict[str, Any]
    confusion: np.ndarray
    feature_names: list[str]


def load_dataset() -> tuple[pd.DataFrame, pd.Series, list[str]]:
    """Load the WDBC dataset bundled with scikit-learn."""
    bunch = load_breast_cancer(as_frame=True)
    X = bunch.data.copy()
    # sklearn's target: 0 = malignant, 1 = benign
    y = bunch.target.astype(int).copy()
    return X, y, list(X.columns)


def build_model(model_name: str = "Random Forest") -> Pipeline:
    """Create a reproducible preprocessing + classifier pipeline."""
    if model_name == "Logistic Regression":
        classifier = LogisticRegression(max_iter=5000, random_state=RANDOM_STATE)
    elif model_name == "Random Forest":
        classifier = RandomForestClassifier(
            n_estimators=300,
            random_state=RANDOM_STATE,
            class_weight="balanced",
        )
    else:
        raise ValueError(f"Unsupported model: {model_name}")

    return Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", classifier),
    ])


def train_and_evaluate(model_name: str = "Random Forest") -> TrainingResult:
    X, y, feature_names = load_dataset()
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    model = build_model(model_name)
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]

    metrics = {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "precision": float(precision_score(y_test, predictions, zero_division=0)),
        "recall": float(recall_score(y_test, predictions, zero_division=0)),
        "f1": float(f1_score(y_test, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, probabilities)),
    }
    report = classification_report(
        y_test,
        predictions,
        target_names=["malignant", "benign"],
        output_dict=True,
        zero_division=0,
    )
    return TrainingResult(
        model=model,
        X_test=X_test,
        y_test=y_test,
        metrics=metrics,
        report=report,
        confusion=confusion_matrix(y_test, predictions),
        feature_names=feature_names,
    )


def predict_sample(model: Pipeline, values: dict[str, float]) -> dict[str, Any]:
    """Predict one sample using feature-name-aware input."""
    X = pd.DataFrame([values])
    prediction = int(model.predict(X)[0])
    probabilities = model.predict_proba(X)[0]
    # sklearn dataset target convention: 0 malignant, 1 benign
    return {
        "class_id": prediction,
        "label": "Benign" if prediction == 1 else "Malignant",
        "benign_probability": float(probabilities[1]),
        "malignant_probability": float(probabilities[0]),
    }
