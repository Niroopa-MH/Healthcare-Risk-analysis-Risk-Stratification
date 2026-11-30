"""Machine learning models for predictive patient risk stratification."""

from dataclasses import dataclass
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.preprocessing import FEATURE_COLUMNS


@dataclass
class ModelEvaluation:
    name: str
    roc_auc: float
    precision: float
    recall: float
    f1: float
    fpr: np.ndarray
    tpr: np.ndarray
    estimator: object


def train_and_evaluate_models(
    df: pd.DataFrame, random_state: int = 42
) -> tuple[list[ModelEvaluation], pd.DataFrame]:
    """Train Logistic Regression, Random Forest, and Gradient Boosting models."""
    X = df[FEATURE_COLUMNS]
    y = df["adverse_event"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=random_state, stratify=y
    )

    candidates = {
        "Logistic Regression": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=1000, random_state=random_state)),
            ]
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=150, max_depth=8, random_state=random_state
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=120, learning_rate=0.08, max_depth=3, random_state=random_state
        ),
    }

    evaluations: list[ModelEvaluation] = []
    for name, est in candidates.items():
        est.fit(X_train, y_train)
        probs = est.predict_proba(X_test)[:, 1]
        preds = (probs >= 0.5).astype(int)
        fpr, tpr, _ = roc_curve(y_test, probs)

        evaluations.append(
            ModelEvaluation(
                name=name,
                roc_auc=float(roc_auc_score(y_test, probs)),
                precision=float(precision_score(y_test, preds, zero_division=0)),
                recall=float(recall_score(y_test, preds, zero_division=0)),
                f1=float(f1_score(y_test, preds, zero_division=0)),
                fpr=fpr,
                tpr=tpr,
                estimator=est,
            )
        )

    best_eval = max(evaluations, key=lambda e: e.roc_auc)
    scored_df = df.copy()
    scored_df["predicted_risk_score"] = np.round(
        best_eval.estimator.predict_proba(X)[:, 1], 4
    )
    scored_df["risk_tier"] = pd.cut(
        scored_df["predicted_risk_score"],
        bins=[-0.01, 0.30, 0.60, 1.01],
        labels=["Low", "Medium", "High"],
    )

    print(f"\nBest Model: {best_eval.name} (ROC-AUC = {best_eval.roc_auc:.3f})")
    best_preds = (best_eval.estimator.predict_proba(X_test)[:, 1] >= 0.5).astype(int)
    print(classification_report(y_test, best_preds, zero_division=0))

    return evaluations, scored_df
