"""
pipeline/model_selection.py
----------------------------
4 model architectures trained and compared systematically.
Selection is evidence-based — no model is assumed best upfront.
"""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.pipeline import Pipeline
from sklearn.model_selection import cross_val_score, StratifiedKFold
from xgboost import XGBClassifier
from typing import Dict, Tuple
import warnings
warnings.filterwarnings("ignore")


CANDIDATE_MODELS = {
    "logistic_regression": LogisticRegression(
        max_iter=1000, random_state=42, solver="lbfgs"
    ),
    "random_forest": RandomForestClassifier(
        n_estimators=100, random_state=42, n_jobs=-1
    ),
    "xgboost": XGBClassifier(
        n_estimators=100, learning_rate=0.1, max_depth=4,
        use_label_encoder=False, eval_metric="logloss",
        random_state=42, verbosity=0
    ),
    "svm": SVC(
        kernel="rbf", probability=True, random_state=42, cache_size=500
    ),
}

MODEL_RATIONALE = {
    "logistic_regression": "Linear baseline — interpretable coefficients, fast training",
    "random_forest":        "Ensemble of trees — handles non-linearity, built-in feature importance",
    "xgboost":              "Gradient boosting — typically best on tabular data, regularized",
    "svm":                  "Kernel-based — effective in high-dimensional OHE feature space",
}


def train_all_models(
    X_train: np.ndarray,
    y_train: np.ndarray,
    preprocessor,
) -> Dict[str, Pipeline]:
    """Wrap each model in a Pipeline with preprocessor. Train all."""
    trained = {}
    for name, model in CANDIDATE_MODELS.items():
        print(f"[model_selection] Training: {name} — {MODEL_RATIONALE[name]}")
        pipe = Pipeline([
            ("preprocessor", preprocessor),
            ("classifier", model),
        ])
        pipe.fit(X_train, y_train)
        trained[name] = pipe
        print(f"[model_selection] ✓ {name}")
    return trained


def cross_validate_all(
    models: Dict[str, Pipeline],
    X_train,
    y_train,
    cv_folds: int = 5,
) -> Dict[str, Dict]:
    """Stratified K-Fold CV — ROC-AUC as primary metric."""
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)
    results = {}

    print("\n[cv] Cross-validation results:")
    for name, model in models.items():
        scores = cross_val_score(
            model, X_train, y_train,
            cv=cv, scoring="roc_auc", n_jobs=-1
        )
        results[name] = {
            "mean_auc": round(scores.mean(), 4),
            "std_auc":  round(scores.std(), 4),
            "scores":   scores.tolist(),
        }
        print(f"  {name:25s} AUC = {scores.mean():.4f} ± {scores.std():.4f}")

    return results


def select_best_model(
    cv_results: Dict[str, Dict],
    models: Dict[str, Pipeline],
) -> Tuple[str, Pipeline]:
    """Select by mean CV AUC. ROC-AUC chosen over accuracy due to class imbalance."""
    best_name = max(cv_results, key=lambda k: cv_results[k]["mean_auc"])
    best_score = cv_results[best_name]["mean_auc"]
    print(f"\n[model_selection] ✅ Best model: {best_name} | AUC = {best_score:.4f}")
    return best_name, models[best_name]
