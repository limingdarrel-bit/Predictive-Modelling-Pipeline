"""
pipeline/tuning.py
------------------
Hyperparameter tuning via GridSearchCV on the best selected model.

Design decisions:
- GridSearchCV: exhaustive but fully interpretable — every candidate logged
- Refit on full training set after CV: maximizes data used for final model
- param_grids keyed by model name: tuning is model-aware, not generic
"""

import numpy as np
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from typing import Dict, Any
import warnings
warnings.filterwarnings("ignore")


# Tuning grids per model — focused ranges based on common best practices
PARAM_GRIDS: Dict[str, Dict[str, list]] = {
    "logistic_regression": {
        "classifier__C": [0.01, 0.1, 1.0, 10.0],
        "classifier__solver": ["lbfgs", "saga"],
    },
    "random_forest": {
        "classifier__n_estimators": [100, 200],
        "classifier__max_depth": [None, 10, 20],
        "classifier__min_samples_leaf": [1, 2, 4],
    },
    "xgboost": {
        "classifier__n_estimators": [100, 200],
        "classifier__learning_rate": [0.05, 0.1, 0.2],
        "classifier__max_depth": [3, 4, 6],
        "classifier__subsample": [0.8, 1.0],
    },
    "svm": {
        "classifier__C": [0.1, 1.0, 10.0],
        "classifier__gamma": ["scale", "auto"],
    },
}


def tune_model(
    model_name: str,
    pipeline: Pipeline,
    X_train: np.ndarray,
    y_train: np.ndarray,
    cv_folds: int = 5,
) -> tuple[Pipeline, Dict[str, Any]]:
    """
    Run GridSearchCV on the named model using its tuning grid.
    Returns the best pipeline and a summary of tuning results.
    """
    param_grid = PARAM_GRIDS.get(model_name)
    if param_grid is None:
        print(f"[tuning] No param grid for '{model_name}' — skipping tuning")
        return pipeline, {}

    n_candidates = 1
    for v in param_grid.values():
        n_candidates *= len(v)

    print(f"\n[tuning] GridSearchCV: {model_name} | {n_candidates} candidates | {cv_folds}-fold CV")

    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)
    search = GridSearchCV(
        pipeline,
        param_grid,
        cv=cv,
        scoring="roc_auc",
        n_jobs=-1,
        refit=True,       # Refit best params on full training set
        verbose=0,
        return_train_score=True,
    )
    search.fit(X_train, y_train)

    best_params = search.best_params_
    best_score = search.best_score_

    print(f"[tuning] ✅ Best params  : {best_params}")
    print(f"[tuning]    Best CV AUC : {best_score:.4f}")

    # Show top 5 candidates
    results = search.cv_results_
    sorted_idx = results["mean_test_score"].argsort()[::-1]
    print(f"\n[tuning] Top 5 candidates:")
    for rank, idx in enumerate(sorted_idx[:5], 1):
        params = results["params"][idx]
        score = results["mean_test_score"][idx]
        std = results["std_test_score"][idx]
        print(f"  {rank}. AUC={score:.4f}±{std:.4f} | {params}")

    tuning_summary = {
        "model": model_name,
        "best_params": best_params,
        "best_cv_auc": round(best_score, 4),
        "n_candidates": n_candidates,
    }

    return search.best_estimator_, tuning_summary
