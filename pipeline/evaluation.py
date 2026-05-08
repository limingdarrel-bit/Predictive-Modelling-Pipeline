"""
pipeline/evaluation.py
-----------------------
Comprehensive evaluation: metrics, plots, overfitting detection,
feature importance, and reproducible result saving.
"""

import json
import datetime
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix,
    classification_report, roc_curve
)

RESULTS_DIR = Path(__file__).parent.parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)


def evaluate_model(model, X_test, y_test, model_name: str = "model") -> dict:
    """
    Full evaluation on held-out test set.

    Metric rationale:
    - Accuracy: reported but NOT the decision metric (class imbalance)
    - ROC-AUC: primary — threshold-independent discrimination ability
    - Recall: secondary — cost of missing a true >50K earner
    - F1: harmonic balance of precision/recall
    """
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    metrics = {
        "model": model_name,
        "accuracy":  round(accuracy_score(y_test, y_pred), 4),
        "precision": round(precision_score(y_test, y_pred, zero_division=0), 4),
        "recall":    round(recall_score(y_test, y_pred, zero_division=0), 4),
        "f1":        round(f1_score(y_test, y_pred, zero_division=0), 4),
        "roc_auc":   round(roc_auc_score(y_test, y_prob), 4),
        "timestamp": datetime.datetime.now().isoformat(),
    }

    print(f"\n{'='*50}")
    print(f"  Evaluation: {model_name}")
    print(f"{'='*50}")
    for k, v in metrics.items():
        if k not in ("model", "timestamp"):
            print(f"  {k:12s}: {v}")
    print(f"\n{classification_report(y_test, y_pred, target_names=['<=50K', '>50K'])}")

    return metrics


def plot_confusion_matrix(model, X_test, y_test, model_name: str) -> None:
    y_pred = model.predict(X_test)
    cm = confusion_matrix(y_test, y_pred)

    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues", ax=ax,
        xticklabels=["<=50K", ">50K"],
        yticklabels=["<=50K", ">50K"]
    )
    ax.set_ylabel("Actual")
    ax.set_xlabel("Predicted")
    ax.set_title(f"Confusion Matrix — {model_name}")
    fig.tight_layout()
    path = RESULTS_DIR / f"confusion_matrix_{model_name}.png"
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"[evaluation] Saved: {path.name}")


def plot_roc_curve(model, X_test, y_test, model_name: str) -> None:
    y_prob = model.predict_proba(X_test)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    auc = roc_auc_score(y_test, y_prob)

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(fpr, tpr, color="#1A56A0", lw=2,
            label=f"ROC-AUC = {auc:.4f}")
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Random baseline")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(f"ROC Curve — {model_name}")
    ax.legend(loc="lower right")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    path = RESULTS_DIR / f"roc_curve_{model_name}.png"
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"[evaluation] Saved: {path.name}")


def plot_feature_importance(model, model_name: str, top_n: int = 20) -> None:
    """
    Extract and plot feature importance where available.
    Supports: Random Forest, XGBoost (built-in importance).
    Falls back to coefficient magnitude for Logistic Regression.
    """
    try:
        clf = model.named_steps["classifier"]
        preprocessor = model.named_steps["preprocessor"]

        # Get feature names from ColumnTransformer
        feature_names = []
        for name, transformer, cols in preprocessor.transformers_:
            if name == "numeric":
                feature_names.extend(cols)
            elif name == "categorical":
                enc = transformer.named_steps["encoder"]
                feature_names.extend(enc.get_feature_names_out(cols).tolist())

        # Get importances
        if hasattr(clf, "feature_importances_"):
            importances = clf.feature_importances_
        elif hasattr(clf, "coef_"):
            importances = np.abs(clf.coef_[0])
        else:
            print(f"[evaluation] Feature importance not available for {model_name}")
            return

        if len(importances) != len(feature_names):
            print("[evaluation] Feature name mismatch — skipping importance plot")
            return

        df_imp = pd.DataFrame({
            "feature": feature_names,
            "importance": importances,
        }).sort_values("importance", ascending=False).head(top_n)

        fig, ax = plt.subplots(figsize=(8, 6))
        ax.barh(df_imp["feature"][::-1], df_imp["importance"][::-1],
                color="#1A56A0")
        ax.set_xlabel("Importance")
        ax.set_title(f"Top {top_n} Feature Importances — {model_name}")
        fig.tight_layout()
        path = RESULTS_DIR / f"feature_importance_{model_name}.png"
        fig.savefig(path, dpi=120)
        plt.close(fig)
        print(f"[evaluation] Saved: {path.name}")

    except Exception as e:
        print(f"[evaluation] Could not plot feature importance: {e}")


def plot_model_comparison(cv_results: dict) -> None:
    """Bar chart comparing all models by CV AUC with error bars."""
    names = list(cv_results.keys())
    means = [cv_results[n]["mean_auc"] for n in names]
    stds  = [cv_results[n]["std_auc"]  for n in names]

    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.bar(names, means, yerr=stds, capsize=5,
                  color=["#1A56A0", "#2E8B57", "#E05C2A", "#8B5CF6"])
    ax.set_ylim(min(means) - 0.05, 1.0)
    ax.set_ylabel("CV ROC-AUC")
    ax.set_title("Model Comparison — Cross-Validated ROC-AUC")
    for bar, mean in zip(bars, means):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.005,
                f"{mean:.4f}", ha="center", fontsize=9)
    fig.tight_layout()
    path = RESULTS_DIR / "model_comparison.png"
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"[evaluation] Saved: {path.name}")


def detect_overfitting(model, X_train, y_train, X_test, y_test,
                       threshold: float = 0.05) -> dict:
    """Flag overfitting when train AUC exceeds test AUC by > threshold."""
    train_auc = roc_auc_score(y_train, model.predict_proba(X_train)[:, 1])
    test_auc  = roc_auc_score(y_test,  model.predict_proba(X_test)[:, 1])
    gap = train_auc - test_auc
    flag = gap > threshold

    status = "⚠️  OVERFITTING DETECTED" if flag else "✓ No significant overfitting"
    print(f"\n[overfitting] Train AUC: {train_auc:.4f} | "
          f"Test AUC: {test_auc:.4f} | Gap: {gap:.4f} | {status}")

    return {
        "train_auc": round(train_auc, 4),
        "test_auc":  round(test_auc, 4),
        "gap":       round(gap, 4),
        "overfit_detected": flag,
    }


def save_results(metrics: dict, tuning_summary: dict,
                 overfit: dict, cv_results: dict) -> None:
    """Persist all results as a single JSON for reproducibility."""
    report = {
        "final_model_metrics": metrics,
        "tuning_summary": tuning_summary,
        "overfitting_check": overfit,
        "cv_comparison": cv_results,
        "generated_at": datetime.datetime.now().isoformat(),
    }
    path = RESULTS_DIR / "full_results.json"
    with open(path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"[evaluation] Full results saved: {path.name}")
