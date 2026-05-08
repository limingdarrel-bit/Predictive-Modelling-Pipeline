"""
pipeline/eda.py
---------------
Exploratory Data Analysis — understand the data before modelling.

EDA surfaces:
- Class imbalance (affects metric choice)
- Missing value patterns (affects imputation strategy)
- Feature distributions (affects scaling/encoding decisions)
- Correlations with target (informs feature selection)
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

RESULTS_DIR = Path(__file__).parent.parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)

PALETTE = {"<=50K": "#4C72B0", ">50K": "#DD8452"}


def run_eda(df: pd.DataFrame) -> dict:
    """Run full EDA and return summary statistics."""
    print("\n=== Exploratory Data Analysis ===")

    summary = {}

    # Class balance
    vc = df["income"].value_counts()
    pos_rate = (vc.get(">50K", 0) / len(df)) * 100
    summary["positive_rate_pct"] = round(pos_rate, 2)
    print(f"Class balance: {vc.to_dict()} | >50K rate: {pos_rate:.1f}%")

    # Missing values
    missing = df.isnull().sum()
    missing = missing[missing > 0]
    summary["columns_with_missing"] = missing.to_dict()
    if not missing.empty:
        print(f"Missing values:\n{missing}")

    # Numeric summary
    numeric_cols = df.select_dtypes(include="number").columns.tolist()
    summary["numeric_cols"] = numeric_cols
    print(f"\nNumeric features: {numeric_cols}")
    print(df[numeric_cols].describe().round(2).to_string())

    # Categorical cardinality
    cat_cols = df.select_dtypes(include="object").columns.drop("income", errors="ignore")
    summary["categorical_cardinality"] = {
        c: df[c].nunique() for c in cat_cols
    }

    # Plots
    _plot_class_distribution(df)
    _plot_numeric_distributions(df, numeric_cols)
    _plot_missing_heatmap(df)

    print("=== EDA complete ===\n")
    return summary


def _plot_class_distribution(df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(5, 4))
    counts = df["income"].value_counts()
    ax.bar(counts.index, counts.values,
           color=[PALETTE.get(k, "#888") for k in counts.index])
    ax.set_title("Target Class Distribution")
    ax.set_ylabel("Count")
    for i, (label, val) in enumerate(counts.items()):
        ax.text(i, val + 30, f"{val:,}\n({val/len(df)*100:.1f}%)",
                ha="center", fontsize=9)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "eda_class_distribution.png", dpi=120)
    plt.close(fig)
    print("[eda] Saved: eda_class_distribution.png")


def _plot_numeric_distributions(df: pd.DataFrame, numeric_cols: list) -> None:
    cols = [c for c in numeric_cols if c != "fnlwgt"]  # fnlwgt is weight, not a feature
    if not cols:
        return
    n = len(cols)
    fig, axes = plt.subplots(2, (n + 1) // 2, figsize=(14, 7))
    axes = axes.flatten()
    for i, col in enumerate(cols):
        for label, color in PALETTE.items():
            subset = df[df["income"] == label][col].dropna()
            axes[i].hist(subset, bins=30, alpha=0.6, label=label, color=color)
        axes[i].set_title(col)
        axes[i].legend(fontsize=7)
    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)
    fig.suptitle("Numeric Feature Distributions by Income Class", fontsize=11)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "eda_numeric_distributions.png", dpi=120)
    plt.close(fig)
    print("[eda] Saved: eda_numeric_distributions.png")


def _plot_missing_heatmap(df: pd.DataFrame) -> None:
    missing = df.isnull().sum()
    missing = missing[missing > 0]
    if missing.empty:
        return
    fig, ax = plt.subplots(figsize=(6, 3))
    missing.plot(kind="bar", ax=ax, color="#E05C2A")
    ax.set_title("Missing Values per Column")
    ax.set_ylabel("Count")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "eda_missing_values.png", dpi=120)
    plt.close(fig)
    print("[eda] Saved: eda_missing_values.png")
