"""
main.py
-------
Entry point — runs the full predictive modeling pipeline.

Pipeline stages:
1. Load & inspect raw data
2. EDA — understand distributions, missing values, class balance
3. Preprocessing — clean, engineer features, build transformer
4. Train/test split (stratified 80/20)
5. Train 4 model architectures
6. Cross-validate and compare all models
7. Select best model
8. Hyperparameter tuning via GridSearchCV
9. Final evaluation on held-out test set
10. Overfitting detection
11. Plots: confusion matrix, ROC curve, feature importance, model comparison
12. Save all results to /results/
"""

from sklearn.model_selection import train_test_split

from data.load_data import load_adult_income, describe_raw_data
from pipeline.eda import run_eda
from pipeline.preprocessing import prepare_data, build_preprocessor
from pipeline.model_selection import train_all_models, cross_validate_all, select_best_model
from pipeline.tuning import tune_model
from pipeline.evaluation import (
    evaluate_model, plot_confusion_matrix, plot_roc_curve,
    plot_feature_importance, plot_model_comparison,
    detect_overfitting, save_results
)


def main():
    print("=" * 60)
    print("  Predictive Modeling Pipeline — Adult Income Dataset")
    print("=" * 60)

    # ── 1. LOAD ───────────────────────────────────────────────
    df = load_adult_income()
    describe_raw_data(df)

    # ── 2. EDA ────────────────────────────────────────────────
    eda_summary = run_eda(df)

    # ── 3. PREPROCESS ─────────────────────────────────────────
    X, y = prepare_data(df)
    print(f"\n[main] Class balance: {y.value_counts().to_dict()}")

    # ── 4. SPLIT ──────────────────────────────────────────────
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"[main] Train: {len(X_train):,} | Test: {len(X_test):,}")

    # ── 5. TRAIN ALL MODELS ───────────────────────────────────
    preprocessor = build_preprocessor()
    models = train_all_models(X_train, y_train, preprocessor)

    # ── 6. CROSS-VALIDATE ─────────────────────────────────────
    cv_results = cross_validate_all(models, X_train, y_train)
    plot_model_comparison(cv_results)

    # ── 7. SELECT BEST ────────────────────────────────────────
    best_name, best_model = select_best_model(cv_results, models)

    # ── 8. HYPERPARAMETER TUNING ──────────────────────────────
    tuned_model, tuning_summary = tune_model(
        best_name, best_model, X_train, y_train
    )

    # ── 9. FINAL EVALUATION ───────────────────────────────────
    metrics = evaluate_model(tuned_model, X_test, y_test, model_name=best_name)

    # ── 10. OVERFITTING CHECK ─────────────────────────────────
    overfit = detect_overfitting(tuned_model, X_train, y_train, X_test, y_test)

    # ── 11. PLOTS ─────────────────────────────────────────────
    plot_confusion_matrix(tuned_model, X_test, y_test, model_name=best_name)
    plot_roc_curve(tuned_model, X_test, y_test, model_name=best_name)
    plot_feature_importance(tuned_model, model_name=best_name)

    # ── 12. SAVE ──────────────────────────────────────────────
    save_results(metrics, tuning_summary, overfit, cv_results)

    print("\n✅ Pipeline complete. All results saved to /results/")


if __name__ == "__main__":
    main()
