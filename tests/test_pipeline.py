"""
tests/test_pipeline.py
-----------------------
Unit tests for every stage of the predictive modeling pipeline.
"""

import pytest
import numpy as np
import pandas as pd
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from data.load_data import _generate_synthetic_dataset, describe_raw_data
from pipeline.preprocessing import (
    clean_and_encode_target, engineer_features,
    drop_redundant_columns, build_preprocessor
)
from pipeline.evaluation import detect_overfitting


@pytest.fixture
def raw_df():
    return _generate_synthetic_dataset(n=500, seed=42)


@pytest.fixture
def processed(raw_df):
    X, y = clean_and_encode_target(raw_df)
    X = engineer_features(X)
    X = drop_redundant_columns(X)
    return X, y


# ── DATA ──────────────────────────────────────────────────────────────────────

def test_synthetic_shape(raw_df):
    assert raw_df.shape == (500, 15)


def test_synthetic_has_missing(raw_df):
    assert raw_df.isnull().sum().sum() > 0


def test_synthetic_columns(raw_df):
    expected = {
        "age","workclass","fnlwgt","education","education_num",
        "marital_status","occupation","relationship","race","sex",
        "capital_gain","capital_loss","hours_per_week","native_country","income"
    }
    assert set(raw_df.columns) == expected


def test_income_values(raw_df):
    assert set(raw_df["income"].unique()).issubset({">50K", "<=50K"})


# ── PREPROCESSING ─────────────────────────────────────────────────────────────

def test_target_binarized(raw_df):
    X, y = clean_and_encode_target(raw_df)
    assert set(y.unique()).issubset({0, 1})


def test_target_not_in_features(raw_df):
    X, y = clean_and_encode_target(raw_df)
    assert "income" not in X.columns


def test_engineer_features_adds_columns(raw_df):
    X, _ = clean_and_encode_target(raw_df)
    X_eng = engineer_features(X)
    assert "capital_net" in X_eng.columns
    assert "hours_intensity" in X_eng.columns
    assert "senior_high_edu" in X_eng.columns


def test_senior_high_edu_is_binary(raw_df):
    X, _ = clean_and_encode_target(raw_df)
    X_eng = engineer_features(X)
    assert set(X_eng["senior_high_edu"].unique()).issubset({0, 1})


def test_capital_net_formula(raw_df):
    X, _ = clean_and_encode_target(raw_df)
    X_eng = engineer_features(X)
    expected = X_eng["capital_gain"].fillna(0) - X_eng["capital_loss"].fillna(0)
    pd.testing.assert_series_equal(
        X_eng["capital_net"].reset_index(drop=True),
        expected.reset_index(drop=True),
        check_names=False,
    )


def test_drop_redundant_removes_fnlwgt(raw_df):
    X, _ = clean_and_encode_target(raw_df)
    X = drop_redundant_columns(X)
    assert "fnlwgt" not in X.columns


def test_drop_redundant_removes_education(raw_df):
    X, _ = clean_and_encode_target(raw_df)
    X = drop_redundant_columns(X)
    assert "education" not in X.columns


def test_preprocessor_no_nans(processed):
    from sklearn.model_selection import train_test_split
    X, y = processed
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    prep = build_preprocessor()
    X_tr = prep.fit_transform(X_train)
    assert not np.isnan(X_tr).any(), "Preprocessor must eliminate all NaNs"


def test_preprocessor_output_shape(processed):
    from sklearn.model_selection import train_test_split
    X, y = processed
    X_train, _, y_train, _ = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    prep = build_preprocessor()
    X_tr = prep.fit_transform(X_train)
    assert X_tr.shape[0] == len(X_train)
    assert X_tr.shape[1] > 0


# ── MODEL SELECTION ───────────────────────────────────────────────────────────

def test_all_four_models_train(processed):
    from sklearn.model_selection import train_test_split
    from pipeline.model_selection import train_all_models
    X, y = processed
    X_train, _, y_train, _ = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    prep = build_preprocessor()
    models = train_all_models(X_train, y_train, prep)
    assert set(models.keys()) == {
        "logistic_regression", "random_forest", "xgboost", "svm"
    }


def test_cv_results_structure(processed):
    from sklearn.model_selection import train_test_split
    from pipeline.model_selection import train_all_models, cross_validate_all
    X, y = processed
    X_train, _, y_train, _ = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    prep = build_preprocessor()
    models = train_all_models(X_train, y_train, prep)
    cv = cross_validate_all(models, X_train, y_train, cv_folds=3)
    for name, result in cv.items():
        assert "mean_auc" in result
        assert "std_auc" in result
        assert 0 < result["mean_auc"] <= 1.0


def test_best_model_selected(processed):
    from sklearn.model_selection import train_test_split
    from pipeline.model_selection import (
        train_all_models, cross_validate_all, select_best_model
    )
    X, y = processed
    X_train, _, y_train, _ = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    prep = build_preprocessor()
    models = train_all_models(X_train, y_train, prep)
    cv = cross_validate_all(models, X_train, y_train, cv_folds=3)
    best_name, best_model = select_best_model(cv, models)
    assert best_name in models
    assert hasattr(best_model, "predict")


# ── TUNING ────────────────────────────────────────────────────────────────────

def test_tuning_returns_fitted_model(processed):
    from sklearn.model_selection import train_test_split
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from pipeline.tuning import tune_model

    X, y = processed
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    prep = build_preprocessor()
    pipe = Pipeline([("preprocessor", prep),
                     ("classifier", LogisticRegression(max_iter=500, random_state=42))])
    pipe.fit(X_train, y_train)

    tuned, summary = tune_model("logistic_regression", pipe, X_train, y_train, cv_folds=3)
    assert hasattr(tuned, "predict")
    assert "best_cv_auc" in summary
    assert summary["best_cv_auc"] > 0


# ── EVALUATION ────────────────────────────────────────────────────────────────

def test_evaluate_model_returns_all_metrics(processed):
    from sklearn.model_selection import train_test_split
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from pipeline.evaluation import evaluate_model

    X, y = processed
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    prep = build_preprocessor()
    pipe = Pipeline([("preprocessor", prep),
                     ("classifier", LogisticRegression(max_iter=500, random_state=42))])
    pipe.fit(X_train, y_train)

    metrics = evaluate_model(pipe, X_test, y_test, model_name="lr_test")
    for key in ["accuracy", "precision", "recall", "f1", "roc_auc"]:
        assert key in metrics
        assert 0 <= metrics[key] <= 1


def test_overfitting_detection_keys(processed):
    from sklearn.model_selection import train_test_split
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline

    X, y = processed
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    prep = build_preprocessor()
    pipe = Pipeline([("preprocessor", prep),
                     ("classifier", LogisticRegression(max_iter=500, random_state=42))])
    pipe.fit(X_train, y_train)

    result = detect_overfitting(pipe, X_train, y_train, X_test, y_test)
    assert all(k in result for k in ["train_auc", "test_auc", "gap", "overfit_detected"])
    assert result["gap"] == round(result["train_auc"] - result["test_auc"], 4)
