"""
pipeline/preprocessing.py
--------------------------
Data cleaning, feature engineering, and sklearn Pipeline construction.

Every design decision is documented with rationale — this is what
makes a notebook look like production engineering.
"""

import pandas as pd
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder
from sklearn.impute import SimpleImputer


# Feature groups — drives ColumnTransformer logic
NUMERIC_FEATURES = [
    "age", "education_num", "hours_per_week",
    "capital_gain", "capital_loss",
    # Engineered features added below:
    "capital_net", "hours_intensity", "senior_high_edu"
]

CATEGORICAL_FEATURES = [
    "workclass", "marital_status", "occupation",
    "relationship", "race", "sex", "native_country"
]

# Dropped: fnlwgt (sampling weight, not a real feature),
#          education (redundant with education_num)
DROP_COLS = ["fnlwgt", "education"]


def clean_and_encode_target(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """
    Strip whitespace from string columns (UCI data has leading spaces).
    Binarize income target: >50K → 1, <=50K → 0.
    Returns (features_df, target_series).
    """
    df = df.copy()

    # Strip whitespace from all string columns
    str_cols = df.select_dtypes(include="object").columns
    for col in str_cols:
        df[col] = df[col].str.strip()

    # Binarize target
    df["income"] = (df["income"].str.strip().str.replace(".", "", regex=False) == ">50K").astype(int)

    y = df["income"]
    X = df.drop(columns=["income"])
    return X, y


def engineer_features(X: pd.DataFrame) -> pd.DataFrame:
    """
    Add domain-informed features that capture economic signal
    beyond what individual columns express.

    Features:
    - capital_net: net capital position (gain - loss) — single economic signal
    - hours_intensity: deviation from 40hr standard week — captures over/under employment
    - senior_high_edu: interaction flag for age > 45 AND education_num > 12
    """
    X = X.copy()

    X["capital_net"] = X["capital_gain"].fillna(0) - X["capital_loss"].fillna(0)
    X["hours_intensity"] = (X["hours_per_week"] - 40).abs()
    X["senior_high_edu"] = (
        (X["age"] > 45) & (X["education_num"] > 12)
    ).astype(int)

    return X


def drop_redundant_columns(X: pd.DataFrame) -> pd.DataFrame:
    cols_to_drop = [c for c in DROP_COLS if c in X.columns]
    return X.drop(columns=cols_to_drop)


def build_preprocessor() -> ColumnTransformer:
    """
    ColumnTransformer applying appropriate transformations per feature type.

    Numeric: median imputation (robust to outliers) → StandardScaler
    Categorical: most_frequent imputation → OneHotEncoder
    """
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])

    # Use only columns that exist in the dataset
    num_cols = [c for c in NUMERIC_FEATURES]
    cat_cols = [c for c in CATEGORICAL_FEATURES]

    preprocessor = ColumnTransformer(transformers=[
        ("numeric", numeric_pipeline, num_cols),
        ("categorical", categorical_pipeline, cat_cols),
    ], remainder="drop")

    return preprocessor


def prepare_data(df: pd.DataFrame):
    """Full preprocessing chain — call this from main."""
    X, y = clean_and_encode_target(df)
    X = engineer_features(X)
    X = drop_redundant_columns(X)
    print(f"[preprocessing] Features: {list(X.columns)}")
    print(f"[preprocessing] Shape after engineering: {X.shape}")
    return X, y
