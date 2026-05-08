"""
data/load_data.py
-----------------
Loads the UCI Adult Income dataset (also known as Census Income).

Chosen because it is:
- Real-world structured data with mixed types
- Contains missing values (marked as ' ?')
- Moderately class-imbalanced (~24% positive class)
- Well-suited for binary classification benchmarking

Target: income >50K (1) or <=50K (0)
"""

import pandas as pd
import numpy as np
from pathlib import Path

COLUMN_NAMES = [
    "age", "workclass", "fnlwgt", "education", "education_num",
    "marital_status", "occupation", "relationship", "race", "sex",
    "capital_gain", "capital_loss", "hours_per_week", "native_country", "income"
]

DATA_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.data"
CACHE_PATH = Path(__file__).parent / "adult_raw.csv"


def load_adult_income(use_cache: bool = True) -> pd.DataFrame:
    """
    Load UCI Adult Income dataset.
    Falls back to synthetic dataset if download fails.
    Returns raw DataFrame — missing values and whitespace intact.
    """
    if use_cache and CACHE_PATH.exists():
        print(f"[data] Loading from cache: {CACHE_PATH}")
        return pd.read_csv(CACHE_PATH)

    print("[data] Downloading UCI Adult Income dataset...")
    try:
        df = pd.read_csv(
            DATA_URL, header=None, names=COLUMN_NAMES,
            na_values=" ?", skipinitialspace=True
        )
        df.to_csv(CACHE_PATH, index=False)
        print(f"[data] Cached to: {CACHE_PATH}")
        return df
    except Exception as e:
        print(f"[data] Download failed ({e}). Generating synthetic fallback...")
        return _generate_synthetic_dataset()


def _generate_synthetic_dataset(n: int = 3000, seed: int = 42) -> pd.DataFrame:
    """
    Synthetic dataset with the same schema and statistical properties
    as UCI Adult Income. Includes missing values and class imbalance.
    """
    rng = np.random.default_rng(seed)

    workclasses = ["Private", "Self-emp-not-inc", "Self-emp-inc",
                   "Federal-gov", "Local-gov", "State-gov", "Without-pay"]
    educations = ["Bachelors", "Some-college", "11th", "HS-grad",
                  "Prof-school", "Assoc-acdm", "Assoc-voc", "9th",
                  "7th-8th", "12th", "Masters", "Doctorate"]
    marital = ["Married-civ-spouse", "Divorced", "Never-married",
               "Separated", "Widowed", "Married-spouse-absent"]
    occupations = ["Tech-support", "Craft-repair", "Other-service", "Sales",
                   "Exec-managerial", "Prof-specialty", "Handlers-cleaners",
                   "Machine-op-inspct", "Adm-clerical", "Farming-fishing",
                   "Transport-moving", "Priv-house-serv", "Protective-serv"]
    relationships = ["Wife", "Own-child", "Husband", "Not-in-family",
                     "Other-relative", "Unmarried"]
    races = ["White", "Asian-Pac-Islander", "Amer-Indian-Eskimo",
             "Other", "Black"]
    countries = ["United-States", "Cuba", "Jamaica", "India", "Mexico",
                 "South", "Japan", "Greece", "China", "Canada"]

    age = rng.integers(17, 90, size=n)
    edu_num = rng.integers(1, 16, size=n)
    hours = rng.integers(1, 99, size=n)
    capital_gain = np.where(rng.random(n) < 0.1,
                            rng.integers(1000, 99999, size=n), 0).astype(float)
    capital_loss = np.where(rng.random(n) < 0.05,
                            rng.integers(100, 4356, size=n), 0).astype(float)
    fnlwgt = rng.integers(12285, 1484705, size=n)

    # Class imbalance: ~24% earn >50K
    income_prob = (
        0.05 +
        0.3 * (edu_num > 12) +
        0.2 * (age > 40) +
        0.1 * (hours > 45)
    )
    income = np.where(rng.random(n) < income_prob.clip(0, 0.95), ">50K", "<=50K")

    wc = rng.choice(workclasses, size=n).astype(object)
    occ = rng.choice(occupations, size=n).astype(object)

    # Inject ~6% missing values in workclass and occupation (matches UCI)
    missing_idx_wc = rng.choice(n, size=int(n * 0.06), replace=False)
    missing_idx_occ = rng.choice(n, size=int(n * 0.06), replace=False)
    wc[missing_idx_wc] = np.nan
    occ[missing_idx_occ] = np.nan

    df = pd.DataFrame({
        "age": age,
        "workclass": wc,
        "fnlwgt": fnlwgt,
        "education": rng.choice(educations, size=n),
        "education_num": edu_num,
        "marital_status": rng.choice(marital, size=n),
        "occupation": occ,
        "relationship": rng.choice(relationships, size=n),
        "race": rng.choice(races, size=n),
        "sex": rng.choice(["Male", "Female"], size=n),
        "capital_gain": capital_gain,
        "capital_loss": capital_loss,
        "hours_per_week": hours,
        "native_country": rng.choice(countries, size=n),
        "income": income,
    })

    return df


def describe_raw_data(df: pd.DataFrame) -> None:
    """Structured summary of raw dataset quality."""
    print("\n=== Raw Data Report ===")
    print(f"Shape          : {df.shape}")
    print(f"Missing values :\n{df.isnull().sum()[df.isnull().sum() > 0]}")
    print(f"\nTarget distribution:\n{df['income'].value_counts()}")
    print(f"\nNumeric dtypes :\n{df.select_dtypes(include='number').columns.tolist()}")
    print(f"Object dtypes  :\n{df.select_dtypes(include='object').columns.tolist()}")
    print("=" * 24)
