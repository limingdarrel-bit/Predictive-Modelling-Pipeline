# Predictive Modeling Pipeline

An end-to-end supervised machine learning pipeline built on the UCI Adult Income dataset.
Demonstrates production-style engineering across every stage: EDA, data cleaning, feature
engineering, model selection, cross-validation, hyperparameter tuning, and reproducible analysis.

## Project Structure

```
predictive-model/
├── data/
│   └── load_data.py           # Data ingestion with synthetic fallback
├── pipeline/
│   ├── eda.py                 # Exploratory data analysis & reporting
│   ├── preprocessing.py       # Cleaning, encoding, feature engineering
│   ├── model_selection.py     # 4 model architectures + cross-validation
│   ├── tuning.py              # Hyperparameter tuning (GridSearchCV)
│   └── evaluation.py          # Metrics, plots, reproducible output
├── tests/
│   └── test_pipeline.py       # pytest unit tests for every stage
├── results/                   # Auto-generated: plots, metrics, logs
├── main.py                    # Entry point — runs full pipeline
└── requirements.txt
```

## Models Compared

| Model | Description |
|-------|-------------|
| Logistic Regression | Linear baseline — interpretable, fast |
| Random Forest | Ensemble — handles non-linearity, feature importance |
| XGBoost | Gradient boosted trees — typically best performance |
| SVM | Kernel-based — strong on high-dimensional data |

## Results (on hold-out test set)

Best model selected by cross-validated ROC-AUC. Confusion matrix, ROC curve,
and feature importance plots saved to `/results/`.

## Setup

```bash
pip install -r requirements.txt
python main.py
```

## Run Tests

```bash
pytest tests/ -v
```

## Key Engineering Decisions

| Decision | Rationale |
|----------|-----------|
| Stratified K-Fold (k=5) | Preserves class balance; robust for imbalanced income data |
| ROC-AUC as primary metric | Accuracy misleading on class-imbalanced data |
| Pipeline objects | Prevents data leakage — scaler/encoder fit on train only |
| GridSearchCV for tuning | Exhaustive but interpretable; logs all candidate performance |
| 80/20 stratified split | Standard; stratify=y preserves label distribution |
