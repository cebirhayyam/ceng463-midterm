"""Leakage-safe preprocessing.

Every transformer here is meant to live INSIDE an sklearn Pipeline together
with the model, so that imputation / scaling / encoding statistics are learned
only from the training data (or the training part of each CV fold).
"""
from __future__ import annotations

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def build_preprocessor(num_cols, cat_cols, scale: bool = True) -> ColumnTransformer:
    """Numeric: median imputation (+ optional standardisation).
    Categorical: most-frequent imputation + one-hot; categories unseen during
    fit are encoded as all-zeros instead of raising an error.

    scale=True  -> distance/gradient based models (kNN, LogisticRegression, ...)
    scale=False -> tree-based models (scaling has no effect on split choices)
    """
    num_steps = [("impute", SimpleImputer(strategy="median"))]
    if scale:
        num_steps.append(("scale", StandardScaler()))

    cat_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer(
        [("num", Pipeline(num_steps), list(num_cols)),
         ("cat", cat_pipe, list(cat_cols))],
        verbose_feature_names_out=False,
    )


def make_pipeline(model, num_cols, cat_cols, scale: bool = True) -> Pipeline:
    """Preprocessor + model in a single estimator (use this for CV / tuning)."""
    return Pipeline([("prep", build_preprocessor(num_cols, cat_cols, scale)),
                     ("model", model)])
