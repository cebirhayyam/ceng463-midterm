"""Ames Housing loading, split and regression pipelines (Q3)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import (make_scorer, mean_absolute_error, mean_squared_error,
                             median_absolute_error, r2_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src import config

# In Kaggle's train.csv the token "NA" means "feature absent" for these columns
# (see data_description.txt: no alley, no basement, no garage, no pool, ...).
# Recoding it to the category "None" is a fixed, data-independent rule, so it is
# applied before splitting without leaking anything. Every other NA is a real
# missing value and is imputed inside the pipelines.
ABSENT_CATEGORICALS = ["Alley", "BsmtQual", "BsmtCond", "BsmtExposure", "BsmtFinType1",
                       "BsmtFinType2", "FireplaceQu", "GarageType", "GarageFinish",
                       "GarageQual", "GarageCond", "PoolQC", "Fence", "MiscFeature"]
CODED_CATEGORICALS = ["MSSubClass"]  # integer codes of building classes, not a quantity


def load_ames_raw(path=config.AMES_CSV) -> pd.DataFrame:
    """Read the CSV so that only the literal token 'NA' is missing ('None' stays a category)."""
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Put Kaggle's train.csv into data/raw/.")
    return pd.read_csv(path, keep_default_na=False, na_values=["NA"])


def prepare_ames(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    df = raw.drop(columns=[config.AMES_ID]).copy()
    for c in ABSENT_CATEGORICALS:
        df[c] = df[c].fillna("None")
    for c in CODED_CATEGORICALS:
        df[c] = df[c].astype(str)
    return df.drop(columns=config.AMES_TARGET), df[config.AMES_TARGET]


def make_regression_split(y: pd.Series, seed: int = config.SEED) -> dict[str, np.ndarray]:
    """60/20/20 split of POSITIONAL row indices, stratified on target deciles so that
    all partitions cover the whole price range (n is small: ~1460)."""
    bins = pd.qcut(y, config.AMES_N_TARGET_BINS, labels=False, duplicates="drop").to_numpy()
    pos = np.arange(len(y))
    rest, test = train_test_split(pos, test_size=config.TEST_SIZE, random_state=seed, stratify=bins)
    train, val = train_test_split(rest, test_size=config.VAL_SIZE / (1 - config.TEST_SIZE),
                                  random_state=seed, stratify=bins[rest])
    return {"train": np.sort(train), "val": np.sort(val), "test": np.sort(test)}


def load_ames_split():
    """{'train': (X, y), 'val': (X, y), 'test': (X, y)} from the saved split file."""
    X, y = prepare_ames(load_ames_raw())
    split = np.load(config.DATA_SPLITS / "ames_split.npz")
    return {k: (X.iloc[split[k]], y.iloc[split[k]]) for k in ("train", "val", "test")}


# ---------------------------------------------------------------- pipelines
def make_reg_model(estimator, num_cols, cat_cols, scale=True, log_target=True, steps_after_prep=()):
    """Preprocessing + estimator, with the target modelled as log1p(price) and mapped
    back to dollars by expm1 (so .predict() always returns dollars).

    Numeric: median imputation (+ missing-indicator columns) and optional standardisation.
    Categorical: most-frequent imputation + one-hot with unknown categories ignored.
    Everything is fitted on the training data of whichever fit() call it receives."""
    num = [("impute", SimpleImputer(strategy="median", add_indicator=True))]
    if scale:
        num.append(("scale", StandardScaler()))
    prep = ColumnTransformer(
        [("num", Pipeline(num), list(num_cols)),
         ("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                           ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]),
          list(cat_cols))],
        verbose_feature_names_out=False)
    pipe = Pipeline([("prep", prep), *steps_after_prep, ("model", estimator)])
    if not log_target:
        return pipe
    return TransformedTargetRegressor(regressor=pipe, func=np.log1p, inverse_func=np.expm1)


# ---------------------------------------------------------------- metrics
def rmsle(y_true, y_pred):
    """Root mean squared error of log1p(price): the selection metric for Q3."""
    y_true, y_pred = np.asarray(y_true, float), np.clip(np.asarray(y_pred, float), 0, None)
    return float(np.sqrt(np.mean((np.log1p(y_true) - np.log1p(y_pred)) ** 2)))


RMSLE_SCORER = make_scorer(rmsle, greater_is_better=False)


def reg_metrics(y_true, y_pred) -> dict:
    """MAE, MedAE, RMSE in dollars; R2 on dollars; RMSLE (unitless, log scale); MAPE in %."""
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    return {"MAE_usd": mean_absolute_error(y_true, y_pred),
            "MedAE_usd": median_absolute_error(y_true, y_pred),
            "RMSE_usd": float(np.sqrt(mean_squared_error(y_true, y_pred))),
            "R2": r2_score(y_true, y_pred), "RMSLE": rmsle(y_true, y_pred),
            "MAPE_pct": float(100 * np.mean(np.abs(y_true - y_pred) / y_true))}
