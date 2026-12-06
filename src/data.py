"""Data loading and the single, saved train/validation/test split."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src import config


# ---------------------------------------------------------------- raw loading
def load_bank_raw(path=config.BANK_CSV) -> pd.DataFrame:
    """Load UCI Bank Marketing exactly as distributed (no cleaning)."""
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Download 'bank-additional.zip' from "
            "https://archive.ics.uci.edu/dataset/222/bank+marketing and copy "
            "'bank-additional-full.csv' into data/raw/."
        )
    return pd.read_csv(path, sep=";")


def get_feature_types(X: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Return (numeric_columns, categorical_columns)."""
    num = X.select_dtypes(include="number").columns.tolist()
    cat = [c for c in X.columns if c not in num]
    return num, cat


# ---------------------------------------------------------------- deduplication
def deduplicate(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Drop exact duplicate rows (features + target), keeping the first copy.

    The original row labels are kept so the saved split indices always refer
    to rows of the raw file.
    """
    feats = df.drop(columns=config.BANK_TARGET)
    info = {
        "n_rows_raw": int(len(df)),
        "n_exact_duplicate_rows": int(df.duplicated().sum()),
        # same features but different label -> irreducible noise, cannot be fixed by dropping
        "n_feature_duplicates_with_conflicting_label": int(
            (feats.duplicated(keep=False) & ~df.duplicated(keep=False)).sum()
        ),
    }
    if config.DROP_EXACT_DUPLICATES:
        df = df.drop_duplicates(keep="first")
    info["n_rows_after_dedup"] = int(len(df))
    return df, info


# ---------------------------------------------------------------- splitting
def make_split(y: pd.Series, seed: int, stratify: bool = True) -> dict[str, np.ndarray]:
    """Train/val/test split returning ORIGINAL row labels of y.

    Two-stage: test is carved out first, then validation from the remainder,
    sized so that val is VAL_SIZE of all rows.
    """
    from sklearn.model_selection import train_test_split

    idx = y.index.to_numpy()
    rest, test = train_test_split(
        idx, test_size=config.TEST_SIZE, random_state=seed,
        stratify=y.loc[idx] if stratify else None,
    )
    val_frac_of_rest = config.VAL_SIZE / (1.0 - config.TEST_SIZE)
    train, val = train_test_split(
        rest, test_size=val_frac_of_rest, random_state=seed,
        stratify=y.loc[rest] if stratify else None,
    )
    return {"train": np.sort(train), "val": np.sort(val), "test": np.sort(test)}


def save_split(split: dict[str, np.ndarray], meta: dict, name: str = "bank") -> None:
    config.DATA_SPLITS.mkdir(parents=True, exist_ok=True)
    np.savez(config.DATA_SPLITS / f"{name}_split.npz", **split)
    with open(config.DATA_SPLITS / f"{name}_split_meta.json", "w") as f:
        json.dump(meta, f, indent=2)


def load_bank_split(drop_leaky: bool = True) -> dict[str, tuple[pd.DataFrame, pd.Series]]:
    """Load the FROZEN split used by every question.

    Returns {"train": (X, y), "val": (X, y), "test": (X, y)} with y encoded 0/1.
    The test set must only be used once, in the final evaluation (Q5-e).
    """
    df = load_bank_raw()
    split = np.load(config.DATA_SPLITS / "bank_split.npz")
    y = (df[config.BANK_TARGET] == config.BANK_POSITIVE_LABEL).astype(int)
    X = df.drop(columns=config.BANK_TARGET)
    if drop_leaky:
        X = X.drop(columns=config.BANK_LEAKY_COLS)
    return {part: (X.loc[split[part]], y.loc[split[part]]) for part in ("train", "val", "test")}
