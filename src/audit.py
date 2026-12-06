"""Dataset audit helpers (Q1-a, Q1-e). Purely descriptive: no fitting."""
from __future__ import annotations

import numpy as np
import pandas as pd

UNKNOWN_TOKENS = {"unknown", "?", "na", "n/a", ""}


def audit_table(df: pd.DataFrame, target: str, notes: dict[str, str] | None = None) -> pd.DataFrame:
    """One row per column: type, missingness (NaN and 'unknown'-style tokens),
    cardinality, range, IQR outliers, dominant value share."""
    notes = notes or {}
    rows = []
    for col in df.columns:
        s = df[col]
        is_num = pd.api.types.is_numeric_dtype(s)
        n_nan = int(s.isna().sum())
        n_unknown = 0 if is_num else int(s.astype(str).str.strip().str.lower().isin(UNKNOWN_TOKENS).sum())
        top = s.value_counts(dropna=False)
        row = {
            "column": col,
            "role": "target" if col == target else "feature",
            "type": "numeric" if is_num else "categorical",
            "n_nan": n_nan,
            "n_unknown_token": n_unknown,
            "pct_missing_total": round(100 * (n_nan + n_unknown) / len(s), 2),
            "n_unique": int(s.nunique(dropna=True)),
            "top_value": top.index[0],
            "top_value_pct": round(100 * top.iloc[0] / len(s), 2),
            "min": s.min() if is_num else np.nan,
            "max": s.max() if is_num else np.nan,
            "n_iqr_outliers": _iqr_outliers(s) if is_num else np.nan,
            "note": notes.get(col, ""),
        }
        rows.append(row)
    return pd.DataFrame(rows)


def _iqr_outliers(s: pd.Series, k: float = 1.5) -> int:
    q1, q3 = s.quantile([0.25, 0.75])
    iqr = q3 - q1
    return int(((s < q1 - k * iqr) | (s > q3 + k * iqr)).sum())


def class_distribution(y: pd.Series) -> pd.DataFrame:
    counts = y.value_counts()
    return pd.DataFrame({"count": counts, "pct": (100 * counts / counts.sum()).round(2)})


def split_deviation(y: pd.Series, split: dict[str, np.ndarray]) -> dict[str, float]:
    """Max absolute deviation (percentage points) of any class proportion in
    each partition from the full-data proportion."""
    ref = y.value_counts(normalize=True)
    out = {}
    for part, idx in split.items():
        p = y.loc[idx].value_counts(normalize=True).reindex(ref.index, fill_value=0)
        out[part] = float(100 * (p - ref).abs().max())
    return out
