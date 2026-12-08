"""Build compact, readable LaTeX tables for the report from the saved CSV tables.

Reads tables/*.csv (written by the Q1-Q5 scripts) and writes tables/*_short.tex.
Nothing is re-fitted; only columns are selected, pivoted or cleaned.

    python -m scripts.make_report_tables
"""
from __future__ import annotations

import re

import pandas as pd

from src import config

T = config.TABLES


def _read(name):
    return pd.read_csv(T / f"{name}.csv")


def _clean_text(x):
    """Make free text safe for LaTeX (underscores are handled in main.tex)."""
    if pd.isna(x):
        return ""
    s = str(x)
    for a, b in (("&", r"\&"), ("%", r"\%"), ("#", r"\#"), ("$", r"\$"), ("{", r"\{"), ("}", r"\}")):
        s = s.replace(a, b)
    return s


def _clean_params(x):
    """'alpha': np.float64(31.62...) -> alpha=31.6 ; drops quotes/prefixes."""
    if pd.isna(x):
        return ""
    s = str(x)
    s = re.sub(r"np\.float64\(([^)]*)\)", lambda m: f"{float(m.group(1)):.4g}", s)
    s = re.sub(r"(model|prep)__(num__)?(bin__)?", "", s)
    s = s.replace('"', "").replace("'", "")
    return _clean_text(s)


def _write(df, name, floats="%.3f", column_format=None):
    out = T / f"{name}.tex"
    df.to_latex(out, index=False, float_format=floats, na_rep="--", column_format=column_format)
    print(f"  wrote {out.name} ({len(df)} rows)")


def _cols(df, wanted):
    return [c for c in wanted if c in df.columns]


def main():
    print("building compact report tables ->", T)

    # ---- Q1 audit (Bank): fewer columns, short flags
    d = _read("q1_audit")
    d["note"] = d["note"].map(_clean_text) if "note" in d else ""
    keep = _cols(d, ["column", "type", "n_unknown_token", "pct_missing_total", "n_unique",
                     "top_value", "top_value_pct", "n_iqr_outliers", "note"])
    d = d[keep].rename(columns={"n_unknown_token": "n_unknown", "pct_missing_total": "pct_miss",
                                "top_value_pct": "top_pct", "n_iqr_outliers": "n_outl"})
    _write(d, "q1_audit_short", "%.2f", "llrrrlrrp{5.2cm}")

    # ---- Q3 audit (Ames): only columns that need a decision
    d = _read("q3_audit")
    d["note"] = d["note"].map(_clean_text) if "note" in d else ""
    mask = (d["n_nan"] > 0) | (d["note"] != "")
    d = d[mask][_cols(d, ["column", "type", "n_nan", "pct_missing_total", "n_unique", "note"])]
    d = d.rename(columns={"pct_missing_total": "pct_miss"})
    _write(d, "q3_audit_short", "%.2f", "llrrrp{7.5cm}")

    # ---- Q2 validation metrics (+ best params as its own table)
    d = _read("q2_val_metrics")
    first = d.columns[0]
    keep = _cols(d, [first, "cv_macro_f1", "cv_macro_f1_std", "accuracy", "balanced_accuracy", "macro_f1",
                     "roc_auc", "pr_auc", "precision_yes", "recall_yes", "f1_yes"])
    _write(d[keep], "q2_val_metrics_short", "%.3f")
    if "best_params" in d:
        p = d[[first, "best_params"]].copy()
        p["best_params"] = p["best_params"].map(_clean_params)
        _write(p, "q2_best_params_short", column_format="lp{9cm}")

    # ---- Q3 validation metrics
    d = _read("q3_val_metrics")
    first = d.columns[0]
    keep = _cols(d, [first, "cv_rmsle", "cv_rmsle_std", "RMSLE", "RMSE_usd", "MAE_usd", "R2", "MAPE_pct"])
    _write(d[keep], "q3_val_metrics_short", "%.4f")
    if "best_params" in d:
        p = d[[first, "best_params"]].copy()
        p["best_params"] = p["best_params"].map(_clean_params)
        _write(p, "q3_best_params_short", column_format="lp{9cm}")

    # ---- Q5 CV summary
    d = _read("q5_cv_summary")
    keep = _cols(d, ["label", "n_folds", "macro_f1_mean", "macro_f1_std", "accuracy_mean",
                     "roc_auc_mean", "pr_auc_mean", "pr_auc_std"])
    _write(d[keep], "q5_cv_summary_short", "%.4f")

    # ---- Q5 robustness: one row per severity, one column per model
    d = _read("q5_robustness_summary")
    w = d.pivot(index="severity", columns="label", values="macro_f1_mean").reset_index()
    w.columns.name = None
    _write(w, "q5_robustness_wide", "%.4f")

    # ---- Q5 paired bootstrap: Macro-F1 only
    d = _read("q5_bootstrap_pairs")
    d = d[d["metric"] == "macro_f1"]
    keep = _cols(d, ["A", "B", "mean_diff_A_minus_B", "ci_low", "ci_high", "ci_excludes_0"])
    _write(d[keep].rename(columns={"mean_diff_A_minus_B": "mean_diff"}), "q5_bootstrap_pairs_macro_f1", "%.4f")

    # ---- Q5 selection table in two parts
    d = _read("q5_selection_table")
    keep = _cols(d, ["label", "cv_macro_f1", "robustness_retention", "fit_time_s", "inference_ms_per_1000",
                     "interpretability_1to5", "complexity_1to5", "weighted_score"])
    _write(d[keep].rename(columns={"inference_ms_per_1000": "infer_ms_per_1000",
                                   "interpretability_1to5": "interp_1to5",
                                   "complexity_1to5": "complex_1to5"}), "q5_selection_raw", "%.4f")
    keep = _cols(d, ["label", "score_performance", "score_robustness", "score_interpretability",
                     "score_cost", "score_complexity", "weighted_score"])
    _write(d[keep].rename(columns=lambda c: c.replace("score_", "s_") if c != "weighted_score" else c),
           "q5_selection_scores", "%.3f")

    # ---- Q5 named profiles: weights and winner only
    d = _read("q5_sensitivity_profiles")
    keep = _cols(d, ["profile", "performance", "robustness", "interpretability", "cost", "complexity", "winner"])
    _write(d[keep], "q5_sensitivity_profiles_short", "%.2f")

    # ---- final test: drop confusion counts (shown in the figure)
    d = _read("q5_final_test_metrics")
    keep = _cols(d, ["model", "selected", "macro_f1", "macro_f1_ci_low", "macro_f1_ci_high", "accuracy",
                     "roc_auc", "pr_auc", "precision_yes", "recall_yes", "f1_yes"])
    _write(d[keep].rename(columns={"macro_f1_ci_low": "ci_low", "macro_f1_ci_high": "ci_high"}),
           "q5_final_test_short", "%.4f")

    # ---- Q2 error analysis: 6 FN + 6 FP examples and the error rates by group
    d = _read("q2_misclassified_val")
    d["why"] = d["why"].map(_clean_text) if "why" in d else ""
    parts = [d[d["error"] == e].head(6) for e in ("FN", "FP")]
    ex = pd.concat(parts)[_cols(d, ["error", "age", "job", "contact", "month", "campaign", "pdays",
                                    "poutcome", "p_yes", "why"])]
    _write(ex, "q2_error_examples", "%.3f", "lrlllrrlrp{3.6cm}")
    g = _read("q2_error_rates_by_group")
    _write(g, "q2_error_rates_short", "%.1f")

    print("done")


if __name__ == "__main__":
    main()
