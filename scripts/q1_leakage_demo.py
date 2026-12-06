"""Q1 (c) + (d): leakage-safe pipeline vs. deliberately INVALID procedures.

Run from the project root (after scripts.q1_audit_and_split):
    python -m scripts.q1_leakage_demo

All cross-validation is done on the TRAINING partition only. The test
partition is never loaded here. Every INVALID procedure is labelled as such and
exists only to show how much it distorts the estimate.

Experiments
  E1  Preprocessing (imputer/scaler/encoder) fitted on all rows before CV
      INVALID vs. VALID (preprocessing inside each CV fold)       -> usually mild
  E2  Feature selection fitted on all rows before CV, small-n/large-p
      setting (n_sub training rows + n_noise pure-noise columns appended)
      INVALID vs. VALID (selection inside each CV fold)           -> large
      The honest validation score of the final model is also reported.
  E3  Target-derived / post-outcome feature: 'duration'
      VALID (duration dropped) vs. INVALID (duration used)

Outputs: tables/q1_leakage_demo.{csv,tex}, figures/q1_leakage_demo.png
"""
from __future__ import annotations

import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline

from src import config
from src.data import get_feature_types, load_bank_split
from src.preprocessing import build_preprocessor, make_pipeline

SCORING = {"macro_f1": "f1_macro", "roc_auc": "roc_auc", "pr_auc": "average_precision"}
N_FOLDS = 5
LR = LogisticRegression(max_iter=2000)

# E2 settings (small-n / large-p, where selection leakage is most visible)
N_SUB = 500        # training rows used in E2
N_NOISE = 1000     # pure-noise columns appended in E2
K_SELECT = 20      # features kept by SelectKBest
N_REPEATS = 10     # independent subsamples / noise draws for E2


def cv(model, X, y, seed):
    folds = StratifiedKFold(N_FOLDS, shuffle=True, random_state=seed)
    r = cross_validate(model, X, y, cv=folds, scoring=SCORING, n_jobs=-1)
    return {m: (r[f"test_{m}"].mean(), r[f"test_{m}"].std()) for m in SCORING}


def holdout(fitted, X, y):
    p = fitted.predict_proba(X)[:, 1]
    return {"macro_f1": f1_score(y, (p >= 0.5).astype(int), average="macro"),
            "roc_auc": roc_auc_score(y, p), "pr_auc": average_precision_score(y, p)}


def row(experiment, procedure, cvres, val=None, extra=""):
    out = {"experiment": experiment, "procedure": procedure}
    for m in SCORING:
        out[f"cv_{m}"] = cvres[m][0]
        out[f"cv_{m}_std"] = cvres[m][1]
        out[f"val_{m}"] = np.nan if val is None else val[m]
    out["note"] = extra
    return out


# ---------------------------------------------------------------- E1
def e1_preprocessing(Xtr, ytr, num, cat):
    valid = make_pipeline(clone(LR), num, cat)
    r_valid = cv(valid, Xtr, ytr, config.SEED)

    # INVALID: statistics (median, mean/std, categories) learned from ALL training rows,
    # including the rows that will later act as the CV validation fold.
    prep_all = build_preprocessor(num, cat).fit(Xtr)
    Xt = prep_all.transform(Xtr)
    r_invalid = cv(clone(LR), Xt, ytr, config.SEED)
    return [row("E1 preprocessing fitted on all rows", "VALID (inside folds)", r_valid),
            row("E1 preprocessing fitted on all rows", "INVALID (before CV)", r_invalid)]


# ---------------------------------------------------------------- E2
def add_noise(X, n_noise, rng):
    noise = pd.DataFrame(rng.standard_normal((len(X), n_noise)), index=X.index,
                         columns=[f"noise_{i}" for i in range(n_noise)])
    return pd.concat([X, noise], axis=1)


def e2_feature_selection(Xtr, ytr, Xval, yval):
    recs = []
    for rep in range(N_REPEATS):
        seed = config.SEED + rep
        rng = np.random.default_rng(seed)
        sub = Xtr.index.to_series().groupby(ytr).sample(
            n=N_SUB // 2, random_state=seed, replace=False).index  # balanced subsample
        Xs, ys = add_noise(Xtr.loc[sub], N_NOISE, rng), ytr.loc[sub]
        Xv = add_noise(Xval, N_NOISE, rng)  # validation noise is also pure noise
        num, cat = get_feature_types(Xs)

        def pipe():
            return Pipeline([("prep", build_preprocessor(num, cat)),
                             ("select", SelectKBest(f_classif, k=K_SELECT)),
                             ("model", clone(LR))])

        # VALID: selection learned inside every training fold
        r_valid = cv(pipe(), Xs, ys, seed)
        # INVALID: preprocessing AND selection learned on all rows, then CV of the model alone
        front = Pipeline(pipe().steps[:2]).fit(Xs, ys)
        r_invalid = cv(clone(LR), front.transform(Xs), ys, seed)
        # honest estimate: final model fitted on the subsample, scored on untouched validation rows
        val = holdout(pipe().fit(Xs, ys), Xv, yval)
        recs.append((r_valid, r_invalid, val))

    def avg(idx):
        agg = {m: (np.mean([r[idx][m][0] for r in recs]), np.mean([r[idx][m][1] for r in recs]))
               for m in SCORING}
        return agg
    val_mean = {m: np.mean([r[2][m] for r in recs]) for m in SCORING}
    note = f"n={N_SUB}, +{N_NOISE} noise cols, k={K_SELECT}, mean of {N_REPEATS} repeats"
    return [row("E2 feature selection on all rows", "VALID (inside folds)", avg(0), val_mean, note),
            row("E2 feature selection on all rows", "INVALID (before CV)", avg(1), val_mean, note)]


# ---------------------------------------------------------------- E3
def e3_post_outcome(data_valid, data_with):
    (Xtr, ytr), (Xval, yval) = data_valid["train"], data_valid["val"]
    (Xtr2, _), (Xval2, _) = data_with["train"], data_with["val"]
    out = []
    for label, a, b in (("VALID (duration dropped)", Xtr, Xval),
                        ("INVALID (duration used)", Xtr2, Xval2)):
        num, cat = get_feature_types(a)
        pipe = make_pipeline(clone(LR), num, cat)
        out.append(row("E3 post-outcome feature 'duration'", label,
                       cv(pipe, a, ytr, config.SEED), holdout(pipe.fit(a, ytr), b, yval),
                       "val also contains duration"))
    return out


# ---------------------------------------------------------------- main
def main():
    t0 = time.time()
    valid = load_bank_split(drop_leaky=True)
    with_dur = load_bank_split(drop_leaky=False)
    (Xtr, ytr), (Xval, yval) = valid["train"], valid["val"]
    num, cat = get_feature_types(Xtr)
    print(f"train={Xtr.shape}, val={Xval.shape}; test partition not used here")

    rows = e1_preprocessing(Xtr, ytr, num, cat)
    print("E1 done", round(time.time() - t0), "s")
    rows += e2_feature_selection(Xtr, ytr, Xval, yval)
    print("E2 done", round(time.time() - t0), "s")
    rows += e3_post_outcome(valid, with_dur)
    print("E3 done", round(time.time() - t0), "s")

    df = pd.DataFrame(rows)
    config.TABLES.mkdir(exist_ok=True)
    df.to_csv(config.TABLES / "q1_leakage_demo.csv", index=False)
    cols = ["experiment", "procedure", "cv_macro_f1", "cv_roc_auc", "cv_pr_auc",
            "val_roc_auc", "val_pr_auc"]
    df[cols].to_latex(config.TABLES / "q1_leakage_demo.tex", index=False, float_format="%.3f")
    pd.set_option("display.width", 250)
    print(df[cols + ["note"]].round(3).to_string(index=False))

    # figure: CV ROC-AUC per procedure, with honest validation ROC-AUC as marker
    fig, ax = plt.subplots(figsize=(9, 4.5))
    labels = [f"{e.split(' ')[0]}\n{p.split(' ')[0]}" for e, p in zip(df.experiment, df.procedure)]
    colors = ["tab:blue" if p.startswith("VALID") else "tab:red" for p in df.procedure]
    ax.bar(labels, df.cv_roc_auc, yerr=df.cv_roc_auc_std, color=colors, capsize=3)
    ax.scatter(labels, df.val_roc_auc, color="k", marker="D", zorder=3,
               label="validation ROC-AUC (final model)")
    ax.axhline(0.5, ls=":", c="gray")
    ax.set_ylabel("ROC-AUC"); ax.set_ylim(0.4, 1.0)
    ax.set_title("Cross-validated ROC-AUC: VALID (blue) vs INVALID (red) procedures")
    ax.legend(loc="upper left")
    fig.tight_layout(); fig.savefig(config.FIGURES / "q1_leakage_demo.png", dpi=200)
    print("saved table and figure;", round(time.time() - t0), "s total")


if __name__ == "__main__":
    main()
