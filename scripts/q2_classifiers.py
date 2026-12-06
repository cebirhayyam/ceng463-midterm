"""Q2: classifiers, tuning, metrics, class imbalance, error analysis.

Run from the project root (after scripts.q1_audit_and_split):
    python -m scripts.q2_classifiers

Protocol
  * Tuning: 5-fold stratified CV on the TRAINING partition only; the same
    folds, the same grids' search procedure and the same selection metric
    (macro-F1) for every model. Preprocessing is refitted inside each fold.
  * Reporting: finalized configurations are refitted on the whole training
    partition and scored on the VALIDATION partition.
  * The test partition is never loaded.

Outputs (tables/, figures/)
  q2_cv_<model>.csv, q2_best_params.json, q2_val_metrics.{csv,tex},
  q2_confusion_matrices.png, q2_roc_pr_curves.png, q2_imbalance.{csv,tex},
  q2_misclassified_val.csv, q2_error_rates_by_group.csv
"""
from __future__ import annotations

import json
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,
                             confusion_matrix, f1_score, precision_recall_curve,
                             precision_recall_fscore_support, roc_auc_score, roc_curve)
from sklearn.model_selection import GridSearchCV, StratifiedKFold

from src import config
from src.data import get_feature_types, load_bank_split
from src.models import GRIDS, MODEL_LABELS, SELECTION_METRIC, make_model

N_FOLDS = 5
SCORING = {"f1_macro": "f1_macro", "roc_auc": "roc_auc", "pr_auc": "average_precision"}
TUNED = ["dummy", "logreg", "nb_gauss", "nb_bern", "knn"]


def save(df, name, index=False, latex=True, floats="%.4f"):
    config.TABLES.mkdir(exist_ok=True)
    df.to_csv(config.TABLES / f"{name}.csv", index=index)
    if latex:
        df.to_latex(config.TABLES / f"{name}.tex", index=index, float_format=floats)


# ------------------------------------------------------------------ evaluation
def evaluate(fitted, X, y) -> dict:
    proba = fitted.predict_proba(X)[:, 1]
    pred = fitted.predict(X)
    p, r, f, _ = precision_recall_fscore_support(y, pred, labels=[0, 1], zero_division=0)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "accuracy": accuracy_score(y, pred), "balanced_accuracy": balanced_accuracy_score(y, pred),
        "macro_f1": f1_score(y, pred, average="macro"),
        "roc_auc": roc_auc_score(y, proba), "pr_auc": average_precision_score(y, proba),
        "precision_no": p[0], "recall_no": r[0], "f1_no": f[0],
        "precision_yes": p[1], "recall_yes": r[1], "f1_yes": f[1],
        "TN": tn, "FP": fp, "FN": fn, "TP": tp,
    }, proba, pred


def best_where(gs: GridSearchCV, **cond):
    """Best params (by CV macro-F1) among candidates satisfying `cond`."""
    res = pd.DataFrame(gs.cv_results_)
    ok = res["params"].apply(lambda p: all(p.get(k) == v for k, v in cond.items()))
    return res[ok].sort_values("mean_test_f1_macro", ascending=False).iloc[0]["params"]


# ------------------------------------------------------------------ main
def main():
    t0 = time.time()
    data = load_bank_split(drop_leaky=True)
    (Xtr, ytr), (Xval, yval) = data["train"], data["val"]
    num, cat = get_feature_types(Xtr)
    folds = StratifiedKFold(N_FOLDS, shuffle=True, random_state=config.SEED)
    print(f"train={Xtr.shape} val={Xval.shape} | {len(num)} numeric, {len(cat)} categorical | "
          f"selection metric={SELECTION_METRIC} | test partition not used")

    # ---------------- (a)+(b) tuning with one shared protocol
    searches, rows, best_params = {}, [], {}
    for name in TUNED:
        gs = GridSearchCV(make_model(name, num, cat), GRIDS[name], scoring=SCORING,
                          refit=SELECTION_METRIC, cv=folds, n_jobs=-1)
        gs.fit(Xtr, ytr)
        searches[name] = gs
        best_params[name] = gs.best_params_
        cols = ["params"] + [f"{s}_test_{m}" for m in SCORING for s in ("mean", "std")]
        res = pd.DataFrame(gs.cv_results_)[cols].sort_values("mean_test_f1_macro", ascending=False)
        res.to_csv(config.TABLES / f"q2_cv_{name}.csv", index=False)
        print(f"[{name}] {len(res)} configs  best={gs.best_params_}  "
              f"CV macro-F1={gs.best_score_:.4f}  ({time.time() - t0:.0f}s)")

    # ---------------- (c) validation metrics of the finalized configurations
    probas, preds = {}, {}
    for name in TUNED:
        m, probas[name], preds[name] = evaluate(searches[name].best_estimator_, Xval, yval)
        gs = searches[name]
        rows.append({"model": MODEL_LABELS[name],
                     "cv_macro_f1": gs.best_score_,
                     "cv_macro_f1_std": gs.cv_results_["std_test_f1_macro"][gs.best_index_],
                     **m, "best_params": json.dumps(gs.best_params_)})
    metrics = pd.DataFrame(rows)
    save(metrics, "q2_val_metrics")
    with open(config.TABLES / "q2_best_params.json", "w") as f:
        json.dump(best_params, f, indent=2)
    show = ["model", "cv_macro_f1", "accuracy", "macro_f1", "roc_auc", "pr_auc",
            "recall_yes", "precision_yes", "f1_yes"]
    pd.set_option("display.width", 250)
    print("\nValidation metrics:\n", metrics[show].round(4).to_string(index=False))

    # confusion matrices
    fig, axes = plt.subplots(1, len(TUNED), figsize=(4 * len(TUNED), 3.8))
    for ax, name in zip(axes, TUNED):
        cm = confusion_matrix(yval, preds[name], labels=[0, 1])
        ax.imshow(cm / cm.sum(1, keepdims=True), cmap="Blues", vmin=0, vmax=1)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{cm[i, j]}\n({100 * cm[i, j] / cm[i].sum():.1f}%)", ha="center",
                        va="center", color="white" if cm[i, j] / cm[i].sum() > 0.5 else "black")
        ax.set_xticks([0, 1], ["pred no", "pred yes"]); ax.set_yticks([0, 1], ["true no", "true yes"])
        ax.set_title(MODEL_LABELS[name], fontsize=9)
    fig.suptitle("Validation confusion matrices (counts and row %)"); fig.tight_layout()
    fig.savefig(config.FIGURES / "q2_confusion_matrices.png", dpi=200); plt.close(fig)

    # ROC / PR curves
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.5))
    for name in TUNED[1:]:
        fpr, tpr, _ = roc_curve(yval, probas[name]); a1.plot(fpr, tpr, label=MODEL_LABELS[name])
        pr, rc, _ = precision_recall_curve(yval, probas[name]); a2.plot(rc, pr, label=MODEL_LABELS[name])
    a1.plot([0, 1], [0, 1], "k:", lw=1); a1.set(xlabel="False positive rate", ylabel="True positive rate", title="ROC (validation)")
    a2.axhline(yval.mean(), color="k", ls=":", lw=1, label=f"prevalence = {yval.mean():.3f}")
    a2.set(xlabel="Recall", ylabel="Precision", title="Precision-Recall (validation)"); a2.legend(fontsize=8)
    a1.legend(fontsize=8); fig.tight_layout()
    fig.savefig(config.FIGURES / "q2_roc_pr_curves.png", dpi=200); plt.close(fig)

    # ---------------- (d) class imbalance: controlled interventions, hyper-parameters held fixed
    lr_none = best_where(searches["logreg"], model__class_weight=None)
    lr_bal = best_where(searches["logreg"], model__class_weight="balanced")
    lr_none_np = {k: v for k, v in lr_none.items()}
    cases = [
        ("LogReg, no intervention", "logreg", lr_none, False),
        ("LogReg, class_weight=balanced", "logreg", lr_bal, False),
        ("LogReg, undersampling (train only)", "logreg", lr_none, True),
        ("NB Gaussian, no intervention", "nb_gauss", best_params["nb_gauss"], False),
        ("NB Gaussian, undersampling", "nb_gauss", best_params["nb_gauss"], True),
        ("NB Bernoulli, no intervention", "nb_bern", best_params["nb_bern"], False),
        ("NB Bernoulli, undersampling", "nb_bern", best_params["nb_bern"], True),
        ("k-NN, no intervention", "knn", best_params["knn"], False),
        ("k-NN, undersampling", "knn", best_params["knn"], True),
    ]
    irows = [{"setting": "Dummy (majority)", **evaluate(searches["dummy"].best_estimator_, Xval, yval)[0]}]
    for label, name, params, rs in cases:
        fitted = make_model(name, num, cat, resample=rs, **params).fit(Xtr, ytr)
        irows.append({"setting": label, **evaluate(fitted, Xval, yval)[0]})
    imb = pd.DataFrame(irows)
    save(imb[["setting", "accuracy", "balanced_accuracy", "macro_f1", "recall_no", "recall_yes",
              "precision_yes", "pr_auc", "FP", "FN"]], "q2_imbalance")
    print("\nImbalance interventions (validation):\n",
          imb[["setting", "accuracy", "macro_f1", "recall_no", "recall_yes", "precision_yes", "FP", "FN"]]
          .round(4).to_string(index=False))

    # ---------------- (e) error analysis of the CV-best non-dummy candidate (chosen WITHOUT validation)
    cand = max(TUNED[1:], key=lambda n: searches[n].best_score_)
    print(f"\nError-analysis candidate (best CV {SELECTION_METRIC}): {MODEL_LABELS[cand]}")
    proba, pred = probas[cand], preds[cand]
    df = Xval.copy()
    df["y_true"], df["p_yes"], df["y_pred"] = yval.values, proba, pred
    df["error"] = np.where((df.y_true == 1) & (df.y_pred == 0), "FN",
                           np.where((df.y_true == 0) & (df.y_pred == 1), "FP", "ok"))
    err = df[df.error != "ok"]
    rng = np.random.default_rng(config.SEED)
    take = pd.concat([
        err[err.error == "FN"].nsmallest(10, "p_yes").assign(why="confident FN (lowest p_yes)"),
        err[err.error == "FP"].nlargest(10, "p_yes").assign(why="confident FP (highest p_yes)"),
        err.sample(n=min(10, len(err)), random_state=config.SEED).assign(why="random error"),
    ])
    take.insert(0, "candidate", MODEL_LABELS[cand])
    take.to_csv(config.TABLES / "q2_misclassified_val.csv")  # index = original row id

    df["pdays_999"] = (df.pdays == 999).map({True: "999 (never contacted)", False: "contacted before"})
    df["previous_gt0"] = (df.previous > 0).map({True: "previous>0", False: "previous=0"})
    out = []
    for col in ["poutcome", "contact", "month", "job", "education", "default", "pdays_999", "previous_gt0"]:
        for val, g in df.groupby(col):
            pos, neg = g[g.y_true == 1], g[g.y_true == 0]
            out.append({"feature": col, "value": val, "n": len(g), "pct_positive": 100 * g.y_true.mean(),
                        "error_rate": 100 * (g.error != "ok").mean(),
                        "FN_rate_among_pos": 100 * (pos.error == "FN").mean() if len(pos) else np.nan,
                        "FP_rate_among_neg": 100 * (neg.error == "FP").mean() if len(neg) else np.nan})
    save(pd.DataFrame(out), "q2_error_rates_by_group", latex=False, floats="%.2f")
    print(f"errors: {len(err)} of {len(df)} ({(df.error == 'FN').sum()} FN, {(df.error == 'FP').sum()} FP); "
          f"saved {len(take)} examples to tables/q2_misclassified_val.csv")
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
