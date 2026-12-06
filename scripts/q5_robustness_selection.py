"""Q5 (a)-(d): CV comparison, robustness study, paired bootstrap, multi-criteria selection.

Run from the project root (after q1, q2, q4):
    python -m scripts.q5_robustness_selection            # full run
    python -m scripts.q5_robustness_selection --quick    # smoke test only, not for the report

Uses TRAIN (cross-validation, fitting) and VALIDATION (robustness, bootstrap, timing).
The TEST partition is never loaded here. At the end the selection rule is applied and
written to tables/q5_frozen_selection.json; scripts.q5_final_test then evaluates the
frozen candidates once on the test set.

Outputs: tables/q5_*.csv|tex|json, figures/q5_*.png
"""
from __future__ import annotations

import argparse
import itertools
import json
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.metrics import accuracy_score, average_precision_score, f1_score, roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold

from src import config
from src.candidates import CANDIDATES, build_candidates, load_params, time_fit_predict
from src.data import get_feature_types, load_bank_split
from src.models import MODEL_LABELS

SEED = config.SEED

# ----------------------------------------------------------------- design choices (edit, then justify in the report)
SEVERITIES = [0.0, 0.1, 0.25, 0.5, 1.0]   # noise std as a multiple of each feature's TRAINING std
NOISE_EXCLUDE = ["pdays"]                 # sentinel-coded (999 = never contacted): noise would be meaningless
N_NOISE_DRAWS = 5
N_BOOT = 2000

WEIGHTS = {"performance": 0.40, "robustness": 0.20, "interpretability": 0.15, "cost": 0.15, "complexity": 0.10}
# PLACEHOLDER judgments on a 1 (worst) .. 5 (best) scale. These are subjective: review and justify them yourself.
QUALITATIVE = {
    "logreg":   {"interpretability": 5, "complexity": 5},
    "nb_gauss": {"interpretability": 4, "complexity": 5},
    "dt":       {"interpretability": 4, "complexity": 4},
    "rf":       {"interpretability": 2, "complexity": 3},
    "ada":      {"interpretability": 3, "complexity": 3},
    "gb":       {"interpretability": 2, "complexity": 2},
}
PROFILES = {
    "default": WEIGHTS,
    "equal": {k: 0.2 for k in WEIGHTS},
    "performance-first": {"performance": 0.70, "robustness": 0.10, "interpretability": 0.05, "cost": 0.10, "complexity": 0.05},
    "robustness-first": {"performance": 0.25, "robustness": 0.50, "interpretability": 0.05, "cost": 0.10, "complexity": 0.10},
    "interpretability-first": {"performance": 0.25, "robustness": 0.10, "interpretability": 0.50, "cost": 0.05, "complexity": 0.10},
    "cost-first": {"performance": 0.25, "robustness": 0.10, "interpretability": 0.05, "cost": 0.50, "complexity": 0.10},
}


def save(df, name, index=False, floats="%.4f"):
    config.TABLES.mkdir(exist_ok=True)
    df.to_csv(config.TABLES / f"{name}.csv", index=index)
    df.to_latex(config.TABLES / f"{name}.tex", index=index, float_format=floats)


def metrics_row(y, proba, pred):
    return {"macro_f1": f1_score(y, pred, average="macro"), "accuracy": accuracy_score(y, pred),
            "roc_auc": roc_auc_score(y, proba), "pr_auc": average_precision_score(y, proba)}


def cv_task(name, model, X, y, tr, va, fold):
    m = clone(model).fit(X.iloc[tr], y.iloc[tr])
    yv = y.iloc[va].to_numpy()
    return {"model": name, "fold": fold, **metrics_row(yv, m.predict_proba(X.iloc[va])[:, 1], m.predict(X.iloc[va]))}


def macro_f1_bootstrap(y, pred, idx):
    """Vectorised macro-F1 of every bootstrap resample (rows of idx)."""
    yb, pb = y[idx].astype(np.int32), pred[idx].astype(np.int32)
    tp, fp = (yb & pb).sum(1), ((1 - yb) & pb).sum(1)
    fn = (yb & (1 - pb)).sum(1)
    tn = idx.shape[1] - tp - fp - fn
    f1 = lambda a, b, c: np.divide(2 * a, 2 * a + b + c, out=np.zeros(len(a)), where=(2 * a + b + c) > 0)
    return (f1(tp, fp, fn) + f1(tn, fn, fp)) / 2


def minmax(s):
    return (s - s.min()) / (s.max() - s.min()) if s.max() > s.min() else s * 0 + 0.5


def main(quick: bool):
    t0 = time.time()
    n_boot, n_draws = (200, 2) if quick else (N_BOOT, N_NOISE_DRAWS)
    data = load_bank_split(drop_leaky=True)
    (Xtr, ytr), (Xval, yval) = data["train"], data["val"]
    if quick:
        Xtr = Xtr.sample(4000, random_state=SEED); ytr = ytr.loc[Xtr.index]
        Xval = Xval.sample(2000, random_state=SEED); yval = yval.loc[Xval.index]
    num, cat = get_feature_types(Xtr)
    cands = build_candidates(num, cat)
    lab = {k: MODEL_LABELS[k] for k in cands}
    print(f"candidates: {list(cands)} | train={Xtr.shape} val={Xval.shape} | quick={quick} | test not used")

    # ================================================================= (a) repeated CV on the training partition
    # different fold seed than the tuning folds (SEED) to avoid re-using exactly the same splits
    rcv = RepeatedStratifiedKFold(n_splits=5, n_repeats=1 if quick else 2, random_state=SEED + 1)
    splits = list(rcv.split(Xtr, ytr))
    rows = Parallel(n_jobs=-1)(delayed(cv_task)(n, m, Xtr, ytr, tr, va, k)
                               for n, m in cands.items() for k, (tr, va) in enumerate(splits))
    cvl = pd.DataFrame(rows); cvl.to_csv(config.TABLES / "q5_cv_per_fold.csv", index=False)
    g = cvl.groupby("model")[["macro_f1", "accuracy", "roc_auc", "pr_auc"]].agg(["mean", "std"])
    g.columns = [f"{a}_{b}" for a, b in g.columns]
    cvs = g.reindex(list(cands)).reset_index(); cvs.insert(1, "label", cvs.model.map(lab))
    cvs.insert(2, "n_folds", len(splits))
    save(cvs, "q5_cv_summary")
    print(f"\n(a) {len(splits)} CV folds on train (frozen hyper-parameters):\n",
          cvs[["label", "macro_f1_mean", "macro_f1_std", "pr_auc_mean", "pr_auc_std", "roc_auc_mean", "accuracy_mean"]]
          .round(4).to_string(index=False), f"  ({time.time() - t0:.0f}s)")

    # ================================================================= fit on train, timing, clean validation predictions
    fitted, proba, pred, times = {}, {}, {}, {}
    for n, m in cands.items():
        times[n] = time_fit_predict(m, Xtr, ytr, Xval)
        fitted[n] = m
        proba[n], pred[n] = m.predict_proba(Xval)[:, 1], m.predict(Xval)
    yv = yval.to_numpy()

    # ================================================================= (b) robustness: numeric-feature Gaussian noise
    noise_cols = [c for c in num if c not in NOISE_EXCLUDE]
    sd = Xtr[noise_cols].std()
    rob = []
    for draw in range(n_draws):
        for sev in SEVERITIES:
            rng = np.random.default_rng(SEED * 1000 + draw)   # same draw for every model and every severity
            Xn = Xval.copy()
            if sev > 0:
                for c in noise_cols:
                    Xn[c] = Xval[c] + rng.normal(0.0, sev * sd[c], len(Xval)) # identical corrupted rows for all models
            for n, m in fitted.items():
                p = m.predict_proba(Xn)[:, 1]
                rob.append({"model": n, "severity": sev, "draw": draw,
                            "macro_f1": f1_score(yv, m.predict(Xn), average="macro"), "roc_auc": roc_auc_score(yv, p)})
    rob = pd.DataFrame(rob); rob.to_csv(config.TABLES / "q5_robustness_long.csv", index=False)
    rs = rob.groupby(["model", "severity"])[["macro_f1", "roc_auc"]].agg(["mean", "std"])
    rs.columns = [f"{a}_{b}" for a, b in rs.columns]
    rs = rs.reset_index(); rs.insert(1, "label", rs.model.map(lab)); save(rs, "q5_robustness_summary")
    pv = rs.pivot(index="severity", columns="model", values="macro_f1_mean")[list(cands)]
    print(f"\n(b) macro-F1 under noise (mean of {n_draws} draws; severities in units of training std; "
          f"noise on {len(noise_cols)} numeric features, excluded: {NOISE_EXCLUDE}):\n", pv.round(4).to_string())
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    for n in cands:
        d = rs[rs.model == n]
        ax[0].errorbar(d.severity, d.macro_f1_mean, yerr=d.macro_f1_std, marker="o", capsize=3, label=lab[n])
        ax[1].errorbar(d.severity, d.roc_auc_mean, yerr=d.roc_auc_std, marker="o", capsize=3, label=lab[n])
    ax[0].set(xlabel="noise severity (x training std of each noisy feature)", ylabel="validation macro-F1", title="Robustness: macro-F1 vs noise severity")
    ax[1].set(xlabel="noise severity (x training std)", ylabel="validation ROC-AUC", title="Robustness: ROC-AUC vs noise severity")
    ax[0].legend(fontsize=8); fig.tight_layout(); fig.savefig(config.FIGURES / "q5_robustness.png", dpi=200); plt.close(fig)
    clean = pv.loc[0.0]; noisy = pv.loc[[s for s in SEVERITIES if s > 0]].mean()
    retention = noisy / clean

    # ================================================================= (c) paired bootstrap on validation predictions
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, len(yv), size=(n_boot, len(yv)), dtype=np.int32)   # sampling unit: one validation example
    boot = {}
    for n in cands:
        f1b = macro_f1_bootstrap(yv, pred[n], idx)
        auc = np.array([roc_auc_score(yv[i], proba[n][i]) for i in idx])
        ap = np.array([average_precision_score(yv[i], proba[n][i]) for i in idx])
        boot[n] = {"macro_f1": f1b, "roc_auc": auc, "pr_auc": ap}
    brows = [{"model": lab[n], "metric": m, "estimate": {"macro_f1": f1_score(yv, pred[n], average="macro"),
              "roc_auc": roc_auc_score(yv, proba[n]), "pr_auc": average_precision_score(yv, proba[n])}[m],
              "ci_low": np.percentile(boot[n][m], 2.5), "ci_high": np.percentile(boot[n][m], 97.5)}
             for n in cands for m in ("macro_f1", "roc_auc", "pr_auc")]
    save(pd.DataFrame(brows), "q5_bootstrap_model_ci")
    prow = []
    for a, b in itertools.combinations(cands, 2):
        for m in ("macro_f1", "roc_auc", "pr_auc"):
            d = boot[a][m] - boot[b][m]
            prow.append({"A": lab[a], "B": lab[b], "metric": m, "mean_diff_A_minus_B": d.mean(),
                         "ci_low": np.percentile(d, 2.5), "ci_high": np.percentile(d, 97.5),
                         "ci_excludes_0": bool(np.percentile(d, 2.5) > 0 or np.percentile(d, 97.5) < 0),
                         "share_A_better": float((d > 0).mean())})
    pairs = pd.DataFrame(prow); save(pairs, "q5_bootstrap_pairs")
    print(f"\n(c) paired bootstrap: unit = one validation example (n={len(yv)}), B={n_boot}, 95% percentile CI; "
          f"{pairs[pairs.metric == 'macro_f1'].ci_excludes_0.sum()}/{(pairs.metric == 'macro_f1').sum()} macro-F1 pairs exclude 0\n",
          pairs[pairs.metric == "macro_f1"].round(4).to_string(index=False))
    pm = pairs[pairs.metric == "macro_f1"].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(8, 6))
    y_pos = np.arange(len(pm))[::-1]
    ax.errorbar(pm.mean_diff_A_minus_B, y_pos, xerr=[pm.mean_diff_A_minus_B - pm.ci_low, pm.ci_high - pm.mean_diff_A_minus_B], fmt="o", capsize=3)
    ax.axvline(0, color="k", ls="--"); ax.set_yticks(y_pos, [f"{a} - {b}" for a, b in zip(pm.A, pm.B)], fontsize=7)
    ax.set(xlabel=f"difference in validation macro-F1 (95% paired-bootstrap CI, B={n_boot})", title="Pairwise macro-F1 differences")
    fig.tight_layout(); fig.savefig(config.FIGURES / "q5_bootstrap_pairs.png", dpi=200); plt.close(fig)

    # ================================================================= (d) multi-criteria selection + sensitivity
    tbl = pd.DataFrame({"model": list(cands)}).set_index("model")
    tbl["cv_macro_f1"] = cvs.set_index("model").macro_f1_mean
    tbl["robustness_retention"] = retention
    tbl["fit_time_s"] = {n: times[n][0] for n in cands}
    tbl["inference_ms_per_1000"] = {n: times[n][1] for n in cands}
    tbl["interpretability_1to5"] = {n: QUALITATIVE[n]["interpretability"] for n in cands}
    tbl["complexity_1to5"] = {n: QUALITATIVE[n]["complexity"] for n in cands}
    score = pd.DataFrame(index=tbl.index)
    score["performance"] = minmax(tbl.cv_macro_f1)
    score["robustness"] = minmax(tbl.robustness_retention)
    score["interpretability"] = (tbl.interpretability_1to5 - 1) / 4
    score["cost"] = 0.5 * (1 - minmax(np.log10(tbl.fit_time_s))) + 0.5 * (1 - minmax(np.log10(tbl.inference_ms_per_1000)))
    score["complexity"] = (tbl.complexity_1to5 - 1) / 4
    S = score[list(WEIGHTS)]
    tbl["weighted_score"] = S @ pd.Series(WEIGHTS)
    out = pd.concat([tbl, S.add_prefix("score_")], axis=1).sort_values("weighted_score", ascending=False)
    out.insert(0, "label", out.index.map(lab)); save(out.reset_index(), "q5_selection_table")
    print("\n(d) multi-criteria table (weights:", WEIGHTS, "):\n", out.round(4).to_string())

    winners = {nm: (S @ pd.Series(w)).idxmax() for nm, w in PROFILES.items()}
    prof = pd.DataFrame([{"profile": nm, **w, "winner": lab[winners[nm]],
                          **{f"score_{n}": float((S @ pd.Series(w))[n]) for n in cands}} for nm, w in PROFILES.items()])
    save(prof, "q5_sensitivity_profiles")
    rngw = np.random.default_rng(SEED)
    W = rngw.dirichlet(np.ones(len(WEIGHTS)), size=10000)
    win = pd.Series((W @ S.to_numpy().T).argmax(1)).map(dict(enumerate(S.index))).value_counts(normalize=True)
    win = win.reindex(list(cands)).fillna(0).rename("share_of_random_weightings").rename_axis("model").reset_index()
    win.insert(1, "label", win.model.map(lab)); save(win, "q5_sensitivity_random_weights")
    oat = []
    for crit in WEIGHTS:
        for w in np.round(np.arange(0, 1.0001, 0.05), 2):
            rest = {k: v for k, v in WEIGHTS.items() if k != crit}
            sc = {crit: w, **{k: (1 - w) * v / sum(rest.values()) for k, v in rest.items()}}
            oat.append({"criterion_varied": crit, "weight": w, "winner": (S @ pd.Series(sc)).idxmax()})
    oat = pd.DataFrame(oat); oat.to_csv(config.TABLES / "q5_sensitivity_one_at_a_time.csv", index=False)
    print("\nWinner under named weight profiles:\n", prof[["profile", "winner"]].to_string(index=False))
    print("\nShare of 10,000 random weightings won by each model:\n", win[["label", "share_of_random_weightings"]].round(4).to_string(index=False))
    for crit, d in oat.groupby("criterion_varied", sort=False):
        runs = d.winner.ne(d.winner.shift()).cumsum()
        print(f"  varying '{crit}' 0->1: " + " | ".join(f"{lab[g.winner.iloc[0]]} for w in [{g.weight.min():.2f},{g.weight.max():.2f}]" for _, g in d.groupby(runs)))

    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
    S.loc[out.index].rename(index=lab).plot.bar(stacked=False, ax=ax[0], width=0.8)
    ax[0].set(title="Normalised criterion scores (higher is better)", ylabel="score in [0,1]", xlabel="")
    ax[0].tick_params(axis="x", rotation=30)
    ax[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.55), ncol=5, fontsize=8)
    win.set_index("label").share_of_random_weightings.plot.bar(ax=ax[1]); ax[1].tick_params(axis="x", rotation=30)
    ax[1].set(title="Sensitivity: share of 10,000 random weightings won", ylabel="share", xlabel="")
    fig.tight_layout(); fig.savefig(config.FIGURES / "q5_selection_sensitivity.png", dpi=200); plt.close(fig)

    # ================================================================= freeze
    selected = out.index[0]
    frozen = {"selected_model": selected, "selected_label": lab[selected],
              "selection_rule": "highest weighted sum of min-max normalised criteria under the 'weights' below; computed from train-CV, validation and timing only",
              "weights": WEIGHTS, "qualitative_scores": QUALITATIVE, "candidates": list(cands),
              "hyperparameters": load_params(), "split_seed": SEED, "quick_run": quick}
    if not quick:
        with open(config.TABLES / "q5_frozen_selection.json", "w") as f:
            json.dump(frozen, f, indent=2, default=str)
    print(f"\nFROZEN selection: {lab[selected]} (written to tables/q5_frozen_selection.json{' [skipped: quick run]' if quick else ''})")
    print(f"done in {time.time() - t0:.0f}s; test partition not used")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--quick", action="store_true")
    main(ap.parse_args().quick)
