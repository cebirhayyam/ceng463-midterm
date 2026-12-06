"""Q4: Decision Tree, Random Forest, AdaBoost, Gradient Boosting.

Run from the project root (after q1_audit_and_split and q2_classifiers):
    python -m scripts.q4_trees_ensembles            # full run (roughly 15-40 min depending on CPU cores)
    python -m scripts.q4_trees_ensembles --quick    # smoke test only, NOT for the report

Protocol (identical to Q2)
  * same frozen split, 'duration' excluded, preprocessing refitted inside each fold
  * tuning: 5-fold stratified CV on the training partition, selection metric macro-F1
  * reporting / diagnostics: finalized models refitted on all training rows, scored on VALIDATION
  * the test partition is never loaded
  * class imbalance is handled like in Q2: class weighting is a tuned option
    (class_weight for DT/RF, balanced sample weights for AdaBoost/GradientBoosting)

Outputs: tables/q4_*.csv|tex|txt|json, figures/q4_*.png
"""
from __future__ import annotations

import argparse
import json
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import AdaBoostClassifier, GradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree
from sklearn.utils.class_weight import compute_sample_weight

from scripts.q2_classifiers import SCORING, evaluate, save
from src import config
from src.data import get_feature_types, load_bank_split
from src.models import GRIDS, MODEL_LABELS, SELECTION_METRIC, make_model
from src.preprocessing import build_preprocessor

N_FOLDS = 5
SEED = config.SEED


# ------------------------------------------------------------------ helpers
def macro_f1(y, p):
    return f1_score(y, (p >= 0.5).astype(int), average="macro")


def to_py(d):
    return {k: (v.item() if hasattr(v, "item") else v) for k, v in d.items()}


def original_column(name, columns):
    """Map a transformed feature name (e.g. 'job_admin.') back to its source column."""
    return max([c for c in columns if name == c or name.startswith(c + "_")], key=len)


def time_fit_predict(model, X, y, Xv):
    t = time.perf_counter(); model.fit(X, y); fit = time.perf_counter() - t
    inf = []
    for _ in range(3):
        t = time.perf_counter(); model.predict_proba(Xv); inf.append(time.perf_counter() - t)
    return fit, 1000 * np.median(inf) / len(Xv) * 1000  # seconds, ms per 1000 rows


# ------------------------------------------------------------------ boosting with staged CV
def staged_task(kind, depth, lr, balanced, fold, data, stages, max_est):
    Xa, ya, Xb, yb = data
    if kind == "ada":
        est = AdaBoostClassifier(estimator=DecisionTreeClassifier(max_depth=depth, random_state=SEED),
                                 n_estimators=max_est, learning_rate=lr, random_state=SEED)
    else:
        est = GradientBoostingClassifier(n_estimators=max_est, learning_rate=lr, max_depth=depth,
                                         random_state=SEED)
    est.fit(Xa, ya, sample_weight=compute_sample_weight("balanced", ya) if balanced else None)
    want, rows = set(stages), []
    for i, proba in enumerate(est.staged_predict_proba(Xb), start=1):
        if i in want:
            p = proba[:, 1]
            rows.append({"kind": kind, "depth": depth, "lr": lr, "balanced": balanced, "fold": fold,
                         "n_estimators": i, "macro_f1": macro_f1(yb, p),
                         "roc_auc": roc_auc_score(yb, p), "pr_auc": average_precision_score(yb, p)})
    return rows


def tune_boosting(kind, depths, lrs, fold_data, stages, max_est):
    jobs = [(kind, d, lr, b, k, fold_data[k], stages, max_est)
            for d in depths for lr in lrs for b in (False, True) for k in range(len(fold_data))]
    rows = [r for res in Parallel(n_jobs=-1, verbose=5)(delayed(staged_task)(*j) for j in jobs) for r in res]
    return pd.DataFrame(rows)


def staged_train_val_curve(kind, params, Xt_tr, ytr, Xt_val, yval, max_est, step=5):
    """Train vs validation macro-F1 per boosting stage for the finalized config."""
    kw = dict(n_estimators=max_est, learning_rate=params["learning_rate"], random_state=SEED)
    est = (AdaBoostClassifier(estimator=DecisionTreeClassifier(max_depth=params["max_depth"],
                                                               random_state=SEED), **kw)
           if kind == "ada" else GradientBoostingClassifier(max_depth=params["max_depth"], **kw))
    est.fit(Xt_tr, ytr, sample_weight=compute_sample_weight("balanced", ytr) if params["balanced"] else None)
    tr = [macro_f1(ytr, p[:, 1]) for p in est.staged_predict_proba(Xt_tr)]
    va = [macro_f1(yval, p[:, 1]) for p in est.staged_predict_proba(Xt_val)]
    idx = list(range(step - 1, max_est, step))
    return pd.DataFrame({"n_estimators": [i + 1 for i in idx], "train": [tr[i] for i in idx],
                         "val": [va[i] for i in idx]})


# ------------------------------------------------------------------ main
def main(quick: bool):
    t0 = time.time()
    data = load_bank_split(drop_leaky=True)
    (Xtr, ytr), (Xval, yval) = data["train"], data["val"]
    if quick:
        Xtr, ytr = Xtr.iloc[:4000], ytr.iloc[:4000]
        Xval, yval = Xval.iloc[:2000], yval.iloc[:2000]
    num, cat = get_feature_types(Xtr)
    folds = StratifiedKFold(N_FOLDS, shuffle=True, random_state=SEED)
    max_est = 60 if quick else 200
    stages = [1, 5, 10, 20, 40, 60] if quick else [1, 5, 10, 25, 50, 75, 100, 150, 200]
    print(f"train={Xtr.shape} val={Xval.shape} quick={quick} | test partition not used")

    # one preprocessing fit per CV fold (training part only), shared by all boosting configs
    fold_data = []
    for tr, va in folds.split(Xtr, ytr):
        prep = build_preprocessor(num, cat, scale=False).fit(Xtr.iloc[tr])
        fold_data.append((prep.transform(Xtr.iloc[tr]), ytr.iloc[tr].to_numpy(),
                          prep.transform(Xtr.iloc[va]), ytr.iloc[va].to_numpy()))

    grids = {k: dict(GRIDS[k]) for k in ("dt", "rf")}
    if quick:
        grids["dt"] = {"model__criterion": ["gini", "entropy"], "model__max_depth": [3, None],
                       "model__min_samples_leaf": [5], "model__ccp_alpha": [0.0, 1e-3],
                       "model__class_weight": ["balanced"]}
        grids["rf"] = {"model__max_depth": [5, None], "model__max_features": ["sqrt", 1.0],
                       "model__class_weight": ["balanced_subsample"]}

    # ---------------- (b),(c) tune DT and RF with GridSearchCV
    searches, best = {}, {}
    for name in ("dt", "rf"):
        gs = GridSearchCV(make_model(name, num, cat), grids[name], scoring=SCORING,
                          refit=SELECTION_METRIC, cv=folds, n_jobs=-1).fit(Xtr, ytr)
        searches[name], best[name] = gs, to_py(gs.best_params_)
        cols = ["params"] + [f"{s}_test_{m}" for m in SCORING for s in ("mean", "std")]
        pd.DataFrame(gs.cv_results_)[cols].sort_values("mean_test_f1_macro", ascending=False) \
            .to_csv(config.TABLES / f"q4_cv_{name}.csv", index=False)
        print(f"[{name}] {len(gs.cv_results_['params'])} configs best={best[name]} "
              f"CV macro-F1={gs.best_score_:.4f} ({time.time() - t0:.0f}s)")

    # ---------------- (d) tune AdaBoost and GradientBoosting with staged predictions
    boost_cfg = {"ada": dict(depths=[1, 2], lrs=[0.1, 1.0] if quick else [0.1, 0.5, 1.0]),
                 "gb": dict(depths=[2] if quick else [2, 3], lrs=[0.1, 0.3])}
    boost_df, boost_best = {}, {}
    for kind in ("ada", "gb"):
        df = tune_boosting(kind, boost_cfg[kind]["depths"], boost_cfg[kind]["lrs"], fold_data, stages, max_est)
        boost_df[kind] = df
        agg = df.groupby(["depth", "lr", "balanced", "n_estimators"])[["macro_f1", "roc_auc", "pr_auc"]] \
                .agg(["mean", "std"]); agg.columns = ["_".join(c) for c in agg.columns]
        agg = agg.reset_index().sort_values("macro_f1_mean", ascending=False)
        agg.to_csv(config.TABLES / f"q4_cv_{kind}.csv", index=False)
        top = agg.iloc[0]
        boost_best[kind] = {"n_estimators": int(top.n_estimators), "learning_rate": float(top.lr),
                            "max_depth": int(top.depth), "balanced": bool(top.balanced)}
        print(f"[{kind}] best={boost_best[kind]} CV macro-F1={top.macro_f1_mean:.4f} ({time.time() - t0:.0f}s)")
    best.update(boost_best)
    with open(config.TABLES / "q4_best_params.json", "w") as f:
        json.dump(best, f, indent=2)

    # ---------------- (a),(e) finalized models + Q2 reference: metrics, time
    q2 = pd.read_csv(config.TABLES / "q2_val_metrics.csv")
    q2 = q2[~q2.model.str.startswith("Dummy")]
    ref_row = q2.sort_values("cv_macro_f1", ascending=False).iloc[0]
    ref_name = {v: k for k, v in MODEL_LABELS.items()}[ref_row.model]
    ref_params = json.loads(ref_row.best_params)
    print(f"reference non-tree classifier from Q2 (best CV macro-F1): {ref_row.model}")

    final = {"dt": make_model("dt", num, cat, **best["dt"]),
             "rf": make_model("rf", num, cat, **best["rf"]),
             "ada": make_model("ada", num, cat, **best["ada"]),
             "gb": make_model("gb", num, cat, **best["gb"]),
             ref_name: make_model(ref_name, num, cat, **ref_params)}
    rows = []
    for name, model in final.items():
        fit_s, inf_ms = time_fit_predict(model, Xtr, ytr, Xval)
        m, proba, _ = evaluate(model, Xval, yval)
        tr_f1 = macro_f1(ytr, model.predict_proba(Xtr)[:, 1])
        rows.append({"model": MODEL_LABELS[name] + (" (Q2 reference)" if name == ref_name else ""),
                     "train_macro_f1": tr_f1, "val_macro_f1": m["macro_f1"], "accuracy": m["accuracy"],
                     "roc_auc": m["roc_auc"], "pr_auc": m["pr_auc"], "recall_yes": m["recall_yes"],
                     "precision_yes": m["precision_yes"], "fit_time_s": fit_s,
                     "inference_ms_per_1000_rows": inf_ms,
                     "params": json.dumps(best.get(name, ref_params))})
    comp = pd.DataFrame(rows)
    save(comp.drop(columns="params"), "q4_comparison")
    comp.to_csv(config.TABLES / "q4_comparison.csv", index=False)
    pd.set_option("display.width", 250)
    print("\nValidation comparison:\n", comp.drop(columns="params").round(4).to_string(index=False))

    # transformed train/val matrices for diagnostics below
    prep = build_preprocessor(num, cat, scale=False).fit(Xtr)
    Xt_tr, Xt_val = prep.transform(Xtr), prep.transform(Xval)
    feat_names = prep.get_feature_names_out()

    # ---------------- (b) single tree: small illustrative tree, decision paths, depth curve
    dt_kw = {k.split("__")[1]: v for k, v in best["dt"].items()}
    small = DecisionTreeClassifier(random_state=SEED, **{**dt_kw, "max_depth": 3, "ccp_alpha": 0.0}).fit(Xt_tr, ytr)
    fig, ax = plt.subplots(figsize=(22, 9))
    plot_tree(small, feature_names=list(feat_names), class_names=["no", "yes"], filled=True,
              fontsize=8, proportion=False, ax=ax)
    ax.set_title("Illustrative decision tree (max_depth=3; other settings from the tuned tree)")
    fig.savefig(config.FIGURES / "q4_small_tree.png", dpi=150, bbox_inches="tight"); plt.close(fig)
    (config.TABLES / "q4_tree_rules.txt").write_text(
        export_text(small, feature_names=list(feat_names), show_weights=True))

    depths = list(range(1, 21)) + [None]
    dt_curve = []
    for d in depths:
        t = DecisionTreeClassifier(random_state=SEED, **{**dt_kw, "max_depth": d, "ccp_alpha": 0.0,
                                                         "min_samples_leaf": 1}).fit(Xt_tr, ytr)
        dt_curve.append({"max_depth": 40 if d is None else d, "train": macro_f1(ytr, t.predict_proba(Xt_tr)[:, 1]),
                         "val": macro_f1(yval, t.predict_proba(Xt_val)[:, 1])})
    dt_curve = pd.DataFrame(dt_curve); dt_curve.to_csv(config.TABLES / "q4_dt_depth_curve.csv", index=False)

    # ---------------- (c) random forest: n_trees, depth, max_features, tree correlation
    rf_kw = {k.split("__")[1]: v for k, v in best["rf"].items()}
    n_big = 60 if quick else 500
    big = make_model("rf", num, cat, **{"model__n_estimators": n_big, "model__n_jobs": -1,
                                        **{f"model__{k}": v for k, v in rf_kw.items()}})
    rf_pipe = big.fit(Xtr, ytr); rf = rf_pipe.named_steps["model"]
    Xt_tr32, Xt_val32 = Xt_tr.astype(np.float32), Xt_val.astype(np.float32)
    tr_p = np.array([e.predict_proba(Xt_tr32)[:, 1] for e in rf.estimators_])
    va_p = np.array([e.predict_proba(Xt_val32)[:, 1] for e in rf.estimators_])
    ks = [k for k in [1, 5, 10, 25, 50, 100, 200, 300, 500] if k <= n_big]
    ntree = pd.DataFrame({"n_trees": ks,
                          "train": [macro_f1(ytr, tr_p[:k].mean(0)) for k in ks],
                          "val": [macro_f1(yval, va_p[:k].mean(0)) for k in ks],
                          "val_roc_auc": [roc_auc_score(yval, va_p[:k].mean(0)) for k in ks]})
    ntree.to_csv(config.TABLES / "q4_rf_ntrees_curve.csv", index=False)

    rf_depth = []
    for d in ([2, 5, None] if quick else [2, 4, 6, 8, 12, 16, 24, None]):
        m = make_model("rf", num, cat, **{"model__n_estimators": 60 if quick else 100, "model__n_jobs": -1,
                                          **{f"model__{k}": v for k, v in rf_kw.items()},
                                          "model__max_depth": d}).fit(Xtr, ytr)
        rf_depth.append({"max_depth": 40 if d is None else d, "train": macro_f1(ytr, m.predict_proba(Xtr)[:, 1]),
                         "val": macro_f1(yval, m.predict_proba(Xval)[:, 1])})
    rf_depth = pd.DataFrame(rf_depth); rf_depth.to_csv(config.TABLES / "q4_rf_depth_curve.csv", index=False)

    div = []
    for mf in ["sqrt", 0.3, 1.0]:
        m = make_model("rf", num, cat, **{"model__n_estimators": 60 if quick else 100, "model__n_jobs": -1,
                                          **{f"model__{k}": v for k, v in rf_kw.items()},
                                          "model__max_features": mf}).fit(Xtr, ytr)
        pt = np.array([e.predict_proba(Xt_val32)[:, 1] for e in m.named_steps["model"].estimators_])
        c = np.corrcoef(pt); off = c[~np.eye(len(c), dtype=bool)]
        div.append({"max_features": mf, "mean_pairwise_tree_correlation": np.nanmean(off),
                    "mean_single_tree_val_macro_f1": np.mean([macro_f1(yval, p) for p in pt]),
                    "forest_val_macro_f1": macro_f1(yval, pt.mean(0)),
                    "forest_val_roc_auc": roc_auc_score(yval, pt.mean(0))})
    div = pd.DataFrame(div); save(div, "q4_rf_diversity")
    print("\nRF max_features vs tree correlation (validation):\n", div.round(4).to_string(index=False))

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.2))
    for ax, (d, x, t) in zip(axes, [(dt_curve, "max_depth", "Decision tree"), (rf_depth, "max_depth", "Random forest"),
                                    (ntree, "n_trees", "Random forest")]):
        ax.plot(d[x], d["train"], "o-", label="train"); ax.plot(d[x], d["val"], "s-", label="validation")
        ax.set(xlabel=x + (" (40 = unlimited)" if x == "max_depth" else ""), ylabel="macro-F1", title=t)
        if x == "n_trees": ax.set_xscale("log")
        ax.legend()
    fig.tight_layout(); fig.savefig(config.FIGURES / "q4_depth_ntrees_curves.png", dpi=200); plt.close(fig)

    # ---------------- (d) boosting plots
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for j, kind in enumerate(("ada", "gb")):
        df, b = boost_df[kind], boost_best[kind]
        sub = df[(df.depth == b["max_depth"]) & (df.balanced == b["balanced"])]
        for lr, g in sub.groupby("lr"):
            m = g.groupby("n_estimators").macro_f1.mean()
            axes[0, j].plot(m.index, m.values, "o-", label=f"lr={lr}")
        axes[0, j].set(title=f"{MODEL_LABELS[kind]}: CV macro-F1 (depth={b['max_depth']}, balanced={b['balanced']})",
                       xlabel="n_estimators", ylabel="CV macro-F1"); axes[0, j].legend()
        cur = staged_train_val_curve(kind, b, Xt_tr, ytr, Xt_val, yval, max_est)
        cur.to_csv(config.TABLES / f"q4_{kind}_train_val_curve.csv", index=False)
        axes[1, j].plot(cur.n_estimators, cur.train, label="train"); axes[1, j].plot(cur.n_estimators, cur.val, label="validation")
        axes[1, j].set(title=f"{MODEL_LABELS[kind]}: finalized config, train vs validation",
                       xlabel="n_estimators", ylabel="macro-F1"); axes[1, j].legend()
    fig.tight_layout(); fig.savefig(config.FIGURES / "q4_boosting_curves.png", dpi=200); plt.close(fig)

    # ---------------- (e) feature importance: built-in vs permutation (validation)
    orig_cols = list(Xtr.columns)
    imp_tables = {}
    for name in ("dt", "rf", "gb"):
        pipe = final[name]
        pn = pipe.named_steps["prep"].get_feature_names_out()
        built = pd.Series(pipe.named_steps["model"].feature_importances_, index=pn)
        built = built.groupby([original_column(n, orig_cols) for n in pn]).sum()
        perm = permutation_importance(pipe, Xval, yval, scoring="roc_auc", n_repeats=3 if quick else 5,
                                      random_state=SEED, n_jobs=-1)
        t = pd.DataFrame({"builtin_importance": built.reindex(orig_cols),
                          "perm_importance_roc_auc": perm.importances_mean,
                          "perm_std": perm.importances_std}, index=orig_cols)
        t["rank_builtin"] = t.builtin_importance.rank(ascending=False)
        t["rank_perm"] = t.perm_importance_roc_auc.rank(ascending=False)
        t = t.sort_values("perm_importance_roc_auc", ascending=False)
        t.to_csv(config.TABLES / f"q4_importance_{name}.csv"); imp_tables[name] = t
        print(f"\n{MODEL_LABELS[name]}: top features (builtin vs permutation), Spearman rank corr = "
              f"{t.builtin_importance.corr(t.perm_importance_roc_auc, method='spearman'):.3f}\n",
              t.head(8).round(4).to_string())

    fig, axes = plt.subplots(2, 3, figsize=(17, 8))
    for j, name in enumerate(("dt", "rf", "gb")):
        t = imp_tables[name].head(10)[::-1]
        axes[0, j].barh(t.index, t.builtin_importance); axes[0, j].set_title(f"{MODEL_LABELS[name]}: built-in (impurity)")
        axes[1, j].barh(t.index, t.perm_importance_roc_auc, xerr=t.perm_std)
        axes[1, j].set_title(f"{MODEL_LABELS[name]}: permutation (validation, drop in ROC-AUC)")
    fig.tight_layout(); fig.savefig(config.FIGURES / "q4_feature_importance.png", dpi=200); plt.close(fig)

    # cases where importance misleads: (1) noise probe, (2) correlated predictors
    rng = np.random.default_rng(SEED)
    Xtr_n, Xval_n = Xtr.copy(), Xval.copy()
    Xtr_n["noise_continuous"], Xval_n["noise_continuous"] = rng.standard_normal(len(Xtr)), rng.standard_normal(len(Xval))
    Xtr_n["noise_cat50"] = rng.integers(0, 50, len(Xtr)).astype(str)
    Xval_n["noise_cat50"] = rng.integers(0, 50, len(Xval)).astype(str)
    num_n, cat_n = get_feature_types(Xtr_n)
    probe = make_model("rf", num_n, cat_n, **{"model__n_jobs": -1, **best["rf"]}).fit(Xtr_n, ytr)
    pn = probe.named_steps["prep"].get_feature_names_out()
    cols_n = list(Xtr_n.columns)
    b = pd.Series(probe.named_steps["model"].feature_importances_, index=pn).groupby(
        [original_column(n, cols_n) for n in pn]).sum()
    pi = permutation_importance(probe, Xval_n, yval, scoring="roc_auc", n_repeats=3 if quick else 5,
                                random_state=SEED, n_jobs=-1)
    pr = pd.DataFrame({"builtin": b.reindex(cols_n), "permutation": pi.importances_mean}, index=cols_n)
    pr["rank_builtin"] = pr.builtin.rank(ascending=False); pr["rank_perm"] = pr.permutation.rank(ascending=False)
    pr.sort_values("builtin", ascending=False).to_csv(config.TABLES / "q4_noise_probe_rf.csv")
    print("\nNoise probe (random columns appended; RF):\n",
          pr.loc[["noise_continuous", "noise_cat50"]].round(4).to_string())

    corr = Xtr[num].corr().abs()
    pairs = [(a, b2, corr.loc[a, b2]) for i, a in enumerate(num) for b2 in num[i + 1:] if corr.loc[a, b2] >= 0.7]
    pd.DataFrame(pairs, columns=["feature_a", "feature_b", "abs_pearson_r"]).sort_values(
        "abs_pearson_r", ascending=False).to_csv(config.TABLES / "q4_numeric_correlations.csv", index=False)
    print("highly correlated numeric pairs (|r|>=0.7):", [(a, b2, round(r, 3)) for a, b2, r in pairs])
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--quick", action="store_true")
    main(ap.parse_args().quick)
