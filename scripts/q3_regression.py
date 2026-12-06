"""Q3: regression, regularization and generalization on Ames Housing.

Run from the project root:
    python -m scripts.q3_regression

Protocol
  * 60/20/20 train/validation/test split of the rows (stratified on target deciles),
    created BEFORE any statistic is computed; seed = config.SEED.
  * Target is modelled as log1p(SalePrice); predictions are mapped back to dollars.
  * Hyper-parameters: 5-fold CV on the TRAINING partition, selection metric = RMSLE
    (RMSE of log1p(price)). All preprocessing is refitted inside each fold.
  * Reporting and diagnostics: VALIDATION partition. The test partition is never used here.
  * Descriptive audit statistics (target distribution, correlations) use TRAIN rows only.

Outputs: tables/q3_*.csv|tex, figures/q3_*.png, data/splits/ames_split.npz
"""
from __future__ import annotations

import time
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import kurtosis, skew, spearmanr
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.linear_model import Lasso, LinearRegression, Ridge, lasso_path
from sklearn.model_selection import GridSearchCV, KFold, learning_curve
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.tree import DecisionTreeRegressor
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor

from src import audit, config
from src.data import get_feature_types
from src.regression import (ABSENT_CATEGORICALS, RMSLE_SCORER, load_ames_raw, make_reg_model,
                            make_regression_split, prepare_ames, reg_metrics, rmsle)

warnings.filterwarnings("ignore")
SEED = config.SEED
N_FOLDS = 5
SHOW = ["OverallQual", "GrLivArea", "TotalBsmtSF", "LotArea", "YearBuilt", "Neighborhood",
        "SaleCondition", "SaleType", "BldgType"]


def save(df, name, index=False, floats="%.4f"):
    config.TABLES.mkdir(exist_ok=True)
    df.to_csv(config.TABLES / f"{name}.csv", index=index)
    df.to_latex(config.TABLES / f"{name}.tex", index=index, float_format=floats)


def cv_table(gs):
    r = pd.DataFrame(gs.cv_results_)
    r["cv_rmsle"], r["cv_rmsle_std"] = -r.mean_test_score, r.std_test_score
    return r


def main():
    t0 = time.time()
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)

    # =============================================================== (a) data, split, audit
    raw = load_ames_raw()
    X, y = prepare_ames(raw)
    print(f"raw shape {raw.shape}; features after dropping Id: {X.shape[1]}")

    split = make_regression_split(y, SEED)
    config.DATA_SPLITS.mkdir(parents=True, exist_ok=True)
    np.savez(config.DATA_SPLITS / "ames_split.npz", **split)
    Xtr, ytr = X.iloc[split["train"]], y.iloc[split["train"]]
    Xval, yval = X.iloc[split["val"]], y.iloc[split["val"]]
    sizes = pd.DataFrame([{"partition": k, "n": len(v), "pct": 100 * len(v) / len(y),
                           "mean_price": y.iloc[v].mean(), "median_price": y.iloc[v].median(),
                           "std_price": y.iloc[v].std()} for k, v in split.items()])
    save(sizes, "q3_split_sizes", floats="%.1f")
    print("\nSplit:\n", sizes.round(1).to_string(index=False))
    num, cat = get_feature_types(Xtr)
    print(f"{len(num)} numeric, {len(cat)} categorical features")

    # audit table on the raw file (missingness is a property of the file, not of a model)
    notes = {c: "NaN = feature absent (data_description) -> recoded 'None'" for c in ABSENT_CATEGORICALS}
    notes.update({"LotFrontage": "real missing values (imputed in pipeline)",
                  "MasVnrArea": "real missing values (imputed in pipeline)",
                  "GarageYrBlt": "NaN = no garage; median-imputed + missing-indicator",
                  "Electrical": "1 real missing value (mode-imputed)",
                  "MSSubClass": "integer code of a category -> treated as categorical",
                  config.AMES_TARGET: "target; right-skewed -> log1p"})
    aud = audit.audit_table(raw.drop(columns=[config.AMES_ID]), config.AMES_TARGET, notes)
    save(aud, "q3_audit", floats="%.2f")
    miss = aud[aud.pct_missing_total > 0][["column", "n_nan", "pct_missing_total", "note"]] \
        .sort_values("n_nan", ascending=False)
    print("\nColumns with NaN in the raw file:\n", miss.to_string(index=False))
    print("exact duplicate rows (ignoring Id):", int(raw.drop(columns=[config.AMES_ID]).duplicated().sum()))

    # target distribution (train rows only)
    ly = np.log1p(ytr)
    tstats = pd.DataFrame({"statistic": ["mean", "median", "std", "skewness", "excess kurtosis", "min", "max"],
                           "SalePrice": [ytr.mean(), ytr.median(), ytr.std(), skew(ytr), kurtosis(ytr), ytr.min(), ytr.max()],
                           "log1p(SalePrice)": [ly.mean(), ly.median(), ly.std(), skew(ly), kurtosis(ly), ly.min(), ly.max()]})
    save(tstats, "q3_target_stats", floats="%.3f")
    print("\nTarget distribution (train):\n", tstats.round(3).to_string(index=False))
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    ax[0].hist(ytr, bins=40); ax[0].set(title=f"SalePrice (skew={skew(ytr):.2f})", xlabel="USD")
    ax[1].hist(ly, bins=40); ax[1].set(title=f"log1p(SalePrice) (skew={skew(ly):.2f})", xlabel="log1p(USD)")
    fig.tight_layout(); fig.savefig(config.FIGURES / "q3_target_distribution.png", dpi=200); plt.close(fig)

    # outliers
    out = Xtr.assign(SalePrice=ytr).sort_values("GrLivArea", ascending=False).head(5)[
        ["GrLivArea", "OverallQual", "SalePrice", "SaleCondition"]]
    out.to_csv(config.TABLES / "q3_largest_GrLivArea_train.csv")
    q1, q3 = ytr.quantile([.25, .75]); iqr = q3 - q1
    print(f"\nSalePrice IQR outliers (train): {(ytr > q3 + 1.5 * iqr).sum()} high / {(ytr < q1 - 1.5 * iqr).sum()} low")
    print("Largest GrLivArea (train):\n", out.to_string())

    # correlated predictors (train only)
    corr = Xtr[num].corr()
    pairs = [(a, b, corr.loc[a, b]) for i, a in enumerate(num) for b in num[i + 1:] if abs(corr.loc[a, b]) >= 0.7]
    pairs = pd.DataFrame(pairs, columns=["feature_a", "feature_b", "pearson_r"]) \
        .sort_values("pearson_r", key=abs, ascending=False)
    save(pairs, "q3_high_corr_pairs", floats="%.3f")
    print("\nHighly correlated numeric pairs (|r|>=0.7, train):\n", pairs.round(3).to_string(index=False))
    top = Xtr[num].corrwith(ly).abs().sort_values(ascending=False).head(15).index
    cm = Xtr[top].corr()
    fig, ax = plt.subplots(figsize=(8.5, 7.5))
    im = ax.imshow(cm, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(top)), top, rotation=90); ax.set_yticks(range(len(top)), top)
    for i in range(len(top)):
        for j in range(len(top)):
            ax.text(j, i, f"{cm.iloc[i, j]:.2f}", ha="center", va="center", fontsize=6)
    fig.colorbar(im); ax.set_title("Correlation of the 15 numeric features most correlated with log-price (train)")
    fig.tight_layout(); fig.savefig(config.FIGURES / "q3_correlation_heatmap.png", dpi=200); plt.close(fig)

    # =============================================================== (b) models + (d) tuning
    kf = KFold(N_FOLDS, shuffle=True, random_state=SEED)
    P = "regressor__model__"
    ridge_alphas, lasso_alphas = np.logspace(-2, 4, 25), np.logspace(-4, -0.5, 25)
    specs = {
        "Dummy (mean of log price)": (make_reg_model(DummyRegressor(strategy="mean"), num, cat), {}),
        "OLS": (make_reg_model(LinearRegression(), num, cat), {}),
        "Ridge": (make_reg_model(Ridge(), num, cat), {P + "alpha": ridge_alphas}),
        "Lasso": (make_reg_model(Lasso(max_iter=50000), num, cat), {P + "alpha": lasso_alphas}),
        "Random Forest": (make_reg_model(RandomForestRegressor(n_estimators=300, n_jobs=1, random_state=SEED),
                                         num, cat, scale=False),
                          {P + "max_features": ["sqrt", 0.3, 1.0], P + "min_samples_leaf": [1, 3, 5]}),
    }
    searches, rows = {}, []
    for name, (est, grid) in specs.items():
        gs = GridSearchCV(est, grid, scoring=RMSLE_SCORER, cv=kf, n_jobs=-1, refit=True).fit(Xtr, ytr)
        searches[name] = gs
        m = reg_metrics(yval, gs.predict(Xval))
        rows.append({"model": name, "cv_rmsle": -gs.best_score_,
                     "cv_rmsle_std": gs.cv_results_["std_test_score"][gs.best_index_],
                     **m, "best_params": str({k.replace(P, ""): v for k, v in gs.best_params_.items()})})
        print(f"[{name}] best={gs.best_params_}  CV RMSLE={-gs.best_score_:.4f}  ({time.time() - t0:.0f}s)")
    res = pd.DataFrame(rows)
    save(res, "q3_val_metrics")
    print("\nValidation metrics (USD unless noted):\n",
          res.drop(columns="best_params").round(4).to_string(index=False))

    # alpha at the grid boundary?
    for nm, grid in (("Ridge", ridge_alphas), ("Lasso", lasso_alphas)):
        a = searches[nm].best_params_[P + "alpha"]
        edge = "  <-- ON GRID BOUNDARY" if a in (grid[0], grid[-1]) else ""
        print(f"{nm}: best alpha={a:.4g} (grid {grid[0]:.3g}..{grid[-1]:.3g}){edge}")

    # =============================================================== (d) alpha curves, coefficient paths
    fig, axes = plt.subplots(2, 3, figsize=(17, 9))
    for ax, nm in zip(axes[0, :2], ("Ridge", "Lasso")):
        t = cv_table(searches[nm]); a = t["param_" + P + "alpha"].astype(float)
        ax.plot(a, t.cv_rmsle, "o-"); ax.fill_between(a, t.cv_rmsle - t.cv_rmsle_std, t.cv_rmsle + t.cv_rmsle_std, alpha=.2)
        ax.axvline(searches[nm].best_params_[P + "alpha"], color="r", ls="--", label="selected")
        ax.set(xscale="log", xlabel="alpha", ylabel="CV RMSLE (mean ± std)", title=f"{nm}: cross-validation curve"); ax.legend()

    best_r = searches["Ridge"].best_params_[P + "alpha"]
    best_l = searches["Lasso"].best_params_[P + "alpha"]
    fitted_prep = searches["Ridge"].best_estimator_.regressor_.named_steps["prep"]
    Xt = fitted_prep.transform(Xtr); names = np.array(fitted_prep.get_feature_names_out())
    ylog = np.log1p(ytr.to_numpy())
    r_alphas = np.logspace(-2, 4, 40)
    r_coefs = np.array([Ridge(alpha=a).fit(Xt, ylog).coef_ for a in r_alphas])
    # lasso_path has no intercept: centre X and y so that it matches Lasso(fit_intercept=True)
    l_alphas, l_coefs, _ = lasso_path(Xt - Xt.mean(0), ylog - ylog.mean(),
                                      alphas=np.logspace(-4, -0.5, 40), max_iter=50000)
    l_coefs = l_coefs.T[::-1]; l_alphas = l_alphas[::-1]
    ridge_best = searches["Ridge"].best_estimator_.regressor_.named_steps["model"]
    lasso_best = searches["Lasso"].best_estimator_.regressor_.named_steps["model"]
    ols_best = searches["OLS"].best_estimator_.regressor_.named_steps["model"]
    for ax, al, co, nm, ab, cf in ((axes[1, 0], r_alphas, r_coefs, "Ridge", best_r, ridge_best.coef_),
                                   (axes[1, 1], l_alphas, l_coefs, "Lasso", best_l, lasso_best.coef_)):
        ax.plot(al, co, lw=0.6, alpha=0.5)
        for j in np.argsort(-np.abs(cf))[:6]:
            ax.plot(al, co[:, j], lw=1.8, label=names[j])
        ax.axvline(ab, color="k", ls="--"); ax.set(xscale="log", xlabel="alpha", ylabel="coefficient (standardised features)",
                                                   title=f"{nm} coefficient paths (top-6 at selected alpha labelled)")
        ax.legend(fontsize=7)
    nnz = (l_coefs != 0).sum(1)
    chk = Lasso(alpha=l_alphas[len(l_alphas) // 2], max_iter=50000).fit(Xt, ylog)
    assert abs((chk.coef_ != 0).sum() - nnz[len(l_alphas) // 2]) <= 2, "lasso_path and Lasso disagree"
    axes[0, 2].plot(l_alphas, nnz, "o-"); axes[0, 2].axvline(best_l, color="r", ls="--")
    axes[0, 2].set(xscale="log", xlabel="alpha", ylabel="# non-zero coefficients", title=f"Lasso sparsity (of {Xt.shape[1]} features)")
    axes[1, 2].plot(r_alphas, np.linalg.norm(r_coefs, axis=1), label="Ridge  ||w||2")
    axes[1, 2].plot(l_alphas, np.abs(l_coefs).sum(1), label="Lasso ||w||1")
    axes[1, 2].set(xscale="log", yscale="log", xlabel="alpha", title="Coefficient norms (shrinkage)"); axes[1, 2].legend()
    fig.tight_layout(); fig.savefig(config.FIGURES / "q3_ridge_lasso.png", dpi=200); plt.close(fig)

    shrink = pd.DataFrame([
        {"model": "OLS", "alpha": 0.0, "n_features": Xt.shape[1], "n_nonzero": int((ols_best.coef_ != 0).sum()),
         "L2_norm": float(np.linalg.norm(ols_best.coef_)), "L1_norm": float(np.abs(ols_best.coef_).sum()),
         "max_abs_coef": float(np.abs(ols_best.coef_).max())},
        {"model": "Ridge", "alpha": best_r, "n_features": Xt.shape[1], "n_nonzero": int((ridge_best.coef_ != 0).sum()),
         "L2_norm": float(np.linalg.norm(ridge_best.coef_)), "L1_norm": float(np.abs(ridge_best.coef_).sum()),
         "max_abs_coef": float(np.abs(ridge_best.coef_).max())},
        {"model": "Lasso", "alpha": best_l, "n_features": Xt.shape[1], "n_nonzero": int((lasso_best.coef_ != 0).sum()),
         "L2_norm": float(np.linalg.norm(lasso_best.coef_)), "L1_norm": float(np.abs(lasso_best.coef_).sum()),
         "max_abs_coef": float(np.abs(lasso_best.coef_).max())}])
    save(shrink, "q3_shrinkage_summary", floats="%.4f")
    print("\nShrinkage / sparsity:\n", shrink.round(4).to_string(index=False))

    # correlated predictors: coefficients of the top correlated pairs under OLS / Ridge / Lasso
    feats = list(dict.fromkeys(f for a, b in pairs[["feature_a", "feature_b"]].head(6).to_numpy() for f in (a, b)))
    cc = pd.DataFrame({"OLS": ols_best.coef_, "Ridge": ridge_best.coef_, "Lasso": lasso_best.coef_}, index=names).loc[feats]
    save(cc.reset_index(names="feature"), "q3_correlated_pair_coefficients", floats="%.4f")
    print("\nCoefficients of highly correlated predictors (standardised, log-price target):\n", cc.round(4).to_string())

    # =============================================================== (c) complexity curves
    def tr_val(model):
        model.fit(Xtr, ytr)
        return rmsle(ytr, model.predict(Xtr)), rmsle(yval, model.predict(Xval))

    depth_rows = []
    for d in list(range(1, 21)) + [None]:
        tr, va = tr_val(make_reg_model(DecisionTreeRegressor(max_depth=d, random_state=SEED), num, cat, scale=False))
        depth_rows.append({"max_depth": 25 if d is None else d, "train_rmsle": tr, "val_rmsle": va})
    depth = pd.DataFrame(depth_rows)

    kfeat = []
    for k in [1, 2, 3, 5, 10, 20, 40, 80, 160, "all"]:
        sel = ("select", SelectKBest(f_regression, k=k))
        tr, va = tr_val(make_reg_model(LinearRegression(), num, cat, steps_after_prep=[sel]))
        kfeat.append({"k_features": Xt.shape[1] if k == "all" else k, "train_rmsle": tr, "val_rmsle": va})
    kfeat = pd.DataFrame(kfeat)

    poly = []
    for dgr in range(1, 9):
        pipe = Pipeline([("prep", ColumnTransformer([("g", Pipeline([("sc", StandardScaler()),
                                                                     ("poly", PolynomialFeatures(dgr, include_bias=False))]),
                                                      ["GrLivArea"])])),
                         ("model", LinearRegression())])
        m = TransformedTargetRegressor(regressor=pipe, func=np.log1p, inverse_func=np.expm1)
        tr, va = tr_val(m)
        poly.append({"degree": dgr, "train_rmsle": tr, "val_rmsle": va})
    poly = pd.DataFrame(poly)
    for nm, d in (("depth", depth), ("nfeatures", kfeat), ("polydegree", poly)):
        save(d, f"q3_complexity_{nm}", floats="%.4f")
    print("\nTree depth curve:\n", depth.round(4).to_string(index=False))
    print("\nOLS number-of-features curve:\n", kfeat.round(4).to_string(index=False))
    print("\nPolynomial degree (GrLivArea only):\n", poly.round(4).to_string(index=False))

    # learning curves (CV on train): OLS vs tuned Ridge / Lasso
    lc_models = {"OLS": searches["OLS"].best_estimator_, "Ridge": searches["Ridge"].best_estimator_,
                 "Lasso": searches["Lasso"].best_estimator_}
    sizes_grid = np.linspace(0.15, 1.0, 8)
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    for ax, (d, x, t) in zip(axes.ravel()[:3], ((depth, "max_depth", "Decision tree: depth (25 = unlimited)"),
                                                 (kfeat, "k_features", "OLS: number of selected features (selection inside pipeline)"),
                                                 (poly, "degree", "OLS on GrLivArea only: polynomial degree"))):
        ax.plot(d[x], d.train_rmsle, "o-", label="train"); ax.plot(d[x], d.val_rmsle, "s-", label="validation")
        ax.set(xlabel=x, ylabel="RMSLE", title=t, yscale="log"); ax.legend()
        if x == "k_features": ax.set_xscale("log")
    ax = axes[1, 1]
    lc_rows = []
    for (nm, est), c in zip(lc_models.items(), ("tab:red", "tab:blue", "tab:green")):
        ts, trs, vas = learning_curve(est, Xtr, ytr, train_sizes=sizes_grid, cv=kf, scoring=RMSLE_SCORER, n_jobs=-1)
        ax.plot(ts, -trs.mean(1), "--", color=c); ax.plot(ts, -vas.mean(1), "-o", color=c, label=nm)
        lc_rows += [{"model": nm, "n_train": int(n), "train_rmsle": -a, "cv_rmsle": -b} for n, a, b in zip(ts, trs.mean(1), vas.mean(1))]
    ax.set(xlabel="training set size", ylabel="RMSLE (dashed = train, solid = CV)", yscale="log", title="Learning curves"); ax.legend()
    fig.tight_layout(); fig.savefig(config.FIGURES / "q3_complexity_curves.png", dpi=200); plt.close(fig)
    lc = pd.DataFrame(lc_rows); save(lc, "q3_learning_curves", floats="%.4f")
    print("\nLearning curves:\n", lc.round(4).to_string(index=False))

    # =============================================================== (e) residual analysis
    cand = max(["OLS", "Ridge", "Lasso", "Random Forest"], key=lambda n: searches[n].best_score_)  # higher = lower CV RMSLE
    print(f"\nResidual-analysis candidate (best CV RMSLE): {cand}")
    pred = searches[cand].predict(Xval)
    d = Xval[[c for c in SHOW if c in Xval.columns]].copy()
    d.insert(0, "row", Xval.index)
    d["y_true"], d["y_pred"] = yval.to_numpy(), pred
    d["residual_usd"] = d.y_true - d.y_pred
    d["pct_error"] = 100 * d.residual_usd / d.y_true
    d["log_residual"] = np.log1p(d.y_true) - np.log1p(d.y_pred)
    big = pd.concat([d.reindex(d.residual_usd.abs().sort_values(ascending=False).index).head(5).assign(criterion="largest |residual| in USD"),
                     d.reindex(d.log_residual.abs().sort_values(ascending=False).index).head(5).assign(criterion="largest |log residual| (relative error)")])
    big.insert(0, "model", cand)
    big.to_csv(config.TABLES / "q3_largest_residuals_val.csv", index=False)
    print("\nLargest validation residuals:\n", big.round(3).to_string(index=False))

    rho_usd = spearmanr(d.y_pred, d.residual_usd.abs())[0]
    rho_log = spearmanr(d.y_pred, d.log_residual.abs())[0]
    print(f"Spearman(pred, |residual USD|) = {rho_usd:.3f};  Spearman(pred, |log residual|) = {rho_log:.3f}")

    fig, ax = plt.subplots(1, 3, figsize=(17, 5))
    lim = [0, max(d.y_true.max(), d.y_pred.max()) * 1.05]
    ax[0].scatter(d.y_pred, d.y_true, s=10, alpha=.6); ax[0].plot(lim, lim, "k--")
    ax[0].set(xlabel="predicted price (USD)", ylabel="actual price (USD)", title=f"{cand}: predicted vs actual (validation)")
    ax[1].scatter(d.y_pred, d.residual_usd, s=10, alpha=.6); ax[1].axhline(0, color="k")
    ax[1].set(xlabel="predicted price (USD)", ylabel="residual = actual - predicted (USD)", title="Residuals vs predictions")
    ax[2].scatter(np.log1p(d.y_pred), d.log_residual, s=10, alpha=.6); ax[2].axhline(0, color="k")
    ax[2].set(xlabel="log1p(predicted price)", ylabel="log1p(actual) - log1p(predicted)", title="Residuals on the log scale")
    for _, r in big.drop_duplicates("row").iterrows():
        ax[0].annotate(str(int(r.row)), (r.y_pred, r.y_true), fontsize=7, color="r")
        ax[1].annotate(str(int(r.row)), (r.y_pred, r.residual_usd), fontsize=7, color="r")
    fig.tight_layout(); fig.savefig(config.FIGURES / "q3_pred_vs_actual_residuals.png", dpi=200); plt.close(fig)

    # =============================================================== extra: log vs raw target
    abl = []
    for label, log, prefix in (("log1p target", True, P), ("raw target", False, "model__")):
        gs = GridSearchCV(make_reg_model(Ridge(), num, cat, log_target=log), {prefix + "alpha": ridge_alphas},
                          scoring=RMSLE_SCORER, cv=kf, n_jobs=-1).fit(Xtr, ytr)
        abl.append({"target": label, "best_alpha": gs.best_params_[prefix + "alpha"], "cv_rmsle": -gs.best_score_,
                    **reg_metrics(yval, gs.predict(Xval))})
    abl = pd.DataFrame(abl); save(abl, "q3_target_transform_ablation")
    print("\nRidge: log vs raw target (validation):\n", abl.round(4).to_string(index=False))
    print(f"\ndone in {time.time() - t0:.0f}s; test partition not used")


if __name__ == "__main__":
    main()
