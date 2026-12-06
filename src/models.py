"""Model factory and tuning grids shared by Q2, Q4 and Q5.

Every model is a complete pipeline (preprocessing + optional training-only
resampling + estimator), so fitting it on a training fold learns *all*
statistics from that fold only.
"""
from __future__ import annotations

import warnings

from imblearn.pipeline import Pipeline
from imblearn.under_sampling import RandomUnderSampler
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (AdaBoostClassifier, GradientBoostingClassifier,
                              RandomForestClassifier)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import BernoulliNB, GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline as SkPipeline
from sklearn.preprocessing import KBinsDiscretizer, OneHotEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.class_weight import compute_sample_weight

from src import config
from src.preprocessing import build_preprocessor

warnings.filterwarnings("ignore", message=".*Bins whose width are too small.*")
warnings.filterwarnings("ignore", message=".*Feature .* is constant.*")

# Metric used to choose hyper-parameters everywhere (threshold 0.5 on predict()).
SELECTION_METRIC = "f1_macro"

MODEL_LABELS = {
    "dummy": "Dummy (majority)",
    "logreg": "Logistic Regression",
    "nb_gauss": "Naive Bayes (Gaussian)",
    "nb_bern": "Naive Bayes (Bernoulli, binned)",
    "knn": "k-NN",
    "dt": "Decision Tree",
    "rf": "Random Forest",
    "ada": "AdaBoost",
    "gb": "Gradient Boosting",
}

# Q2-b grids. Keys follow sklearn's  <step>__<param>  convention.
# nb_gauss has a single numeric parameter; its 'second comparison' is the
# representation, i.e. nb_gauss (raw standardised numerics) vs nb_bern (binned).
GRIDS = {
    "dummy": {},
    # Grids were widened after a first run showed optima on the grid boundary
    # (LogReg C=10, kNN k=5, Bernoulli NB n_bins=10 and alpha=0.01). Report this in the paper.
    "logreg": {"model__C": [0.01, 0.1, 1, 10, 100], "model__class_weight": [None, "balanced"]},
    "nb_gauss": {"model__var_smoothing": [1e-9, 1e-7, 1e-5, 1e-3, 1e-1, 1.0]},
    "nb_bern": {"prep__num__bin__n_bins": [3, 5, 10, 20], "model__alpha": [0.001, 0.01, 0.1, 1.0, 10.0]},
    # Q4 grids for dt / rf (boosting grids live in scripts/q4_trees_ensembles.py because
    # n_estimators is evaluated with staged predictions instead of separate fits)
    "dt": {"model__criterion": ["gini", "entropy"],  # 'log_loss' is identical to 'entropy' in sklearn
           "model__max_depth": [3, 5, 7, 10, 15, None],
           "model__min_samples_leaf": [1, 5, 20, 50, 100],
           "model__ccp_alpha": [0.0, 1e-4, 5e-4, 1e-3],
           "model__class_weight": [None, "balanced"]},
    # n_estimators is fixed at 100 inside the grid (cost); its effect is studied separately in Q4-c.
    "rf": {"model__max_depth": [8, 16, None],
           "model__max_features": ["sqrt", "log2", 0.3],
           "model__class_weight": [None, "balanced_subsample"]},
    "knn": {"model__n_neighbors": [3, 5, 15, 31, 61, 101], "model__weights": ["uniform", "distance"]},
}


class BalancedWeightWrapper(ClassifierMixin, BaseEstimator):
    """Fits `estimator` with 'balanced' sample weights computed from the y it is
    given (so, inside CV, from the training fold only) when balanced=True.
    Lets AdaBoost / GradientBoosting, which have no class_weight argument,
    handle class imbalance the same way as class_weight='balanced' elsewhere."""

    def __init__(self, estimator=None, balanced=False):
        self.estimator = estimator
        self.balanced = balanced

    def fit(self, X, y):
        est = clone(self.estimator)
        if self.balanced:
            est.fit(X, y, sample_weight=compute_sample_weight("balanced", y))
        else:
            est.fit(X, y)
        self.estimator_, self.classes_ = est, est.classes_
        return self

    def predict_proba(self, X):
        return self.estimator_.predict_proba(X)

    def predict(self, X):
        return self.estimator_.predict(X)

    @property
    def feature_importances_(self):
        return self.estimator_.feature_importances_


def build_binned_preprocessor(num_cols, cat_cols) -> ColumnTransformer:
    """All-binary representation for Bernoulli NB: numeric features are
    quantile-binned (bin edges learned on the training fold) and one-hot
    encoded; categoricals are one-hot encoded."""
    num = SkPipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("bin", KBinsDiscretizer(n_bins=5, encode="onehot-dense", strategy="quantile")),
    ])
    cat = SkPipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer([("num", num, list(num_cols)), ("cat", cat, list(cat_cols))],
                             verbose_feature_names_out=False)


def make_model(name: str, num_cols, cat_cols, resample: bool = False, **params) -> Pipeline:
    """Build an (unfitted) pipeline. `params` use the grid-key convention.

    resample=True inserts RandomUnderSampler after preprocessing; imblearn only
    applies it while fitting, so validation/test rows are never resampled and
    inside CV only the training part of each fold is.
    """
    if name == "dummy":
        prep, est = build_preprocessor(num_cols, cat_cols), DummyClassifier(strategy="most_frequent")
    elif name == "logreg":
        prep = build_preprocessor(num_cols, cat_cols)
        est = LogisticRegression(max_iter=2000, random_state=config.SEED)
    elif name == "nb_gauss":
        prep, est = build_preprocessor(num_cols, cat_cols), GaussianNB()
    elif name == "nb_bern":
        prep, est = build_binned_preprocessor(num_cols, cat_cols), BernoulliNB()
    elif name == "knn":
        prep, est = build_preprocessor(num_cols, cat_cols), KNeighborsClassifier()
    elif name == "dt":
        prep = build_preprocessor(num_cols, cat_cols, scale=False)  # trees: no scaling needed
        est = DecisionTreeClassifier(random_state=config.SEED)
    elif name == "rf":
        prep = build_preprocessor(num_cols, cat_cols, scale=False)
        est = RandomForestClassifier(n_estimators=100, n_jobs=1, random_state=config.SEED)
    elif name in ("ada", "gb"):
        # plain keys: n_estimators, learning_rate, max_depth, balanced
        prep = build_preprocessor(num_cols, cat_cols, scale=False)
        p = dict(params); params = {}
        depth, kw = p["max_depth"], dict(n_estimators=p["n_estimators"],
                                         learning_rate=p["learning_rate"], random_state=config.SEED)
        if name == "ada":
            base = AdaBoostClassifier(estimator=DecisionTreeClassifier(
                max_depth=depth, random_state=config.SEED), **kw)
        else:
            base = GradientBoostingClassifier(max_depth=depth, **kw)
        est = BalancedWeightWrapper(base, balanced=p.get("balanced", False))
    else:
        raise ValueError(f"unknown model {name!r}")
    steps = [("prep", prep)]
    if resample:
        steps.append(("sampler", RandomUnderSampler(random_state=config.SEED)))
    steps.append(("model", est))
    pipe = Pipeline(steps)
    return pipe.set_params(**params) if params else pipe
