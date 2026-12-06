"""Finalized (frozen) classification candidates for Q5.

Hyper-parameters are read from the JSON files written by Q2 and Q4; nothing is
re-tuned here. All candidates are fitted on the TRAINING partition only.
"""
from __future__ import annotations

import json
import time

import numpy as np

from src import config
from src.models import make_model

CANDIDATES = ["logreg", "nb_gauss", "dt", "rf", "ada", "gb"]


def load_params() -> dict:
    q2 = json.load(open(config.TABLES / "q2_best_params.json"))
    q4 = json.load(open(config.TABLES / "q4_best_params.json"))
    return {**{k: q2[k] for k in ("logreg", "nb_gauss")}, **{k: q4[k] for k in ("dt", "rf", "ada", "gb")}}


def build_candidates(num_cols, cat_cols, names=CANDIDATES, with_dummy=False) -> dict:
    params = load_params()
    out = {n: make_model(n, num_cols, cat_cols, **params[n]) for n in names}
    if with_dummy:
        out["dummy"] = make_model("dummy", num_cols, cat_cols)
    return out


def time_fit_predict(model, X, y, Xv):
    """(fit seconds, inference ms per 1000 rows = median of 3 predict_proba calls)."""
    t = time.perf_counter(); model.fit(X, y); fit = time.perf_counter() - t
    inf = []
    for _ in range(3):
        t = time.perf_counter(); model.predict_proba(Xv); inf.append(time.perf_counter() - t)
    return fit, 1000 * np.median(inf) / len(Xv) * 1000
