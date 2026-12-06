"""Q5-e: ONE final evaluation of all frozen candidates on the untouched TEST partition.

Run only at the very end, after tables/q5_frozen_selection.json exists and every
analysis/decision in the report is final:
    python -m scripts.q5_final_test

All candidates (hyper-parameters read from the Q2/Q4 JSON files) are fitted on the
training partition and scored on the test partition exactly once. The selected model is
the one stored in q5_frozen_selection.json, i.e. chosen WITHOUT test information.
A lock file prevents accidental re-runs (use --force only if you must, and say so in the report).
"""
from __future__ import annotations

import argparse
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix, f1_score,
                             precision_recall_fscore_support, roc_auc_score)

from scripts.q5_robustness_selection import macro_f1_bootstrap, save
from src import config
from src.candidates import build_candidates
from src.data import get_feature_types, load_bank_split
from src.models import MODEL_LABELS

LOCK = config.TABLES / "q5_final_test_LOCK.txt"


def main(force: bool):
    frozen_path = config.TABLES / "q5_frozen_selection.json"
    if not frozen_path.exists():
        sys.exit("tables/q5_frozen_selection.json not found: run scripts.q5_robustness_selection (full run) first.")
    if LOCK.exists() and not force:
        sys.exit(f"{LOCK.name} exists: the test set was already evaluated. Re-running would break the "
                 "'evaluate once' protocol. Use --force only if you must, and disclose it in the report.")
    frozen = json.load(open(frozen_path))
    data = load_bank_split(drop_leaky=True)
    (Xtr, ytr), (Xte, yte) = data["train"], data["test"]
    num, cat = get_feature_types(Xtr)
    cands = build_candidates(num, cat, names=frozen["candidates"], with_dummy=True)
    y = yte.to_numpy()
    rng = np.random.default_rng(config.SEED)
    idx = rng.integers(0, len(y), size=(2000, len(y)), dtype=np.int32)   # paired-bootstrap resamples of test rows

    rows = []
    for name, model in cands.items():
        model.fit(Xtr, ytr)
        proba, pred = model.predict_proba(Xte)[:, 1], model.predict(Xte)
        p, r, f, _ = precision_recall_fscore_support(y, pred, labels=[0, 1], zero_division=0)
        tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
        f1b = macro_f1_bootstrap(y, pred, idx)
        rows.append({"model": MODEL_LABELS[name], "selected": name == frozen["selected_model"],
                     "macro_f1": f1_score(y, pred, average="macro"),
                     "macro_f1_ci_low": np.percentile(f1b, 2.5), "macro_f1_ci_high": np.percentile(f1b, 97.5),
                     "accuracy": accuracy_score(y, pred), "roc_auc": roc_auc_score(y, proba),
                     "pr_auc": average_precision_score(y, proba), "precision_yes": p[1], "recall_yes": r[1],
                     "f1_yes": f[1], "recall_no": r[0], "TN": tn, "FP": fp, "FN": fn, "TP": tp})
        if name == frozen["selected_model"]:
            cm = confusion_matrix(y, pred, labels=[0, 1])
            fig, ax = plt.subplots(figsize=(4.2, 3.8))
            ax.imshow(cm / cm.sum(1, keepdims=True), cmap="Blues", vmin=0, vmax=1)
            for i in range(2):
                for j in range(2):
                    ax.text(j, i, f"{cm[i, j]}\n({100 * cm[i, j] / cm[i].sum():.1f}%)", ha="center", va="center",
                            color="white" if cm[i, j] / cm[i].sum() > 0.5 else "black")
            ax.set_xticks([0, 1], ["pred no", "pred yes"]); ax.set_yticks([0, 1], ["true no", "true yes"])
            ax.set_title(f"TEST confusion matrix: {MODEL_LABELS[name]}", fontsize=9)
            fig.tight_layout(); fig.savefig(config.FIGURES / "q5_test_confusion_selected.png", dpi=200); plt.close(fig)
    res = pd.DataFrame(rows)
    save(res, "q5_final_test_metrics")
    LOCK.write_text("The test partition was evaluated once by scripts.q5_final_test. Do not re-run.\n")
    pd.set_option("display.width", 250)
    print(f"Selected model (frozen before test): {frozen['selected_label']}\n")
    print(res.drop(columns=["TN", "FP", "FN", "TP"]).round(4).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--force", action="store_true")
    main(ap.parse_args().force)
