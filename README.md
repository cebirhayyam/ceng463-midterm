# CENG 463 – Machine Learning Take-Home Midterm

Leakage-safe evaluation, model comparison and model selection on
UCI Bank Marketing (classification) and Ames Housing (regression).
Report: `report/main.tex` (compiled PDF: `report/main.pdf`).

## Setup (Python 3.12)
```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt    # exact versions are pinned
```

## Data (place in `data/raw/`)
| Question | Dataset | File |
|---|---|---|
| Q1, Q2, Q4, Q5 | UCI Bank Marketing (https://archive.ics.uci.edu/dataset/222/bank+marketing) | `bank-additional-full.csv` (inside `bank-additional.zip`) |
| Q3 | Ames Housing (Kaggle "House Prices", https://www.kaggle.com/c/house-prices-advanced-regression-techniques) | `train.csv` |

## Reproduce (run from the project root, in this order)
```bash
python -m scripts.q1_audit_and_split        # audit tables + FROZEN train/val/test split (bank)
python -m scripts.q1_leakage_demo           # leakage experiments E1-E3
python -m scripts.q2_classifiers            # Q2: LR / NB / kNN / Dummy, imbalance, error analysis
python -m scripts.q3_regression             # Q3: Ames regression (creates its own frozen split)
python -m scripts.q4_trees_ensembles        # Q4: DT / RF / AdaBoost / GB (~10 min); writes best params
python -m scripts.q5_robustness_selection   # Q5 a-d: CV, noise, bootstrap, selection; freezes the choice
python -m scripts.q5_final_test             # Q5-e: SINGLE test evaluation (refuses to run twice)
python -m scripts.env_summary               # tables/environment.{json,txt}
python -m scripts.make_report_tables        # compact LaTeX tables used by the report
```
`scripts.q4_trees_ensembles --quick` and `scripts.q5_robustness_selection --quick` are smoke tests only
(sub-sampled data; not used for any reported number). Outputs go to `tables/` and `figures/`.

The final test evaluation writes `tables/q5_final_test_LOCK.txt`; delete it only to
deliberately re-run (`--force` also works) – the report's numbers come from a single run.

## Project layout
```
src/config.py         seed, paths, split ratios (single source of truth)
src/data.py           Bank loading, deduplication, split creation and loading
src/regression.py     Ames loading, split, regression models, RMSLE
src/preprocessing.py  leakage-safe ColumnTransformer / Pipeline builders
src/models.py         classifier factories and hyper-parameter grids
src/candidates.py     frozen candidates for Q5
src/audit.py          audit-table and split-deviation helpers
scripts/              one script per question part
data/raw/             the two datasets (see above)
data/splits/          frozen split indices
tables/, figures/     all generated outputs used in the report
report/               LaTeX source (main.tex, protocol_diagram.tex) and compiled PDF
```

## Protocol
* Global seed: `SEED = 42` (`src/config.py`).
* Exact duplicate rows are removed **before** splitting.
* Stratified 60 / 20 / 20 train / validation / test split; indices stored in `data/splits/`.
* All preprocessing and resampling are fitted inside `Pipeline`s on training data only.
* `duration` is excluded from all valid Bank Marketing models (post-call information).
* Hyper-parameters are tuned by 5-fold CV on the training part; models are compared on validation.
* The test partition is used exactly once, in the final evaluation (`q5_final_test`).

## Environment
See `tables/environment.txt` (Windows 10, Python 3.12.1, scikit-learn 1.9.1, ...).
