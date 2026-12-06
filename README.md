# CENG 463 – Machine Learning Take-Home Midterm

## Setup
```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Data
| Question | Dataset | File to place in `data/raw/` |
|---|---|---|
| Q1, Q2, Q4, Q5 | UCI Bank Marketing (https://archive.ics.uci.edu/dataset/222/bank+marketing) | `bank-additional-full.csv` (inside `bank-additional.zip`) |
| Q3 | Ames Housing | *(added in a later step)* |

## Reproduce (run from the project root, in this order)
```bash
python -m scripts.q1_audit_and_split   # audit tables + FROZEN train/val/test split
```

## Project layout
```
src/config.py         seed, paths, split ratios (single source of truth)
src/data.py           loading, deduplication, split creation and loading
src/preprocessing.py  leakage-safe ColumnTransformer / Pipeline builders
src/audit.py          audit-table and split-deviation helpers
scripts/              one script per question part
data/splits/          frozen split indices (bank_split.npz + meta json)
tables/, figures/     all generated outputs used in the report
report/               LaTeX source and compiled PDF
```

## Protocol
* Global seed: `SEED = 42` (`src/config.py`).
* Exact duplicate rows are removed **before** splitting.
* Stratified 60 / 20 / 20 train / validation / test split; indices stored in `data/splits/`.
* All preprocessing is fitted inside sklearn `Pipeline`s on training data only.
* `duration` is excluded from all valid models (post-call information).
* The test partition is used exactly once, in the final evaluation (Q5-e).
