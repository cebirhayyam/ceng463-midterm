"""Global configuration shared by every script and notebook.

Change values here only; never hard-code seeds, paths or split ratios elsewhere.
"""
from pathlib import Path

# ---------------------------------------------------------------- reproducibility
SEED = 42

# ---------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
DATA_SPLITS = ROOT / "data" / "splits"
TABLES = ROOT / "tables"
FIGURES = ROOT / "figures"

# ---------------------------------------------------------------- classification dataset (Q1, Q2, Q4, Q5)
# UCI Bank Marketing, file "bank-additional-full.csv" (semicolon-separated).
BANK_CSV = DATA_RAW / "bank-additional-full.csv"
BANK_TARGET = "y"
BANK_POSITIVE_LABEL = "yes"

# 'duration' is only known AFTER the call ends, so it cannot be used for a
# realistic prediction. It is excluded from all valid models and used only in
# the explicitly labelled INVALID leakage demonstration (Q1-d).
BANK_LEAKY_COLS = ["duration"]

# ---------------------------------------------------------------- split protocol
TEST_SIZE = 0.20   # fraction of all (deduplicated) rows
VAL_SIZE = 0.20    # fraction of all (deduplicated) rows
DROP_EXACT_DUPLICATES = True  # drop before splitting so copies cannot land in train AND test

# number of seeds used to compare stratified vs. ordinary random splitting (Q1-b)
N_SPLIT_COMPARISON_SEEDS = 100

# ---------------------------------------------------------------- regression dataset (Q3)
# Ames Housing, Kaggle "House Prices: Advanced Regression Techniques" train.csv (1460 x 81)
AMES_CSV = DATA_RAW / "train.csv"
AMES_TARGET = "SalePrice"
AMES_ID = "Id"
AMES_N_TARGET_BINS = 10   # target deciles used to stratify the regression split
