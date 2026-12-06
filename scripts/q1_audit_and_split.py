"""Q1 (a) + (b): dataset audit and the frozen train/validation/test split.

Run from the project root:
    python -m scripts.q1_audit_and_split

Outputs
    tables/q1_audit.{csv,tex}              per-column audit table
    tables/q1_class_distribution.{csv,tex} class counts on the deduplicated data
    tables/q1_duplicates.json              duplicate statistics
    tables/q1_split_sizes.{csv,tex}        exact partition sizes + class shares
    tables/q1_split_comparison.{csv,tex}   stratified vs random deviation over many seeds
    data/splits/bank_split.npz             FROZEN indices used by Q1, Q2, Q4, Q5
"""
import json

import numpy as np
import pandas as pd

from src import audit, config, data


def save(df: pd.DataFrame, name: str, index: bool = False) -> None:
    config.TABLES.mkdir(parents=True, exist_ok=True)
    df.to_csv(config.TABLES / f"{name}.csv", index=index)
    df.to_latex(config.TABLES / f"{name}.tex", index=index, float_format="%.2f")


def main() -> None:
    # ------------------------------------------------------------ (a) audit
    raw = data.load_bank_raw()
    print(f"Raw shape: {raw.shape}")

    # Documented facts from the UCI dataset description; verify them yourself.
    domain_notes = {
        "duration": "LEAKAGE: known only after the call ends -> excluded from valid models",
        "pdays": "999 = client not previously contacted (sentinel, not a real number of days)",
    }
    audit_df = audit.audit_table(raw, config.BANK_TARGET, domain_notes)

    # Automatic flags (generic rules, applied to every column)
    auto = []
    for _, r in audit_df.iterrows():
        flags = []
        if r["top_value_pct"] >= 95:
            flags.append("near-constant")
        if r["pct_missing_total"] > 0:
            flags.append("has missing/unknown")
        if r["type"] == "numeric" and r["top_value"] == r["max"] and r["top_value_pct"] > 50:
            flags.append("possible sentinel at max")
        auto.append("; ".join(flags))
    audit_df["auto_flags"] = auto
    save(audit_df, "q1_audit")
    print(audit_df.to_string(index=False))

    df, dup_info = data.deduplicate(raw)
    with open(config.TABLES / "q1_duplicates.json", "w") as f:
        json.dump(dup_info, f, indent=2)
    print("\nDuplicates:", dup_info)

    y = df[config.BANK_TARGET]
    cls = audit.class_distribution(y)
    save(cls, "q1_class_distribution", index=True)
    print("\nClass distribution (deduplicated):\n", cls)

    # ------------------------------------------------------------ (b) frozen split
    split = data.make_split(y, seed=config.SEED, stratify=True)
    assert set(split["train"]).isdisjoint(split["val"])
    assert set(split["train"]).isdisjoint(split["test"])
    assert set(split["val"]).isdisjoint(split["test"])

    size_rows = []
    for part, idx in split.items():
        share = y.loc[idx].value_counts(normalize=True)
        size_rows.append({
            "partition": part, "n": len(idx),
            "pct_of_data": round(100 * len(idx) / len(y), 2),
            **{f"pct_class_{c}": round(100 * share.get(c, 0), 3) for c in sorted(y.unique())},
        })
    sizes = pd.DataFrame(size_rows)
    save(sizes, "q1_split_sizes")
    print("\nFrozen split:\n", sizes.to_string(index=False))

    data.save_split(split, meta={
        "seed": config.SEED, "stratified": True,
        "test_size": config.TEST_SIZE, "val_size": config.VAL_SIZE,
        "dropped_exact_duplicates": config.DROP_EXACT_DUPLICATES,
        "sizes": {k: int(len(v)) for k, v in split.items()},
        **dup_info,
    })

    # ------------------------------------------------------------ (b) stratified vs random
    rows = []
    for seed in range(config.N_SPLIT_COMPARISON_SEEDS):
        for strat in (True, False):
            dev = audit.split_deviation(y, data.make_split(y, seed=seed, stratify=strat))
            rows.append({"seed": seed, "method": "stratified" if strat else "random", **dev})
    long = pd.DataFrame(rows)
    long.to_csv(config.TABLES / "q1_split_comparison_all_seeds.csv", index=False)

    summary = (long.melt(id_vars=["seed", "method"], var_name="partition",
                         value_name="max_abs_dev_pp")
               .groupby(["method", "partition"])["max_abs_dev_pp"]
               .agg(["mean", "std", "max"]).round(3).reset_index())
    save(summary, "q1_split_comparison")
    print(f"\nClass-proportion deviation over {config.N_SPLIT_COMPARISON_SEEDS} seeds "
          "(percentage points):\n", summary.to_string(index=False))


if __name__ == "__main__":
    main()
