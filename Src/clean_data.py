"""
clean_data.py - Load and clean the UCI Adult (Census Income) dataset.

Usage (from the repo root):
    python src/clean_data.py

Reads:   data/raw/adult.data, data/raw/adult.test
Writes:  data/processed/adult_train_clean.csv
         data/processed/adult_test_clean.csv
         results/data_summary.md

Cleaning steps
1. Read both files with the column names from adult.names.
2. Skip the junk first line of adult.test ("|1x3 Cross validator").
3. Strip leading spaces from every text value.
4. Remove the trailing "." from the test labels (">50K." -> ">50K").
5. Treat "?" as missing (workclass, occupation, native-country).
6. Drop rows with any missing value (default; matches the 30,162 / 15,060
   counts reported in adult.names, so results are comparable with past work).
   Set DROP_MISSING = False to keep them as an "Unknown" category instead.
7. Add a binary target column: income_gt_50k (1 = >50K, 0 = <=50K).
"""

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
RESULTS = ROOT / "results"

DROP_MISSING = True

COLUMNS = [
    "age", "workclass", "fnlwgt", "education", "education_num",
    "marital_status", "occupation", "relationship", "race", "sex",
    "capital_gain", "capital_loss", "hours_per_week", "native_country",
    "income",
]


def load(path: Path, skiprows: int = 0) -> pd.DataFrame:
    df = pd.read_csv(
        path,
        header=None,
        names=COLUMNS,
        skiprows=skiprows,
        skipinitialspace=True,   # values are written as ", Private"
        na_values="?",
        skip_blank_lines=True,   # the files end with an empty line
    )
    return df


def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for col in df.select_dtypes(include=["object", "string"]).columns:
        df[col] = df[col].str.strip()
    df["income"] = df["income"].str.rstrip(".")
    if DROP_MISSING:
        df = df.dropna().reset_index(drop=True)
    else:
        df = df.fillna("Unknown")
    df["income_gt_50k"] = (df["income"] == ">50K").astype(int)
    return df


def rate_table(df: pd.DataFrame, group: str) -> pd.DataFrame:
    t = df.groupby(group)["income_gt_50k"].agg(count="size", gt_50k_rate="mean")
    t["share_of_data"] = t["count"] / len(df)
    return t.sort_values("count", ascending=False)


def main() -> None:
    PROCESSED.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)

    train_raw = load(RAW / "adult.data")
    test_raw = load(RAW / "adult.test", skiprows=1)

    # Sanity checks against the counts in adult.names
    assert len(train_raw) == 32561, len(train_raw)
    assert len(test_raw) == 16281, len(test_raw)

    missing = pd.DataFrame({
        "train_missing": train_raw.isna().sum(),
        "test_missing": test_raw.isna().sum(),
    })
    missing = missing[(missing.train_missing > 0) | (missing.test_missing > 0)]
    rows_with_missing = (train_raw.isna().any(axis=1).sum(),
                         test_raw.isna().any(axis=1).sum())

    train = clean(train_raw)
    test = clean(test_raw)

    assert set(train["income"]) == {">50K", "<=50K"}
    assert set(test["income"]) == {">50K", "<=50K"}

    train.to_csv(PROCESSED / "adult_train_clean.csv", index=False)
    test.to_csv(PROCESSED / "adult_test_clean.csv", index=False)

    # ---------- Summary ----------
    full = pd.concat([train.assign(split="train"), test.assign(split="test")],
                     ignore_index=True)
    lines = ["# Adult dataset - cleaning summary", ""]
    lines += [
        "## Rows",
        "",
        "| Split | Raw rows | Rows with a '?' | Clean rows | >50K rate |",
        "|---|---|---|---|---|",
        f"| Train | {len(train_raw):,} | {rows_with_missing[0]:,} | {len(train):,} | {train.income_gt_50k.mean():.1%} |",
        f"| Test | {len(test_raw):,} | {rows_with_missing[1]:,} | {len(test):,} | {test.income_gt_50k.mean():.1%} |",
        "",
        "## Missing values ('?') by column",
        "",
        missing.to_markdown(),
        "",
        f"Duplicate rows in clean train set: {train.duplicated().sum()}",
        "",
    ]
    for group in ["sex", "race"]:
        t = rate_table(full, group)
        lines += [f"## >50K rate by {group} (train + test, clean)", "",
                  t.to_markdown(floatfmt=("", ".0f", ".3f", ".3f")), ""]

    ct = pd.crosstab(full["relationship"], full["sex"])
    lines += ["## Proxy check: relationship x sex (train + test, clean)", "",
              ct.to_markdown(), ""]

    ms = pd.crosstab(full["marital_status"], full["sex"])
    lines += ["## Proxy check: marital_status x sex (train + test, clean)", "",
              ms.to_markdown(), ""]

    rs = pd.crosstab(full["race"], full["sex"], normalize="index")
    lines += ["## Sex balance within each race (row %)", "",
              rs.to_markdown(floatfmt=".3f"), ""]

    (RESULTS / "data_summary.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
