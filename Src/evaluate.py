"""
evaluate.py - Measure performance and fairness of System A and System B.

Usage (from the project folder, with the virtual environment active):
    python src/evaluate.py

Reads:   results/predictions.csv   (made by train_models.py)
Writes:  results/performance.csv   - accuracy, precision, recall, F1, balanced accuracy
         results/fairness.csv      - demographic parity and equal opportunity
         results/group_rates.csv   - rates for each group (women, men, White, non-White)
         results/results.md        - all tables in one file, ready for the paper

Fairness measures
- Demographic parity: the share of each group predicted >50K
  (the "selection rate"). Reported as the difference between groups
  (0 = equal) and the ratio (lower rate / higher rate; 1 = equal,
  below 0.8 is often treated as a warning sign).
- Equal opportunity: the true-positive rate (recall) in each group, i.e.
  of the people who really earn >50K, the share the system finds.
  Reported as the difference between groups (0 = equal).

Race is compared as White vs non-White, because the other race groups
are too small on their own (as few as 353 people) for reliable rates.
"""

from pathlib import Path

import pandas as pd
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, confusion_matrix,
    f1_score, precision_score, recall_score,
)

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"

SYSTEMS = {"System A": "pred_a", "System B": "pred_b"}


def performance(y_true, y_pred) -> dict:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "Recall": recall_score(y_true, y_pred, zero_division=0),
        "F1": f1_score(y_true, y_pred, zero_division=0),
        "Balanced accuracy": balanced_accuracy_score(y_true, y_pred),
        "TP": tp, "FP": fp, "FN": fn, "TN": tn,
    }


def group_rates(df: pd.DataFrame, pred: str, group: str) -> pd.DataFrame:
    rows = []
    for value, g in df.groupby(group):
        positives = g[g["y_true"] == 1]
        rows.append({
            "Group": value,
            "People": len(g),
            "Actual >50K rate": g["y_true"].mean(),
            "Selection rate (predicted >50K)": g[pred].mean(),
            "True-positive rate (recall)": positives[pred].mean(),
        })
    return pd.DataFrame(rows)


def fairness(rates: pd.DataFrame, unprivileged: str, privileged: str) -> dict:
    u = rates.set_index("Group").loc[unprivileged]
    p = rates.set_index("Group").loc[privileged]
    sel_u, sel_p = u["Selection rate (predicted >50K)"], p["Selection rate (predicted >50K)"]
    tpr_u, tpr_p = u["True-positive rate (recall)"], p["True-positive rate (recall)"]
    return {
        "Demographic parity difference": sel_p - sel_u,
        "Demographic parity ratio": sel_u / sel_p if sel_p > 0 else float("nan"),
        "Equal opportunity difference": tpr_p - tpr_u,
    }


def main() -> None:
    df = pd.read_csv(RESULTS / "predictions.csv")
    df["race_group"] = df["race"].where(df["race"] == "White", "Non-White")

    perf_rows, fair_rows, rate_tables = [], [], []
    for system, pred in SYSTEMS.items():
        perf_rows.append({"System": system, **performance(df["y_true"], df[pred])})

        for attribute, column, unpriv, priv in [
            ("Sex", "sex", "Female", "Male"),
            ("Race", "race_group", "Non-White", "White"),
        ]:
            rates = group_rates(df, pred, column)
            rate_tables.append(rates.assign(System=system, Attribute=attribute))
            fair_rows.append({"System": system, "Attribute": f"{attribute} ({unpriv} vs {priv})",
                              **fairness(rates, unpriv, priv)})

    perf = pd.DataFrame(perf_rows)
    fair = pd.DataFrame(fair_rows)
    rates_all = pd.concat(rate_tables)[
        ["System", "Attribute", "Group", "People", "Actual >50K rate",
         "Selection rate (predicted >50K)", "True-positive rate (recall)"]]

    perf.to_csv(RESULTS / "performance.csv", index=False)
    fair.to_csv(RESULTS / "fairness.csv", index=False)
    rates_all.to_csv(RESULTS / "group_rates.csv", index=False)

    perf_md = perf[["System", "Accuracy", "Precision", "Recall", "F1", "Balanced accuracy"]]
    cm_md = perf[["System", "TP", "FP", "FN", "TN"]]
    lines = [
        "# Results on the test set (15,060 people)", "",
        "## Table 1. Predictive performance", "",
        perf_md.to_markdown(index=False, floatfmt=".3f"), "",
        "## Table 2. Confusion matrices", "",
        "TP = correctly predicted >50K, FP = wrongly predicted >50K, "
        "FN = missed >50K, TN = correctly predicted <=50K.", "",
        cm_md.to_markdown(index=False), "",
        "## Table 3. Fairness", "",
        "Differences: privileged group minus unprivileged group (0 = equal). "
        "Ratio: unprivileged / privileged selection rate (1 = equal; below 0.8 is a common warning threshold).", "",
        fair.to_markdown(index=False, floatfmt=".3f"), "",
        "## Table 4. Rates by group", "",
        rates_all.to_markdown(index=False, floatfmt=".3f"), "",
    ]
    text = "\n".join(lines)
    (RESULTS / "results.md").write_text(text, encoding="utf-8")
    print(text)
    print("Saved: results/results.md, performance.csv, fairness.csv, group_rates.csv")


if __name__ == "__main__":
    main()
