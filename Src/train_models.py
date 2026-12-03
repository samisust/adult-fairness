"""
train_models.py - Train System A and System B with RIPPER.

Usage (from the project folder, with the virtual environment active):
    python src/train_models.py

Reads:   data/processed/adult_train_clean.csv
         data/processed/adult_test_clean.csv
Writes:  results/rules_system_a.txt   - the rules System A learned
         results/rules_system_b.txt   - the rules System B learned
         results/predictions.csv      - test-set predictions from both systems

System A: RIPPER trained on all attributes.
System B: the same RIPPER, trained without the sensitive attributes
          (sex, race) and their strongest proxies (relationship,
          marital_status) - the "fairness-aware rule set".

fnlwgt is left out of both systems: it is a census sampling weight,
not information about the person.
"""

import time
from pathlib import Path

import pandas as pd
import wittgenstein as lw

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
RESULTS = ROOT / "results"

RANDOM_STATE = 42          # fixed so results are the same every run
TARGET = "income_gt_50k"   # 1 = earns more than $50K, 0 = does not

# Columns never used as model inputs
NOT_FEATURES = ["income", TARGET, "fnlwgt"]

# Removed for System B
SENSITIVE = ["sex", "race"]
PROXIES = ["relationship", "marital_status"]

ALL_FEATURES = [
    "age", "workclass", "education", "education_num", "marital_status",
    "occupation", "relationship", "race", "sex", "capital_gain",
    "capital_loss", "hours_per_week", "native_country",
]
FEATURES_A = ALL_FEATURES
FEATURES_B = [c for c in ALL_FEATURES if c not in SENSITIVE + PROXIES]


def train_ripper(name: str, features: list, train: pd.DataFrame) -> lw.RIPPER:
    print(f"\nTraining {name} on {len(features)} attributes:")
    print("  " + ", ".join(features))
    start = time.time()
    model = lw.RIPPER(random_state=RANDOM_STATE)
    model.fit(train[features], train[TARGET], pos_class=1)
    print(f"  Done in {time.time() - start:.0f} seconds; "
          f"learned {len(model.ruleset_.rules)} rules.")
    return model


def save_rules(model: lw.RIPPER, name: str, features: list, path: Path) -> None:
    lines = [
        f"{name}: rules learned by RIPPER",
        f"Attributes used ({len(features)}): {', '.join(features)}",
        "A person is predicted to earn >50K if ANY rule below is true.",
        "Within a rule, ^ means AND. Everyone else is predicted <=50K.",
        "",
    ]
    for i, rule in enumerate(model.ruleset_.rules, start=1):
        lines.append(f"Rule {i:>2}: {rule}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    train = pd.read_csv(PROCESSED / "adult_train_clean.csv")
    test = pd.read_csv(PROCESSED / "adult_test_clean.csv")
    print(f"Loaded {len(train):,} training rows and {len(test):,} test rows.")

    model_a = train_ripper("System A", FEATURES_A, train)
    model_b = train_ripper("System B", FEATURES_B, train)

    save_rules(model_a, "System A", FEATURES_A, RESULTS / "rules_system_a.txt")
    save_rules(model_b, "System B", FEATURES_B, RESULTS / "rules_system_b.txt")

    predictions = pd.DataFrame({
        "sex": test["sex"],
        "race": test["race"],
        "y_true": test[TARGET],
        "pred_a": pd.Series(model_a.predict(test[FEATURES_A])).astype(int),
        "pred_b": pd.Series(model_b.predict(test[FEATURES_B])).astype(int),
    })
    predictions.to_csv(RESULTS / "predictions.csv", index=False)

    print("\nSaved:")
    print("  results/rules_system_a.txt")
    print("  results/rules_system_b.txt")
    print("  results/predictions.csv")
    print("\nNext: python src/evaluate.py")


if __name__ == "__main__":
    main()
