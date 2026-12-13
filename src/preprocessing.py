
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

# Project settings
ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "data.csv"
RESULTS_DIR = ROOT / "results"

RANDOM_SEED = 42
TEST_SIZE = 0.20

# Features with uncertain availability at prediction time
EXCLUDED_FEATURES = [
    "Debtor",
    "Tuition fees up to date",
    "Scholarship holder",
    "Unemployment rate",
    "Inflation rate",
    "GDP"
]


def prepare_data():
    """Load data and define the two prediction scenarios."""

    df = pd.read_csv(DATA_PATH, sep=";")
    df.columns = df.columns.str.strip()

    X = df.drop(columns=["Target"])
    y = df["Target"]

    # Remove second-semester and uncertain-time features
    second_semester = [
        col for col in X.columns if "2nd sem" in col
    ]

    X = X.drop(
        columns=second_semester + EXCLUDED_FEATURES
    )

    # Scenario A: Enrollment information only
    features_a = [
        col for col in X.columns if "1st sem" not in col
    ]

    # Scenario B: Enrollment and first-semester information
    features_b = X.columns.tolist()

    # Use identical student records across both scenarios
    train_idx, test_idx = train_test_split(
        df.index,
        test_size=TEST_SIZE,
        random_state=RANDOM_SEED,
        stratify=y
    )

    # Verify that development and test sets do not overlap
    assert len(set(train_idx) & set(test_idx)) == 0

    return X, y, features_a, features_b, train_idx, test_idx


def main():
    X, y, features_a, features_b, train_idx, test_idx = (
        prepare_data()
    )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("DATA PREPROCESSING")
    print("=" * 60)

    print("\nScenario A features:", len(features_a))
    print("Scenario B features:", len(features_b))

    print("\nDEVELOPMENT AND TEST SPLIT")
    print("Development samples:", len(train_idx))
    print("Test samples:", len(test_idx))

    print("\nDevelopment class distribution:")
    print(y.loc[train_idx].value_counts())

    print("\nTest class distribution:")
    print(y.loc[test_idx].value_counts())

    # Document features used in each scenario
    feature_summary = pd.DataFrame({
        "Feature": X.columns,
        "Scenario_A": [
            col in features_a for col in X.columns
        ],
        "Scenario_B": [
            col in features_b for col in X.columns
        ]
    })

    feature_summary.to_csv(
        RESULTS_DIR / "feature_selection.csv",
        index=False
    )

    # Document the reproducible dataset split
    split_summary = pd.DataFrame({
        "Row_Index": y.index,
        "Target": y,
        "Split": [
            "Test" if i in test_idx else "Development"
            for i in y.index
        ]
    })

    split_summary.to_csv(
        RESULTS_DIR / "data_split.csv",
        index=False
    )

    print("\nData leakage overlap check: PASSED")
    print("Preprocessing completed successfully.")


if __name__ == "__main__":
    main()
