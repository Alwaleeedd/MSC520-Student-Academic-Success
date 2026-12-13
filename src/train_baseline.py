
import json

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold

from preprocessing import prepare_data, RESULTS_DIR, RANDOM_SEED


# Categorical variables represented by numerical codes
CATEGORICAL_FEATURES = [
    "Marital status",
    "Application mode",
    "Course",
    "Daytime/evening attendance",
    "Previous qualification",
    "Nacionality",
    "Mother's qualification",
    "Father's qualification",
    "Mother's occupation",
    "Father's occupation",
    "Displaced",
    "Educational special needs",
    "Gender",
    "International"
]


def build_pipeline(features):
    categorical = [
        col for col in features
        if col in CATEGORICAL_FEATURES
    ]

    numerical = [
        col for col in features
        if col not in categorical
    ]

    transformer = ColumnTransformer(
        transformers=[
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                categorical
            ),
            (
                "numerical",
                StandardScaler(),
                numerical
            )
        ]
    )

    pipeline = Pipeline([
        ("preprocessor", transformer),
        ("model", LogisticRegression(
            max_iter=5000,
            random_state=RANDOM_SEED
        ))
    ])

    return pipeline


def main():
    X, y, features_a, features_b, train_idx, test_idx = (
        prepare_data()
    )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_SEED
    )

    parameter_grid = {
        "model__C": [0.01, 0.1, 1.0, 10.0],
        "model__class_weight": [None, "balanced"]
    }

    scenarios = {
        "A": features_a,
        "B": features_b
    }

    results = []

    for scenario, features in scenarios.items():

        print("\n" + "=" * 60)
        print(f"LOGISTIC REGRESSION - SCENARIO {scenario}")
        print("=" * 60)

        X_dev = X.loc[train_idx, features]
        y_dev = y.loc[train_idx]

        pipeline = build_pipeline(features)

        search = GridSearchCV(
            estimator=pipeline,
            param_grid=parameter_grid,
            scoring="f1_macro",
            cv=cv,
            n_jobs=1,
            refit=True,
            error_score="raise"
        )

        search.fit(X_dev, y_dev)

        best_index = search.best_index_

        mean_f1 = search.best_score_
        std_f1 = search.cv_results_[
            "std_test_score"
        ][best_index]

        print("Number of features:", len(features))
        print("Development samples:", len(X_dev))
        print("Best parameters:", search.best_params_)
        print(f"Mean CV Macro F1: {mean_f1:.4f}")
        print(f"CV Standard Deviation: {std_f1:.4f}")

        results.append({
            "Model": "Logistic Regression",
            "Scenario": scenario,
            "Features": len(features),
            "CV_Macro_F1": mean_f1,
            "CV_Std": std_f1,
            "Best_Parameters": json.dumps(
                search.best_params_
            )
        })

        pd.DataFrame(search.cv_results_).to_csv(
            RESULTS_DIR / f"baseline_cv_{scenario}.csv",
            index=False
        )

    pd.DataFrame(results).to_csv(
        RESULTS_DIR / "baseline_results.csv",
        index=False
    )

    print("\nBaseline training completed successfully.")
    print("Results saved in the results directory.")


if __name__ == "__main__":
    main()
