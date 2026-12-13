
import json

import pandas as pd
from xgboost import XGBClassifier
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV, StratifiedKFold

from preprocessing import prepare_data, RESULTS_DIR, RANDOM_SEED
from train_baseline import CATEGORICAL_FEATURES


def build_pipeline(features):

    categorical = [
        col for col in features
        if col in CATEGORICAL_FEATURES
    ]

    numerical = [
        col for col in features
        if col not in categorical
    ]

    transformer = ColumnTransformer([
        (
            "categorical",
            OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=False
            ),
            categorical
        ),
        (
            "numerical",
            "passthrough",
            numerical
        )
    ])

    model = XGBClassifier(
        objective="multi:softprob",
        eval_metric="mlogloss",
        num_class=3,
        random_state=RANDOM_SEED,
        tree_method="hist",
        subsample=0.8,
        colsample_bytree=0.8,
        n_jobs=2,
        verbosity=0
    )

    return Pipeline([
        ("preprocessor", transformer),
        ("model", model)
    ])


def main():

    X, y, features_a, features_b, train_idx, test_idx = (
        prepare_data()
    )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    label_encoder = LabelEncoder()
    y_dev = label_encoder.fit_transform(y.loc[train_idx])

    print("Target encoding:")

    for index, label in enumerate(label_encoder.classes_):
        print(f"{label}: {index}")

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_SEED
    )

    parameter_grid = {
        "model__n_estimators": [100, 200],
        "model__max_depth": [3, 5],
        "model__learning_rate": [0.05, 0.1]
    }

    scenarios = {
        "A": features_a,
        "B": features_b
    }

    results = []

    for scenario, features in scenarios.items():

        print("\n" + "=" * 60)
        print(f"XGBOOST - SCENARIO {scenario}")
        print("=" * 60)

        X_dev = X.loc[train_idx, features]

        pipeline = build_pipeline(features)

        search = GridSearchCV(
            estimator=pipeline,
            param_grid=parameter_grid,
            scoring="f1_macro",
            cv=cv,
            n_jobs=1,
            refit=True,
            verbose=1,
            error_score="raise"
        )

        search.fit(X_dev, y_dev)

        mean_f1 = search.best_score_

        std_f1 = search.cv_results_[
            "std_test_score"
        ][search.best_index_]

        print("Number of features:", len(features))
        print("Development samples:", len(X_dev))
        print("Best parameters:", search.best_params_)
        print(f"Mean CV Macro F1: {mean_f1:.4f}")
        print(f"CV Standard Deviation: {std_f1:.4f}")

        results.append({
            "Model": "XGBoost",
            "Scenario": scenario,
            "Features": len(features),
            "CV_Macro_F1": mean_f1,
            "CV_Std": std_f1,
            "Best_Parameters": json.dumps(
                search.best_params_
            )
        })

        pd.DataFrame(search.cv_results_).to_csv(
            RESULTS_DIR / f"xgboost_cv_{scenario}.csv",
            index=False
        )

    pd.DataFrame(results).to_csv(
        RESULTS_DIR / "xgboost_results.csv",
        index=False
    )

    print("\nXGBoost training completed successfully.")
    print("Results saved in the results directory.")


if __name__ == "__main__":
    main()
