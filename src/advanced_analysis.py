
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import LabelEncoder
from sklearn.inspection import permutation_importance

from preprocessing import (
    prepare_data,
    RESULTS_DIR,
    RANDOM_SEED
)

from train_baseline import build_pipeline as build_lr
from train_xgboost import build_pipeline as build_xgb


FIGURES_DIR = RESULTS_DIR / "figures"
N_BOOTSTRAP = 2000
CLASSES = ["Dropout", "Enrolled", "Graduate"]


def bootstrap_f1(actual, predicted):

    rng = np.random.default_rng(RANDOM_SEED)
    scores = []

    actual = np.asarray(actual)
    predicted = np.asarray(predicted)

    for _ in range(N_BOOTSTRAP):

        idx = rng.integers(
            0, len(actual), len(actual)
        )

        score = f1_score(
            actual[idx],
            predicted[idx],
            labels=CLASSES,
            average="macro",
            zero_division=0
        )

        scores.append(score)

    return np.percentile(scores, [2.5, 97.5])


def main():

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    X, y, features_a, features_b, train_idx, test_idx = (
        prepare_data()
    )

    experiments = ["LR_A", "LR_B", "XGB_A", "XGB_B"]

    confidence_results = []
    fairness_results = []

    print("=" * 60)
    print("BOOTSTRAP CONFIDENCE INTERVALS")
    print("=" * 60)

    for experiment in experiments:

        predictions = pd.read_csv(
            RESULTS_DIR / f"predictions_{experiment}.csv"
        )

        assert predictions["Row_Index"].is_unique
        assert set(predictions["Row_Index"]) == set(test_idx)

        actual = predictions["Actual"]
        predicted = predictions["Predicted"]

        assert np.array_equal(
            actual.to_numpy(),
            y.loc[predictions["Row_Index"]].to_numpy()
        )

        macro_f1 = f1_score(
            actual,
            predicted,
            labels=CLASSES,
            average="macro",
            zero_division=0
        )

        lower, upper = bootstrap_f1(
            actual,
            predicted
        )

        confidence_results.append({
            "Experiment": experiment,
            "Macro_F1": macro_f1,
            "CI_Lower": lower,
            "CI_Upper": upper
        })

        print(
            f"{experiment}: F1={macro_f1:.4f}, "
            f"95% CI=[{lower:.4f}, {upper:.4f}]"
        )

        # Match gender values to test predictions
        predictions["Gender"] = X.loc[
            predictions["Row_Index"], "Gender"
        ].to_numpy()

        for gender, group in predictions.groupby("Gender"):

            actual_dropout = (
                group["Actual"] == "Dropout"
            )

            predicted_dropout = (
                group["Predicted"] == "Dropout"
            )

            dropout_recall = (
                (actual_dropout & predicted_dropout).sum()
                / actual_dropout.sum()
                if actual_dropout.sum() > 0
                else np.nan
            )

            non_dropout = ~actual_dropout

            dropout_fpr = (
                (non_dropout & predicted_dropout).sum()
                / non_dropout.sum()
                if non_dropout.sum() > 0
                else np.nan
            )

            fairness_results.append({
                "Experiment": experiment,
                "Gender": gender,
                "Samples": len(group),
                "Actual_Dropouts": actual_dropout.sum(),
                "Accuracy": accuracy_score(
                    group["Actual"],
                    group["Predicted"]
                ),
                "Macro_F1": f1_score(
                    group["Actual"],
                    group["Predicted"],
                    labels=CLASSES,
                    average="macro",
                    zero_division=0
                ),
                "Dropout_Recall": dropout_recall,
                "Dropout_FPR": dropout_fpr
            })

    confidence_df = pd.DataFrame(confidence_results)
    fairness_df = pd.DataFrame(fairness_results)

    confidence_df.to_csv(
        RESULTS_DIR / "confidence_intervals.csv",
        index=False
    )

    fairness_df.to_csv(
        RESULTS_DIR / "fairness_analysis.csv",
        index=False
    )

    print("\n" + "=" * 60)
    print("FAIRNESS ANALYSIS")
    print("=" * 60)

    print(fairness_df.to_string(index=False))

    # Plot confidence intervals
    fig, ax = plt.subplots(figsize=(9, 5))

    values = confidence_df["Macro_F1"]

    errors = [
        values - confidence_df["CI_Lower"],
        confidence_df["CI_Upper"] - values
    ]

    ax.errorbar(
        confidence_df["Experiment"],
        values,
        yerr=errors,
        fmt="o",
        capsize=6,
        color="#287271",
        markersize=7
    )

    ax.set_title("Macro F1-score with 95% Bootstrap CI")
    ax.set_ylabel("Macro F1-score")
    ax.set_ylim(0, 1)
    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()

    fig.savefig(
        FIGURES_DIR / "confidence_intervals.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    # Feature importance for both Scenario B models
    print("\n" + "=" * 60)
    print("PERMUTATION FEATURE IMPORTANCE")
    print("=" * 60)

    configurations = pd.concat([
        pd.read_csv(
            RESULTS_DIR / "baseline_results.csv"
        ),
        pd.read_csv(
            RESULTS_DIR / "xgboost_results.csv"
        )
    ], ignore_index=True)

    encoder = LabelEncoder()

    y_dev = encoder.fit_transform(y.loc[train_idx])
    y_test = encoder.transform(y.loc[test_idx])

    X_dev = X.loc[train_idx, features_b]
    X_test = X.loc[test_idx, features_b]

    for _, config in configurations.iterrows():

        if config["Scenario"] != "B":
            continue

        if config["Model"] == "Logistic Regression":
            pipeline = build_lr(features_b)
            model_id = "LR_B"
        else:
            pipeline = build_xgb(features_b)
            model_id = "XGB_B"

        pipeline.set_params(
            **json.loads(config["Best_Parameters"])
        )

        pipeline.fit(X_dev, y_dev)

        importance = permutation_importance(
            pipeline,
            X_test,
            y_test,
            scoring="f1_macro",
            n_repeats=10,
            random_state=RANDOM_SEED,
            n_jobs=1
        )

        importance_df = pd.DataFrame({
            "Feature": features_b,
            "Importance_Mean": importance.importances_mean,
            "Importance_Std": importance.importances_std
        }).sort_values(
            "Importance_Mean",
            ascending=False
        )

        importance_df.to_csv(
            RESULTS_DIR /
            f"feature_importance_{model_id}.csv",
            index=False
        )

        print(f"\n{config['Model']} - Scenario B")
        print(importance_df.head(10).to_string(index=False))

        top = importance_df.head(10).sort_values(
            "Importance_Mean"
        )

        fig, ax = plt.subplots(figsize=(10, 6))

        ax.barh(
            top["Feature"],
            top["Importance_Mean"],
            xerr=top["Importance_Std"],
            color="#457B9D",
            capsize=3
        )

        ax.set_title(
            f"Permutation Importance - {model_id}"
        )

        ax.set_xlabel("Decrease in Macro F1-score")

        fig.tight_layout()

        fig.savefig(
            FIGURES_DIR /
            f"feature_importance_{model_id}.png",
            dpi=300,
            bbox_inches="tight"
        )

        plt.close(fig)

    print("\nAdvanced analysis completed successfully.")
    print("Results and figures saved.")


if __name__ == "__main__":
    main()
