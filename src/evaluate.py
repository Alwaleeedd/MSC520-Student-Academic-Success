
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)

from preprocessing import prepare_data, RESULTS_DIR
from train_baseline import build_pipeline as build_lr
from train_xgboost import build_pipeline as build_xgb


FIGURES_DIR = RESULTS_DIR / "figures"


def main():

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    X, y, features_a, features_b, train_idx, test_idx = (
        prepare_data()
    )

    # Load previously selected hyperparameters
    baseline = pd.read_csv(
        RESULTS_DIR / "baseline_results.csv"
    )

    advanced = pd.read_csv(
        RESULTS_DIR / "xgboost_results.csv"
    )

    configurations = pd.concat(
        [baseline, advanced],
        ignore_index=True
    )

    scenarios = {
        "A": features_a,
        "B": features_b
    }

    # Consistent target encoding for both models
    encoder = LabelEncoder()

    y_dev = encoder.fit_transform(y.loc[train_idx])
    y_test = encoder.transform(y.loc[test_idx])

    labels = np.arange(len(encoder.classes_))
    class_names = encoder.classes_.tolist()

    results = []

    for _, config in configurations.iterrows():

        model_name = config["Model"]
        scenario = config["Scenario"]
        features = scenarios[scenario]

        X_dev = X.loc[train_idx, features]
        X_test = X.loc[test_idx, features]

        if model_name == "Logistic Regression":
            pipeline = build_lr(features)
            model_id = "LR"
        else:
            pipeline = build_xgb(features)
            model_id = "XGB"

        # Apply the best parameters from cross-validation
        parameters = json.loads(
            config["Best_Parameters"]
        )

        pipeline.set_params(**parameters)

        # Fit only on the development set
        pipeline.fit(X_dev, y_dev)

        # Evaluate the independent test set
        predictions = pipeline.predict(X_test)
        probabilities = pipeline.predict_proba(X_test)

        accuracy = accuracy_score(y_test, predictions)

        precision = precision_score(
            y_test,
            predictions,
            average="macro",
            zero_division=0
        )

        recall = recall_score(
            y_test,
            predictions,
            average="macro",
            zero_division=0
        )

        macro_f1 = f1_score(
            y_test,
            predictions,
            average="macro"
        )

        auc = roc_auc_score(
            y_test,
            probabilities,
            multi_class="ovr",
            average="macro",
            labels=labels
        )

        experiment = f"{model_id}_{scenario}"

        print("\n" + "=" * 60)
        print(f"{model_name} - SCENARIO {scenario}")
        print("=" * 60)

        print("Test samples:", len(y_test))
        print(f"Accuracy:        {accuracy:.4f}")
        print(f"Macro Precision: {precision:.4f}")
        print(f"Macro Recall:    {recall:.4f}")
        print(f"Macro F1-score:  {macro_f1:.4f}")
        print(f"Macro AUROC:     {auc:.4f}")

        print("\nClassification report:")

        print(classification_report(
            y_test,
            predictions,
            labels=labels,
            target_names=class_names,
            zero_division=0
        ))

        results.append({
            "Model": model_name,
            "Scenario": scenario,
            "Features": len(features),
            "CV_Macro_F1": config["CV_Macro_F1"],
            "CV_Std": config["CV_Std"],
            "Accuracy": accuracy,
            "Macro_Precision": precision,
            "Macro_Recall": recall,
            "Macro_F1": macro_f1,
            "Macro_AUROC": auc
        })

        # Save detailed classification report
        report = classification_report(
            y_test,
            predictions,
            labels=labels,
            target_names=class_names,
            output_dict=True,
            zero_division=0
        )

        pd.DataFrame(report).transpose().to_csv(
            RESULTS_DIR /
            f"classification_report_{experiment}.csv"
        )

        # Save predictions for further error analysis
        prediction_df = pd.DataFrame({
            "Row_Index": test_idx,
            "Actual": encoder.inverse_transform(y_test),
            "Predicted": encoder.inverse_transform(
                predictions.astype(int)
            )
        })

        for index, class_name in enumerate(class_names):
            prediction_df[f"Probability_{class_name}"] = (
                probabilities[:, index]
            )

        prediction_df.to_csv(
            RESULTS_DIR / f"predictions_{experiment}.csv",
            index=False
        )

        # Generate confusion matrix
        cm = confusion_matrix(
            y_test,
            predictions,
            labels=labels
        )

        pd.DataFrame(
            cm,
            index=class_names,
            columns=class_names
        ).to_csv(
            RESULTS_DIR /
            f"confusion_matrix_{experiment}.csv"
        )

        fig, ax = plt.subplots(figsize=(7, 5))

        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=class_names,
            yticklabels=class_names,
            ax=ax
        )

        ax.set_title(
            f"{model_name} - Scenario {scenario}"
        )
        ax.set_xlabel("Predicted Class")
        ax.set_ylabel("Actual Class")

        fig.tight_layout()

        fig.savefig(
            FIGURES_DIR /
            f"confusion_matrix_{experiment}.png",
            dpi=300,
            bbox_inches="tight"
        )

        plt.close(fig)

    # Save final evaluation results
    final_results = pd.DataFrame(results)

    final_results.to_csv(
        RESULTS_DIR / "final_metrics.csv",
        index=False
    )

    print("\n" + "=" * 60)
    print("FINAL MODEL COMPARISON")
    print("=" * 60)

    print(final_results.to_string(index=False))

    # Generate performance comparison figure
    plot_data = final_results.copy()

    plot_data["Experiment"] = (
        plot_data["Model"] + " - " +
        plot_data["Scenario"]
    )

    fig, ax = plt.subplots(figsize=(10, 6))

    bars = ax.bar(
        plot_data["Experiment"],
        plot_data["Macro_F1"],
        color=[
            "#287271",
            "#287271",
            "#457B9D",
            "#457B9D"
        ]
    )

    ax.bar_label(bars, fmt="%.3f", padding=4)

    ax.set_title("Test Macro F1-score Comparison")
    ax.set_ylabel("Macro F1-score")
    ax.set_ylim(0, 1)

    plt.xticks(rotation=15, ha="right")

    fig.tight_layout()

    fig.savefig(
        FIGURES_DIR / "model_comparison.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("\nFinal evaluation completed successfully.")
    print("Metrics and figures saved in results.")


if __name__ == "__main__":
    main()
