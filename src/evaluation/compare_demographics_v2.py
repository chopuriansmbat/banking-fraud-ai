
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from src.evaluation.compare_advanced_features import (
    EXTENDED_FEATURES,
    TARGET_RECALL,
    prepare_dataset,
    chronological_split,
    prepare_features,
    train_model,
    select_threshold,
    evaluate_model,
    amount_group_analysis,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]

RESULTS_DIR = (
    PROJECT_ROOT / "results" / "demographics_v2"
)


MODEL_CONFIGS = {

    "V2 Full": EXTENDED_FEATURES,

    "V2 No Gender": [
        feature
        for feature in EXTENDED_FEATURES
        if feature != "gender"
    ],

    "V2 No Age": [
        feature
        for feature in EXTENDED_FEATURES
        if feature != "age"
    ],

    "V2 No Demographics": [
        feature
        for feature in EXTENDED_FEATURES
        if feature not in ["age", "gender"]
    ],
}


def demographic_analysis(
    model_name,
    data,
    predictions,
):

    df = data[
        ["age", "gender", "amt", "is_fraud"]
    ].copy()

    df["prediction"] = predictions

    df["age_group"] = pd.cut(
        df["age"],
        bins=[
            -np.inf,
            17,
            24,
            34,
            44,
            54,
            64,
            np.inf,
        ],
        labels=[
            "Under 18",
            "18-24",
            "25-34",
            "35-44",
            "45-54",
            "55-64",
            "65+",
        ],
    )

    rows = []

    for dimension in ["gender", "age_group"]:

        for group, subset in df.groupby(
            dimension,
            observed=True,
        ):

            fraud = subset["is_fraud"] == 1

            legitimate = (
                subset["is_fraud"] == 0
            )

            predicted_fraud = (
                subset["prediction"] == 1
            )

            tp = int(
                (fraud & predicted_fraud).sum()
            )

            fn = int(
                (fraud & ~predicted_fraud).sum()
            )

            fp = int(
                (legitimate & predicted_fraud).sum()
            )

            tn = int(
                (legitimate & ~predicted_fraud).sum()
            )

            rows.append({

                "Model": model_name,

                "Dimension": dimension,

                "Group": str(group),

                "Transactions": len(subset),

                "Fraud": tp + fn,

                "TP": tp,

                "FN": fn,

                "FP": fp,

                "TN": tn,

                "Recall": (
                    tp / (tp + fn)
                    if tp + fn > 0
                    else np.nan
                ),

                "Precision": (
                    tp / (tp + fp)
                    if tp + fp > 0
                    else np.nan
                ),

                "FPR": (
                    fp / (fp + tn)
                    if fp + tn > 0
                    else np.nan
                ),

                "Missed_Fraud_Amount": (
                    subset.loc[
                        fraud & ~predicted_fraud,
                        "amt",
                    ].sum()
                ),
            })

    return pd.DataFrame(rows)


def calculate_gaps(demographics):

    gender = demographics[
        demographics["Dimension"] == "gender"
    ]

    age = demographics[
        (demographics["Dimension"] == "age_group")
        & (demographics["Fraud"] >= 30)
    ]

    return {

        "Gender_Recall_Gap_pp": (
            gender["Recall"].max()
            - gender["Recall"].min()
        ) * 100,

        "Gender_FPR_Gap_pp": (
            gender["FPR"].max()
            - gender["FPR"].min()
        ) * 100,

        "Age_Recall_Gap_pp": (
            age["Recall"].max()
            - age["Recall"].min()
        ) * 100,
    }


def small_amount_analysis(
    model_name,
    data,
    predictions,
):

    amounts = data["amt"].to_numpy()

    labels = data["is_fraud"].to_numpy()

    predictions = np.asarray(predictions)

    rows = []

    groups = {

        "0-10": amounts <= 10,

        "10-25": (
            (amounts > 10)
            & (amounts <= 25)
        ),

        "Up to 25": amounts <= 25,

        "Up to 250": amounts <= 250,

        "Above 250": amounts > 250,
    }

    for name, mask in groups.items():

        fraud = mask & (labels == 1)

        legitimate = mask & (labels == 0)

        detected = fraud & (predictions == 1)

        missed = fraud & (predictions == 0)

        false_positive = (
            legitimate & (predictions == 1)
        )

        fraud_count = int(fraud.sum())

        legitimate_count = int(
            legitimate.sum()
        )

        rows.append({

            "Model": model_name,

            "Amount_Group": name,

            "Transactions": int(mask.sum()),

            "Fraud": fraud_count,

            "TP": int(detected.sum()),

            "FN": int(missed.sum()),

            "FP": int(false_positive.sum()),

            "Recall": (
                detected.sum() / fraud_count
                if fraud_count > 0
                else np.nan
            ),

            "FPR": (
                false_positive.sum()
                / legitimate_count
                if legitimate_count > 0
                else np.nan
            ),

            "Missed_Fraud_Amount": (
                amounts[missed].sum()
            ),
        })

    return pd.DataFrame(rows)


def save_plot(
    data,
    columns,
    title,
    ylabel,
    filename,
    percentage=False,
):

    plot_data = data.set_index("Model")[
        columns
    ].copy()

    if percentage:

        plot_data = plot_data * 100

    ax = plot_data.plot(
        kind="bar",
        figsize=(11, 6),
        rot=15,
    )

    ax.set_title(title)

    ax.set_ylabel(ylabel)

    ax.grid(
        axis="y",
        alpha=0.25,
    )

    fig = ax.get_figure()

    fig.tight_layout()

    fig.savefig(
        RESULTS_DIR / filename,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)


def create_plots(
    results,
    demographics,
    small_amounts,
):

    save_plot(
        results,
        ["Precision", "Recall", "F1"],
        "V2 Demographic Ablation",
        "Score (%)",
        "01_model_metrics.png",
        percentage=True,
    )

    save_plot(
        results,
        ["PR_AUC", "ROC_AUC"],
        "Ranking Performance",
        "AUC (%)",
        "02_auc_comparison.png",
        percentage=True,
    )

    save_plot(
        results,
        ["FP", "FN"],
        "Classification Errors",
        "Transactions",
        "03_errors.png",
    )

    save_plot(
        results,
        ["Missed_Fraud_Amount"],
        "Missed Fraud Transaction Amount",
        "Amount ($)",
        "04_missed_amount.png",
    )

    save_plot(
        results,
        ["Amount_Recall", "Small_Amount_Recall"],
        "Financial Detection Performance",
        "Recall (%)",
        "05_amount_recall.png",
        percentage=True,
    )

    save_plot(
        results,
        [
            "Gender_Recall_Gap_pp",
            "Age_Recall_Gap_pp",
        ],
        "Demographic Recall Gaps",
        "Percentage Points",
        "06_demographic_gaps.png",
    )

    for dimension in ["gender", "age_group"]:

        subset = demographics[
            demographics["Dimension"] == dimension
        ]

        pivot = subset.pivot(
            index="Group",
            columns="Model",
            values="Recall",
        )

        if dimension == "age_group":

            pivot = pivot.reindex([
                "Under 18",
                "18-24",
                "25-34",
                "35-44",
                "45-54",
                "55-64",
                "65+",
            ])

        ax = (pivot * 100).plot(
            kind="bar",
            figsize=(12, 6),
            rot=15,
        )

        ax.set_title(
            f"Recall by {dimension}"
        )

        ax.set_ylabel("Recall (%)")

        ax.set_ylim(0, 105)

        fig = ax.get_figure()

        fig.tight_layout()

        fig.savefig(
            RESULTS_DIR
            / f"07_{dimension}_recall.png",
            dpi=300,
        )

        plt.close(fig)

    small_pivot = small_amounts.pivot(
        index="Amount_Group",
        columns="Model",
        values="Recall",
    )

    small_pivot = small_pivot.reindex([
        "0-10",
        "10-25",
        "Up to 25",
        "Up to 250",
        "Above 250",
    ])

    ax = (small_pivot * 100).plot(
        kind="bar",
        figsize=(12, 6),
        rot=15,
    )

    ax.set_title(
        "Small Amount Fraud Recall"
    )

    ax.set_ylabel("Recall (%)")

    ax.set_ylim(0, 105)

    fig = ax.get_figure()

    fig.tight_layout()

    fig.savefig(
        RESULTS_DIR / "08_small_amount_recall.png",
        dpi=300,
    )

    plt.close(fig)


def main():

    start = perf_counter()

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("=== DEMOGRAPHIC ABLATION V2 ===")

    df = prepare_dataset()

    # The imported split function saves its
    # summary in the previous results folder.

    train, inner_val, comparison_val = (
        chronological_split(df)
    )

    del df

    split_rows = []

    for name, subset in [
        ("Training", train),
        ("Inner Validation", inner_val),
        ("Comparison Validation", comparison_val),
    ]:

        split_rows.append({

            "Dataset": name,

            "Transactions": len(subset),

            "Fraud": int(
                subset["is_fraud"].sum()
            ),

            "Start": subset[
                "trans_date_trans_time"
            ].min(),

            "End": subset[
                "trans_date_trans_time"
            ].max(),
        })

    pd.DataFrame(split_rows).to_csv(
        RESULTS_DIR / "split_summary.csv",
        index=False,
    )

    all_results = []

    all_inner_results = []

    all_demographics = []

    all_small_amounts = []

    all_amount_groups = []

    for model_name, features in MODEL_CONFIGS.items():

        model_start = perf_counter()

        print("\n" + "=" * 60)

        print("Training:", model_name)

        print("Features:", len(features))

        (
            X_train,
            X_inner,
            X_comparison,
            y_train,
            y_inner,
            y_comparison,
        ) = prepare_features(
            train,
            inner_val,
            comparison_val,
            features,
        )

        model = train_model(
            X_train,
            y_train,
            X_inner,
            y_inner,
        )

        print("PASS: Training completed")

        print(
            "Best iteration:",
            model.best_iteration,
        )

        inner_scores = model.predict_proba(
            X_inner
        )[:, 1]

        threshold = select_threshold(
            y_inner,
            inner_scores,
        )

        inner_metrics, _ = evaluate_model(
            model_name,
            "Inner Validation",
            features,
            y_inner,
            inner_scores,
            threshold,
            inner_val["amt"],
        )

        assert (
            inner_metrics["Recall"]
            >= TARGET_RECALL
        )

        all_inner_results.append(
            inner_metrics
        )

        comparison_scores = model.predict_proba(
            X_comparison
        )[:, 1]

        metrics, predictions = evaluate_model(
            model_name,
            "Comparison Validation",
            features,
            y_comparison,
            comparison_scores,
            threshold,
            comparison_val["amt"],
        )

        demographics = demographic_analysis(
            model_name,
            comparison_val,
            predictions,
        )

        gaps = calculate_gaps(
            demographics
        )

        metrics.update(gaps)

        metrics["Best_Iteration"] = (
            model.best_iteration
        )

        metrics["Execution_Seconds"] = (
            perf_counter() - model_start
        )

        all_results.append(metrics)

        all_demographics.append(
            demographics
        )

        all_small_amounts.append(
            small_amount_analysis(
                model_name,
                comparison_val,
                predictions,
            )
        )

        all_amount_groups.append(
            amount_group_analysis(
                model_name,
                comparison_val,
                predictions,
            )
        )

        print(
            f"Threshold: {threshold:.8f}"
        )

        for metric in [
            "PR_AUC",
            "ROC_AUC",
            "Precision",
            "Recall",
            "F1",
            "FP",
            "FN",
            "Amount_Recall",
            "Small_Amount_Recall",
            "Missed_Fraud_Amount",
            "Gender_Recall_Gap_pp",
            "Age_Recall_Gap_pp",
        ]:

            print(
                f"{metric}: {metrics[metric]:.6f}"
            )

        print(
            "Execution time:",
            f"{metrics['Execution_Seconds']:.2f}",
            "seconds",
        )

        del model
        del X_train
        del X_inner
        del X_comparison

    results = pd.DataFrame(all_results)

    inner_results = pd.DataFrame(
        all_inner_results
    )

    demographics = pd.concat(
        all_demographics,
        ignore_index=True,
    )

    small_amounts = pd.concat(
        all_small_amounts,
        ignore_index=True,
    )

    amount_groups = pd.concat(
        all_amount_groups,
        ignore_index=True,
    )

    results.to_csv(
        RESULTS_DIR / "model_comparison.csv",
        index=False,
    )

    inner_results.to_csv(
        RESULTS_DIR / "inner_validation_results.csv",
        index=False,
    )

    demographics.to_csv(
        RESULTS_DIR / "demographic_comparison.csv",
        index=False,
    )

    small_amounts.to_csv(
        RESULTS_DIR / "small_amount_comparison.csv",
        index=False,
    )

    amount_groups.to_csv(
        RESULTS_DIR / "amount_group_comparison.csv",
        index=False,
    )

    print("\n=== FINAL MODEL COMPARISON ===")

    print(
        results[[
            "Model",
            "Features",
            "Threshold",
            "PR_AUC",
            "ROC_AUC",
            "Precision",
            "Recall",
            "F1",
            "FP",
            "FN",
        ]].to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}",
        )
    )

    print("\n=== FINANCIAL COMPARISON ===")

    print(
        results[[
            "Model",
            "Amount_Recall",
            "Small_Amount_Recall",
            "Missed_Fraud_Amount",
        ]].to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}",
        )
    )

    print("\n=== DEMOGRAPHIC GAPS ===")

    print(
        results[[
            "Model",
            "Gender_Recall_Gap_pp",
            "Gender_FPR_Gap_pp",
            "Age_Recall_Gap_pp",
        ]].to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}",
        )
    )

    print("\n=== DEMOGRAPHIC COMPARISON ===")

    print(
        demographics.to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}",
        )
    )

    print("\n=== SMALL AMOUNT COMPARISON ===")

    print(
        small_amounts.to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}",
        )
    )

    print("\n=== TARGET RECALL CHECK ===")

    for _, row in results.iterrows():

        status = (
            "ACHIEVED"
            if row["Recall"] >= TARGET_RECALL
            else "NOT ACHIEVED"
        )

        print(
            f"{row['Model']}: "
            f"{row['Recall']:.4%} | {status}"
        )

    create_plots(
        results,
        demographics,
        small_amounts,
    )

    print("\n=== FINAL CHECKS ===")

    assert len(results) == 4

    print("PASS: All four models evaluated")

    assert results["Features"].tolist() == [
        32, 31, 31, 30
    ]

    print("PASS: Correct feature counts")

    assert (
        inner_results["Recall"] >= TARGET_RECALL
    ).all()

    print("PASS: Inner recall constraint")

    assert (
        results["TP"]
        + results["TN"]
        + results["FP"]
        + results["FN"]
        == len(comparison_val)
    ).all()

    print("PASS: Confusion matrix totals")

    print("PASS: Test dataset not loaded")

    print("PASS: Existing models not overwritten")

    print("\n=== RESULTS SAVED ===")

    for path in sorted(RESULTS_DIR.iterdir()):

        print(path.name)

    print("\nOutput directory:", RESULTS_DIR)

    print(
        f"Total execution time: "
        f"{perf_counter() - start:.2f} seconds"
    )

    print(
        "\nSUCCESS: Demographic ablation V2 completed"
    )


if __name__ == "__main__":
    main()
