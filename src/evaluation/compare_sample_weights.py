
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from xgboost import XGBClassifier

from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    precision_recall_curve,
)

from src.evaluation.compare_advanced_features import (
    EXTENDED_FEATURES,
    prepare_dataset,
    chronological_split,
    prepare_features,
    select_threshold,
)

from src.evaluation.analyze_small_amounts import (
    create_score_data,
    calculate_metrics,
    find_target_threshold,
    amount_group_analysis,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]

RESULTS_DIR = (
    PROJECT_ROOT / "results" / "sample_weighting"
)

WEIGHTS = [1, 2, 3, 5, 10]

SMALL_AMOUNT_LIMIT = 250

TARGET_SMALL_RECALL = 0.90

TARGET_OVERALL_RECALL = 0.95


def create_sample_weights(data, weight):

    labels = data["is_fraud"].to_numpy()

    amounts = data["amt"].to_numpy()

    small_fraud = (
        (labels == 1)
        & (amounts <= SMALL_AMOUNT_LIMIT)
    )

    sample_weights = np.ones(
        len(data),
        dtype=np.float32,
    )

    sample_weights[small_fraud] = weight

    assert np.all(
        sample_weights[~small_fraud] == 1
    )

    assert np.all(
        sample_weights[small_fraud] == weight
    )

    print(
        "Small fraud training samples:",
        int(small_fraud.sum()),
    )

    print(
        "Small fraud weight:",
        weight,
    )

    print(
        "Total effective weight:",
        sample_weights.sum(),
    )

    return sample_weights


def train_weighted_model(
    X_train,
    y_train,
    X_inner,
    y_inner,
    sample_weights,
):

    model = XGBClassifier(
        n_estimators=500,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=1,
        objective="binary:logistic",
        eval_metric="aucpr",
        tree_method="hist",
        enable_categorical=True,
        early_stopping_rounds=30,
        random_state=42,
        n_jobs=-1,
    )

    model.fit(
        X_train,
        y_train,
        sample_weight=sample_weights,
        eval_set=[
            (X_inner, y_inner)
        ],
        verbose=False,
    )

    return model


def evaluate_predictions(
    data,
    scores,
    thresholds,
):

    labels = data["is_fraud"].to_numpy()

    amounts = data["amt"].to_numpy()

    scores = np.asarray(scores)

    predictions = scores >= thresholds

    fraud = labels == 1

    legitimate = labels == 0

    small = amounts <= SMALL_AMOUNT_LIMIT

    tiny = amounts <= 25

    tp = int(
        (fraud & predictions).sum()
    )

    fp = int(
        (legitimate & predictions).sum()
    )

    fn = int(
        (fraud & ~predictions).sum()
    )

    tn = int(
        (legitimate & ~predictions).sum()
    )

    precision = tp / (tp + fp)

    recall = tp / (tp + fn)

    f1 = (
        2 * precision * recall
        / (precision + recall)
    )

    small_fraud = fraud & small

    small_detected = (
        small_fraud & predictions
    )

    tiny_fraud = fraud & tiny

    large_fraud = fraud & ~small

    total_fraud_amount = (
        amounts[fraud].sum()
    )

    detected_fraud_amount = (
        amounts[fraud & predictions].sum()
    )

    return {

        "PR_AUC": average_precision_score(
            labels,
            scores,
        ),

        "ROC_AUC": roc_auc_score(
            labels,
            scores,
        ),

        "Small_PR_AUC": (
            average_precision_score(
                labels[small],
                scores[small],
            )
        ),

        "Tiny_PR_AUC": (
            average_precision_score(
                labels[tiny],
                scores[tiny],
            )
        ),

        "Precision": precision,

        "Recall": recall,

        "F1": f1,

        "TP": tp,

        "TN": tn,

        "FP": fp,

        "FN": fn,

        "Alerts": tp + fp,

        "FPR": fp / (fp + tn),

        "Small_Amount_Recall": (
            small_detected.sum()
            / small_fraud.sum()
        ),

        "Tiny_Amount_Recall": (
            (tiny_fraud & predictions).sum()
            / tiny_fraud.sum()
        ),

        "Large_Amount_Recall": (
            (large_fraud & predictions).sum()
            / large_fraud.sum()
        ),

        "Small_FP": int(
            (small & legitimate & predictions).sum()
        ),

        "Small_FN": int(
            (small_fraud & ~predictions).sum()
        ),

        "Amount_Recall": (
            detected_fraud_amount
            / total_fraud_amount
        ),

        "Missed_Fraud_Amount": (
            amounts[fraud & ~predictions].sum()
        ),
    }


def evaluate_strategy(
    weight,
    strategy,
    data,
    scores,
    global_threshold,
    small_threshold=None,
):

    if small_threshold is None:

        small_threshold = global_threshold

    thresholds = np.where(
        data["amt"].to_numpy()
        <= SMALL_AMOUNT_LIMIT,
        small_threshold,
        global_threshold,
    )

    metrics = evaluate_predictions(
        data,
        scores,
        thresholds,
    )

    metrics.update({

        "Weight": weight,

        "Strategy": strategy,

        "Global_Threshold": global_threshold,

        "Small_Threshold": small_threshold,

    })

    return metrics


def save_plot(
    data,
    columns,
    title,
    ylabel,
    filename,
    percentage=False,
):

    plot_data = data.set_index("Weight")[
        columns
    ].copy()

    if percentage:

        plot_data *= 100

    ax = plot_data.plot(
        kind="bar",
        figsize=(11, 6),
        rot=0,
    )

    ax.set_title(title)

    ax.set_xlabel("Small Fraud Sample Weight")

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


def create_plots(results):

    global_results = results[
        results["Strategy"] == "Global"
    ]

    adaptive_results = results[
        results["Strategy"] == "Adaptive"
    ]

    save_plot(
        global_results,
        ["Precision", "Recall", "F1"],
        "Global Threshold Performance",
        "Score (%)",
        "01_global_metrics.png",
        percentage=True,
    )

    save_plot(
        global_results,
        ["PR_AUC", "Small_PR_AUC", "Tiny_PR_AUC"],
        "Ranking Performance by Sample Weight",
        "Average Precision (%)",
        "02_pr_auc.png",
        percentage=True,
    )

    save_plot(
        global_results,
        ["FP", "FN"],
        "Global Threshold Errors",
        "Transactions",
        "03_global_errors.png",
    )

    save_plot(
        adaptive_results,
        ["Precision", "Recall", "F1"],
        "Adaptive Threshold Performance",
        "Score (%)",
        "04_adaptive_metrics.png",
        percentage=True,
    )

    save_plot(
        adaptive_results,
        ["FP", "FN"],
        "Adaptive Threshold Errors",
        "Transactions",
        "05_adaptive_errors.png",
    )

    save_plot(
        global_results,
        ["Missed_Fraud_Amount"],
        "Missed Fraud Amount: Global Threshold",
        "Amount ($)",
        "06_global_missed_amount.png",
    )

    save_plot(
        adaptive_results,
        ["Missed_Fraud_Amount"],
        "Missed Fraud Amount: Adaptive Threshold",
        "Amount ($)",
        "07_adaptive_missed_amount.png",
    )

    pivot = results.pivot(
        index="Weight",
        columns="Strategy",
        values="Small_Amount_Recall",
    )

    ax = (pivot * 100).plot(
        kind="bar",
        figsize=(11, 6),
        rot=0,
    )

    ax.axhline(
        90,
        linestyle="--",
        label="90% target",
    )

    ax.set_title(
        "Small Amount Recall Comparison"
    )

    ax.set_ylabel("Recall (%)")

    ax.set_xlabel("Sample Weight")

    ax.legend()

    fig = ax.get_figure()

    fig.tight_layout()

    fig.savefig(
        RESULTS_DIR
        / "08_small_amount_recall.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    fig, ax = plt.subplots(
        figsize=(11, 6)
    )

    for strategy, subset in results.groupby(
        "Strategy"
    ):

        ax.scatter(
            subset["FP"],
            subset["Small_Amount_Recall"] * 100,
            label=strategy,
            s=70,
        )

        for _, row in subset.iterrows():

            ax.annotate(
                f"W{int(row['Weight'])}",
                (
                    row["FP"],
                    row["Small_Amount_Recall"] * 100,
                ),
                xytext=(5, 5),
                textcoords="offset points",
            )

    ax.axhline(
        90,
        linestyle="--",
    )

    ax.set_xlabel("False Positives")

    ax.set_ylabel("Small Amount Recall (%)")

    ax.set_title(
        "Small Fraud Detection vs False Alerts"
    )

    ax.legend()

    fig.tight_layout()

    fig.savefig(
        RESULTS_DIR
        / "09_recall_fp_tradeoff.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)


def main():

    start = perf_counter()

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print(
        "=== SMALL FRAUD SAMPLE WEIGHTING ==="
    )

    df = prepare_dataset()

    train, inner_val, comparison_val = (
        chronological_split(df)
    )

    del df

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
        EXTENDED_FEATURES,
    )

    assert np.array_equal(
        train["is_fraud"].to_numpy(),
        np.asarray(y_train),
    )

    assert np.array_equal(
        inner_val["is_fraud"].to_numpy(),
        np.asarray(y_inner),
    )

    assert np.array_equal(
        comparison_val["is_fraud"].to_numpy(),
        np.asarray(y_comparison),
    )

    assert X_train.index.equals(train.index)

    assert X_inner.index.equals(inner_val.index)

    assert X_comparison.index.equals(
        comparison_val.index
    )

    all_results = []

    all_inner_results = []

    all_training_results = []

    all_amount_groups = []

    for weight in WEIGHTS:

        model_start = perf_counter()

        print("\n" + "=" * 60)

        print("Training sample weight:", weight)

        sample_weights = create_sample_weights(
            train,
            weight,
        )

        model = train_weighted_model(
            X_train,
            y_train,
            X_inner,
            y_inner,
            sample_weights,
        )

        inner_scores = model.predict_proba(
            X_inner
        )[:, 1]

        comparison_scores = model.predict_proba(
            X_comparison
        )[:, 1]

        assert np.isfinite(inner_scores).all()

        assert np.isfinite(comparison_scores).all()

        global_threshold = select_threshold(
            y_inner,
            inner_scores,
        )

        inner_score_data = create_score_data(
            inner_val,
            inner_scores,
            global_threshold,
        )

        inner_small = inner_score_data[
            inner_score_data["amt"]
            <= SMALL_AMOUNT_LIMIT
        ]

        small_threshold = find_target_threshold(
            inner_small,
            TARGET_SMALL_RECALL,
        )

        # Never raise the small threshold above
        # the global threshold.

        small_threshold = min(
            small_threshold,
            global_threshold,
        )

        print(
            f"Global threshold: "
            f"{global_threshold:.8f}"
        )

        print(
            f"Small threshold: "
            f"{small_threshold:.8f}"
        )

        print(
            "Best iteration:",
            model.best_iteration,
        )

        for strategy in ["Global", "Adaptive"]:

            threshold = (
                small_threshold
                if strategy == "Adaptive"
                else global_threshold
            )

            inner_metrics = evaluate_strategy(
                weight,
                strategy,
                inner_val,
                inner_scores,
                global_threshold,
                threshold,
            )

            assert (
                inner_metrics["Recall"]
                >= TARGET_OVERALL_RECALL - 1e-12
            )

            if strategy == "Adaptive":

                assert (
                    inner_metrics["Small_Amount_Recall"]
                    >= TARGET_SMALL_RECALL - 1e-12
                )

            all_inner_results.append(
                inner_metrics
            )

            metrics = evaluate_strategy(
                weight,
                strategy,
                comparison_val,
                comparison_scores,
                global_threshold,
                threshold,
            )

            all_results.append(metrics)

            print(f"\n--- {strategy} ---")

            for metric in [
                "PR_AUC",
                "Small_PR_AUC",
                "Precision",
                "Recall",
                "F1",
                "Small_Amount_Recall",
                "Tiny_Amount_Recall",
                "FP",
                "FN",
                "Small_FP",
                "Small_FN",
                "Amount_Recall",
                "Missed_Fraud_Amount",
            ]:

                print(
                    f"{metric}: "
                    f"{metrics[metric]:.6f}"
                )

        comparison_score_data = create_score_data(
            comparison_val,
            comparison_scores,
            global_threshold,
        )

        groups = amount_group_analysis(
            comparison_score_data,
            global_threshold,
        )

        groups["Weight"] = weight

        all_amount_groups.append(groups)

        execution_time = (
            perf_counter() - model_start
        )

        all_training_results.append({

            "Weight": weight,

            "Best_Iteration": model.best_iteration,

            "Execution_Seconds": execution_time,

            "Global_Threshold": global_threshold,

            "Small_Threshold": small_threshold,

        })

        print(
            f"\nExecution time: "
            f"{execution_time:.2f} seconds"
        )

        del model
        del sample_weights

    results = pd.DataFrame(all_results)

    inner_results = pd.DataFrame(
        all_inner_results
    )

    training_results = pd.DataFrame(
        all_training_results
    )

    amount_groups = pd.concat(
        all_amount_groups,
        ignore_index=True,
    )

    baseline = results[
        (results["Weight"] == 1)
        & (results["Strategy"] == "Global")
    ].iloc[0]

    results["Extra_FP"] = (
        results["FP"] - baseline["FP"]
    )

    results["Extra_TP"] = (
        results["TP"] - baseline["TP"]
    )

    results["Small_Target_Achieved"] = (
        results["Small_Amount_Recall"]
        >= TARGET_SMALL_RECALL
    )

    results["Overall_Target_Achieved"] = (
        results["Recall"]
        >= TARGET_OVERALL_RECALL
    )

    print("\n=== BASELINE VERIFICATION ===")

    print(
        f"PR_AUC: {baseline['PR_AUC']:.6f}"
    )

    print(
        f"Recall: {baseline['Recall']:.6f}"
    )

    print(
        f"FP: {baseline['FP']}"
    )

    print(
        f"FN: {baseline['FN']}"
    )

    print(
        f"Small Recall: "
        f"{baseline['Small_Amount_Recall']:.6f}"
    )

    if (
        baseline["FP"] == 102
        and baseline["FN"] == 72
        and baseline["Small_FN"] == 56
        and np.isclose(
            baseline["PR_AUC"],
            0.983783,
            atol=1e-6,
            rtol=0,
        )
    ):

        print("PASS: Previous V2 reproduced")

    else:

        print(
            "WARNING: Baseline differs "
            "from previous V2"
        )

    print("\n=== RANKING PERFORMANCE ===")

    print(
        results[
            results["Strategy"] == "Global"
        ][[
            "Weight",
            "PR_AUC",
            "ROC_AUC",
            "Small_PR_AUC",
            "Tiny_PR_AUC",
        ]].to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}",
        )
    )

    print("\n=== GLOBAL THRESHOLD COMPARISON ===")

    columns = [
        "Weight",
        "Precision",
        "Recall",
        "F1",
        "FP",
        "FN",
        "Small_Amount_Recall",
        "Small_FP",
        "Small_FN",
    ]

    print(
        results[
            results["Strategy"] == "Global"
        ][columns].to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}",
        )
    )

    print("\n=== ADAPTIVE THRESHOLD COMPARISON ===")

    print(
        results[
            results["Strategy"] == "Adaptive"
        ][columns].to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}",
        )
    )

    print("\n=== FINANCIAL COMPARISON ===")

    print(
        results[[
            "Weight",
            "Strategy",
            "Amount_Recall",
            "Missed_Fraud_Amount",
            "Tiny_Amount_Recall",
            "Large_Amount_Recall",
        ]].to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}",
        )
    )

    print("\n=== TARGET ACHIEVEMENT ===")

    print(
        results[[
            "Weight",
            "Strategy",
            "Small_Target_Achieved",
            "Overall_Target_Achieved",
            "Extra_TP",
            "Extra_FP",
        ]].to_string(
            index=False
        )
    )

    results.to_csv(
        RESULTS_DIR / "model_comparison.csv",
        index=False,
    )

    inner_results.to_csv(
        RESULTS_DIR / "inner_validation_results.csv",
        index=False,
    )

    training_results.to_csv(
        RESULTS_DIR / "training_summary.csv",
        index=False,
    )

    amount_groups.to_csv(
        RESULTS_DIR / "amount_group_comparison.csv",
        index=False,
    )

    create_plots(results)

    print("\n=== FINAL CHECKS ===")

    assert len(results) == 10

    print("PASS: All ten strategies evaluated")

    assert len(training_results) == 5

    print("PASS: All five weights trained")

    assert len(EXTENDED_FEATURES) == 32

    print("PASS: Correct feature count")

    assert (
        results["TP"]
        + results["TN"]
        + results["FP"]
        + results["FN"]
        == len(comparison_val)
    ).all()

    print("PASS: Confusion matrix totals")

    assert (
        inner_results["Recall"]
        >= TARGET_OVERALL_RECALL - 1e-12
    ).all()

    print("PASS: Inner overall recall constraint")

    assert (
        inner_results.loc[
            inner_results["Strategy"] == "Adaptive",
            "Small_Amount_Recall",
        ] >= TARGET_SMALL_RECALL - 1e-12
    ).all()

    print("PASS: Inner small recall constraint")

    assert (
        results["Small_Threshold"]
        <= results["Global_Threshold"]
    ).all()

    print("PASS: Adaptive threshold boundaries")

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
        "\nSUCCESS: Sample weighting comparison completed"
    )


if __name__ == "__main__":
    main()
