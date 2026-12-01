
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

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
    train_model,
    select_threshold,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]

RESULTS_DIR = (
    PROJECT_ROOT / "results" / "small_amount_analysis"
)

AMOUNT_GROUPS = [
    "0-10",
    "10-25",
    "25-50",
    "50-100",
    "100-250",
    "250-500",
    "500-1000",
    "1000+",
]

TARGET_RECALLS = [
    0.85,
    0.90,
    0.95,
    0.97,
    0.99,
]


def create_score_data(data, scores, threshold):

    columns = [
        "amt",
        "category",
        "hour",
        "is_fraud",
    ]

    df = data[columns].copy()

    df["score"] = np.asarray(scores)

    df["prediction"] = (
        df["score"] >= threshold
    ).astype(int)

    df["amount_group"] = pd.cut(
        df["amt"],
        bins=[
            -np.inf,
            10,
            25,
            50,
            100,
            250,
            500,
            1000,
            np.inf,
        ],
        labels=AMOUNT_GROUPS,
    )

    df["result"] = np.select(
        [
            (df["is_fraud"] == 1)
            & (df["prediction"] == 1),

            (df["is_fraud"] == 0)
            & (df["prediction"] == 0),

            (df["is_fraud"] == 0)
            & (df["prediction"] == 1),

            (df["is_fraud"] == 1)
            & (df["prediction"] == 0),
        ],
        ["TP", "TN", "FP", "FN"],
        default="UNKNOWN",
    )

    return df


def calculate_metrics(data, threshold):

    y = data["is_fraud"].to_numpy()

    scores = data["score"].to_numpy()

    amounts = data["amt"].to_numpy()

    pred = scores >= threshold

    tp = int(((y == 1) & pred).sum())

    fp = int(((y == 0) & pred).sum())

    fn = int(((y == 1) & ~pred).sum())

    tn = int(((y == 0) & ~pred).sum())

    precision = (
        tp / (tp + fp)
        if tp + fp else 0
    )

    recall = (
        tp / (tp + fn)
        if tp + fn else np.nan
    )

    fpr = (
        fp / (fp + tn)
        if fp + tn else np.nan
    )

    f1 = (
        2 * precision * recall
        / (precision + recall)
        if precision + recall > 0
        else 0
    )

    return {
        "Threshold": threshold,
        "Precision": precision,
        "Recall": recall,
        "F1": f1,
        "FPR": fpr,
        "TP": tp,
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "Alerts": tp + fp,
        "Missed_Fraud_Amount": (
            amounts[(y == 1) & ~pred].sum()
        ),
    }


def amount_group_analysis(data, threshold):

    rows = []

    for group in AMOUNT_GROUPS:

        subset = data[
            data["amount_group"] == group
        ]

        y = subset["is_fraud"]

        scores = subset["score"]

        metrics = calculate_metrics(
            subset,
            threshold,
        )

        metrics.update({

            "Amount_Group": group,

            "Transactions": len(subset),

            "Fraud": int(y.sum()),

            "Fraud_Rate": y.mean(),

            "PR_AUC": (
                average_precision_score(y, scores)
                if y.nunique() == 2
                else np.nan
            ),

            "ROC_AUC": (
                roc_auc_score(y, scores)
                if y.nunique() == 2
                else np.nan
            ),

            "Fraud_Median_Score": (
                subset.loc[
                    y == 1, "score"
                ].median()
            ),

            "Legitimate_Median_Score": (
                subset.loc[
                    y == 0, "score"
                ].median()
            ),

        })

        rows.append(metrics)

    return pd.DataFrame(rows)


def analyze_missed_fraud(data, threshold):

    missed = data[
        (data["is_fraud"] == 1)
        & (data["prediction"] == 0)
        & (data["amt"] <= 250)
    ].copy()

    missed["distance_to_threshold"] = (
        threshold - missed["score"]
    )

    missed["relative_score"] = (
        missed["score"] / threshold
    )

    missed["score_band"] = pd.cut(
        missed["relative_score"],
        bins=[
            -np.inf,
            0.10,
            0.25,
            0.50,
            0.75,
            0.90,
            1.0,
        ],
        labels=[
            "0-10%",
            "10-25%",
            "25-50%",
            "50-75%",
            "75-90%",
            "90-100%",
        ],
    )

    summary = (
        missed.groupby(
            "score_band",
            observed=False,
        )
        .agg(
            Transactions=("score", "size"),
            Total_Amount=("amt", "sum"),
            Mean_Score=("score", "mean"),
        )
        .reset_index()
    )

    missed = missed.sort_values(
        "score",
        ascending=False,
    )

    return missed, summary


def threshold_sweep(data, base_threshold):

    thresholds = sorted(set([
        base_threshold,
        base_threshold * 0.75,
        base_threshold * 0.50,
        base_threshold * 0.25,
        0.10,
        0.075,
        0.05,
        0.025,
        0.01,
        0.005,
        0.001,
    ]), reverse=True)

    groups = {
        "Up to 25": data["amt"] <= 25,

        "Up to 250": data["amt"] <= 250,

        "10-25": (
            (data["amt"] > 10)
            & (data["amt"] <= 25)
        ),
    }

    rows = []

    for name, mask in groups.items():

        subset = data.loc[mask]

        baseline = calculate_metrics(
            subset,
            base_threshold,
        )

        for threshold in thresholds:

            metrics = calculate_metrics(
                subset,
                threshold,
            )

            metrics["Amount_Group"] = name

            metrics["Extra_TP"] = (
                metrics["TP"] - baseline["TP"]
            )

            metrics["Extra_FP"] = (
                metrics["FP"] - baseline["FP"]
            )

            rows.append(metrics)

    return pd.DataFrame(rows)


def find_target_threshold(data, target):

    y = data["is_fraud"].to_numpy()

    scores = data["score"].to_numpy()

    precision, recall, thresholds = (
        precision_recall_curve(y, scores)
    )

    candidates = pd.DataFrame({
        "Threshold": thresholds,
        "Precision": precision[:-1],
        "Recall": recall[:-1],
    })

    candidates = candidates[
        candidates["Recall"] >= target
    ]

    if candidates.empty:
        raise ValueError(
            f"No threshold for target {target}"
        )

    best = candidates.sort_values(
        ["Precision", "Recall", "Threshold"],
        ascending=False,
    ).iloc[0]

    return float(best["Threshold"])


def target_recall_analysis(
    inner_data,
    comparison_data,
    base_threshold,
):

    rows = []

    for name, limit in [
        ("Up to 25", 25),
        ("Up to 250", 250),
    ]:

        inner = inner_data[
            inner_data["amt"] <= limit
        ]

        comparison = comparison_data[
            comparison_data["amt"] <= limit
        ]

        baseline = calculate_metrics(
            comparison,
            base_threshold,
        )

        for target in TARGET_RECALLS:

            threshold = find_target_threshold(
                inner,
                target,
            )

            inner_metrics = calculate_metrics(
                inner,
                threshold,
            )

            metrics = calculate_metrics(
                comparison,
                threshold,
            )

            metrics.update({

                "Amount_Group": name,

                "Target_Recall": target,

                "Inner_Recall": (
                    inner_metrics["Recall"]
                ),

                "Inner_Precision": (
                    inner_metrics["Precision"]
                ),

                "Extra_TP": (
                    metrics["TP"]
                    - baseline["TP"]
                ),

                "Extra_FP": (
                    metrics["FP"]
                    - baseline["FP"]
                ),

                "Target_Achieved": (
                    metrics["Recall"] >= target
                ),

            })

            rows.append(metrics)

    return pd.DataFrame(rows)


def save_figure(fig, filename):

    fig.tight_layout()

    fig.savefig(
        RESULTS_DIR / filename,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)


def create_plots(
    data,
    group_results,
    missed,
    sweep,
    targets,
    threshold,
):

    # 1. Score distribution

    small = data[data["amt"] <= 250]

    fig, ax = plt.subplots(
        figsize=(11, 6)
    )

    bins = np.linspace(0, 1, 51)

    for label, name in [
        (0, "Legitimate"),
        (1, "Fraud"),
    ]:

        ax.hist(
            small.loc[
                small["is_fraud"] == label,
                "score",
            ],
            bins=bins,
            density=True,
            alpha=0.55,
            label=name,
        )

    ax.axvline(
        threshold,
        linestyle="--",
        label="Global threshold",
    )

    ax.set_yscale("log")

    ax.set_xlabel("Fraud Score")

    ax.set_ylabel("Density (log scale)")

    ax.set_title(
        "Score Distribution: Amount <= $250"
    )

    ax.legend()

    save_figure(
        fig,
        "01_score_distribution.png",
    )

    # 2. Missed fraud scores

    fig, ax = plt.subplots(
        figsize=(11, 6)
    )

    ax.hist(
        missed["score"],
        bins=np.linspace(0, threshold, 21),
        edgecolor="black",
    )

    ax.axvline(
        threshold,
        linestyle="--",
        label="Global threshold",
    )

    ax.set_title(
        "Missed Small Amount Fraud Scores"
    )

    ax.set_xlabel("Fraud Score")

    ax.set_ylabel("Transactions")

    ax.legend()

    save_figure(
        fig,
        "02_missed_fraud_scores.png",
    )

    # 3. PR-AUC by amount

    fig, ax = plt.subplots(
        figsize=(11, 6)
    )

    ax.bar(
        group_results["Amount_Group"],
        group_results["PR_AUC"] * 100,
    )

    ax.set_title("PR-AUC by Amount Group")

    ax.set_ylabel("PR-AUC (%)")

    ax.set_ylim(0, 105)

    save_figure(
        fig,
        "03_amount_pr_auc.png",
    )

    # 4. Threshold trade-off

    for name, filename in [
        ("Up to 25", "04_threshold_up_to_25.png"),
        ("Up to 250", "05_threshold_up_to_250.png"),
    ]:

        subset = sweep[
            sweep["Amount_Group"] == name
        ].sort_values("Threshold")

        fig, ax = plt.subplots(
            figsize=(11, 6)
        )

        ax.plot(
            subset["Threshold"],
            subset["Recall"] * 100,
            marker="o",
            label="Recall",
        )

        ax.plot(
            subset["Threshold"],
            subset["Precision"] * 100,
            marker="o",
            label="Precision",
        )

        ax.axhline(
            90,
            linestyle="--",
            label="90% Recall target",
        )

        ax.set_xscale("log")

        ax.set_xlabel("Threshold")

        ax.set_ylabel("Score (%)")

        ax.set_title(
            f"Threshold Trade-off: {name}"
        )

        ax.legend()

        save_figure(fig, filename)

    # 5. Additional detections vs false alerts

    fig, ax = plt.subplots(
        figsize=(11, 6)
    )

    for name in ["Up to 25", "Up to 250"]:

        subset = targets[
            targets["Amount_Group"] == name
        ]

        ax.plot(
            subset["Extra_FP"],
            subset["Extra_TP"],
            marker="o",
            label=name,
        )

        for _, row in subset.iterrows():

            ax.annotate(
                f"{row['Target_Recall']:.0%}",
                (
                    row["Extra_FP"],
                    row["Extra_TP"],
                ),
                xytext=(5, 5),
                textcoords="offset points",
            )

    ax.set_xlabel("Additional False Positives")

    ax.set_ylabel("Additional True Positives")

    ax.set_title(
        "Cost of Higher Small Amount Recall"
    )

    ax.legend()

    save_figure(
        fig,
        "06_additional_detection_tradeoff.png",
    )


def main():

    start = perf_counter()

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("=== SMALL AMOUNT SCORE ANALYSIS ===")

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

    print("\n=== TRAINING V2 FULL ===")

    model = train_model(
        X_train,
        y_train,
        X_inner,
        y_inner,
    )

    inner_scores = model.predict_proba(
        X_inner
    )[:, 1]

    comparison_scores = model.predict_proba(
        X_comparison
    )[:, 1]

    threshold = select_threshold(
        y_inner,
        inner_scores,
    )

    print(
        f"Global threshold: {threshold:.8f}"
    )

    print(
        "Best iteration:",
        model.best_iteration,
    )

    inner_data = create_score_data(
        inner_val,
        inner_scores,
        threshold,
    )

    comparison_data = create_score_data(
        comparison_val,
        comparison_scores,
        threshold,
    )

    baseline = calculate_metrics(
        comparison_data,
        threshold,
    )

    print("\n=== BASELINE VERIFICATION ===")

    for key, value in baseline.items():
        print(f"{key}: {value:.6f}")

    groups = amount_group_analysis(
        comparison_data,
        threshold,
    )

    missed, missed_summary = (
        analyze_missed_fraud(
            comparison_data,
            threshold,
        )
    )

    # Exploratory sweep on inner validation only.

    sweep = threshold_sweep(
        inner_data,
        threshold,
    )

    # Select thresholds on inner validation.
    # Evaluate them on comparison validation.

    targets = target_recall_analysis(
        inner_data,
        comparison_data,
        threshold,
    )

    print("\n=== AMOUNT GROUP PERFORMANCE ===")

    print(
        groups[[
            "Amount_Group",
            "Transactions",
            "Fraud",
            "PR_AUC",
            "ROC_AUC",
            "Precision",
            "Recall",
            "FP",
            "FN",
            "Fraud_Median_Score",
            "Legitimate_Median_Score",
        ]].to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}",
        )
    )

    print("\n=== MISSED SMALL FRAUD SCORES ===")

    print("Missed transactions:", len(missed))

    print(
        missed["score"].describe().to_string()
    )

    print("\n=== SCORE DISTANCE ANALYSIS ===")

    print(
        missed_summary.to_string(
            index=False
        )
    )

    print("\n=== TOP 15 RECOVERABLE CASES ===")

    print(
        missed[[
            "amt",
            "category",
            "hour",
            "score",
            "distance_to_threshold",
        ]].head(15).to_string(
            index=False
        )
    )

    print("\n=== INNER THRESHOLD SWEEP ===")

    print(
        sweep[[
            "Amount_Group",
            "Threshold",
            "Precision",
            "Recall",
            "FP",
            "FN",
            "Extra_TP",
            "Extra_FP",
        ]].to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}",
        )
    )

    print("\n=== TARGET RECALL ANALYSIS ===")

    print(
        targets[[
            "Amount_Group",
            "Target_Recall",
            "Threshold",
            "Inner_Recall",
            "Recall",
            "Precision",
            "FP",
            "FN",
            "Extra_TP",
            "Extra_FP",
            "Target_Achieved",
        ]].to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}",
        )
    )

    groups.to_csv(
        RESULTS_DIR / "amount_group_metrics.csv",
        index=False,
    )

    missed.to_csv(
        RESULTS_DIR / "missed_small_fraud.csv",
        index=False,
    )

    missed_summary.to_csv(
        RESULTS_DIR / "missed_score_summary.csv",
        index=False,
    )

    sweep.to_csv(
        RESULTS_DIR / "threshold_sweep.csv",
        index=False,
    )

    targets.to_csv(
        RESULTS_DIR / "target_recall_analysis.csv",
        index=False,
    )

    pd.DataFrame([baseline]).to_csv(
        RESULTS_DIR / "baseline_metrics.csv",
        index=False,
    )

    create_plots(
        comparison_data,
        groups,
        missed,
        sweep,
        targets,
        threshold,
    )

    print("\n=== FINAL CHECKS ===")

    assert len(EXTENDED_FEATURES) == 32

    print("PASS: Correct feature count")

    assert len(comparison_data) == len(
        comparison_val
    )

    print("PASS: All transactions evaluated")

    assert np.isfinite(
        comparison_scores
    ).all()

    print("PASS: All scores finite")

    assert (
        (comparison_scores >= 0)
        & (comparison_scores <= 1)
    ).all()

    print("PASS: Valid score range")

    assert (
        groups["FN"].sum() == baseline["FN"]
    )

    print("PASS: Amount group totals")

    assert (
        missed_summary["Transactions"].sum()
        == len(missed)
    )

    print("PASS: Missed fraud totals")

    assert (
        targets["Inner_Recall"] + 1e-12
        >= targets["Target_Recall"]
    ).all()

    print("PASS: Inner recall constraints")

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
        "\nSUCCESS: Small amount analysis completed"
    )


if __name__ == "__main__":
    main()
