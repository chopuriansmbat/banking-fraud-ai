from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt


RESULTS_DIR = Path("results/presentation")

RESULTS_DIR.mkdir(
    parents=True,
    exist_ok=True
)

plt.rcParams.update({
    "font.size": 12,
    "axes.titlesize": 16,
    "axes.labelsize": 12,
    "figure.facecolor": "white",
    "axes.spines.top": False,
    "axes.spines.right": False
})


def save_plot(filename):

    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / filename,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print(f"SAVED: {filename}")


# 1. MODEL EVOLUTION

def plot_model_evolution():

    models = [
        "Logistic Regression",
        "Initial XGBoost",
        "Final XGBoost"
    ]

    metrics = {
        "Precision": [0.2032, 0.8330, 0.94944913],
        "Recall": [0.9018, 0.9727, 0.95253576],
        "F1-score": [0.3317, 0.8974, 0.95098994],
        "PR-AUC (AP)": [0.4044, 0.9834, 0.98499305]
    }

    x = np.arange(len(models))
    width = 0.19

    plt.figure(figsize=(13, 7))

    for i, (name, values) in enumerate(metrics.items()):

        bars = plt.bar(
            x + (i - 1.5) * width,
            values,
            width,
            label=name
        )

        plt.bar_label(
            bars,
            fmt="%.3f",
            padding=3,
            fontsize=9
        )

    plt.xticks(x, models)
    plt.ylabel("Score")
    plt.ylim(0, 1.12)
    plt.title("Fraud Detection Model Evolution")
    plt.legend(loc="lower right")
    plt.grid(axis="y", alpha=0.2)

    save_plot("01_model_evolution.png")


# 2. FALSE POSITIVES REDUCTION

def plot_false_positives():

    models = [
        "Logistic Regression",
        "Initial XGBoost",
        "Final XGBoost"
    ]

    fp = [5439, 300, 78]

    plt.figure(figsize=(10, 7))

    bars = plt.bar(models, fp)

    plt.bar_label(
        bars,
        padding=5,
        fontsize=13
    )

    plt.ylim(0, 6200)
    plt.ylabel("False Positives")
    plt.title("Reduction of False Fraud Alerts")
    plt.grid(axis="y", alpha=0.2)

    save_plot("02_false_positives.png")


# 3. FEATURE ABLATION

def plot_feature_ablation():

    models = [
        "Full Features",
        "No Behavioral",
        "No Amount"
    ]

    metrics = {
        "PR-AUC (AP)": [0.9834, 0.9091, 0.5082],
        "ROC-AUC": [0.9998, 0.9986, 0.9512],
        "F1-score": [0.8974, 0.4468, 0.1663]
    }

    x = np.arange(len(models))
    width = 0.25

    plt.figure(figsize=(11, 7))

    for i, (name, values) in enumerate(metrics.items()):

        bars = plt.bar(
            x + (i - 1) * width,
            values,
            width,
            label=name
        )

        plt.bar_label(
            bars,
            fmt="%.3f",
            padding=3,
            fontsize=10
        )

    plt.xticks(x, models)
    plt.ylim(0, 1.12)
    plt.ylabel("Score")
    plt.title("Feature Ablation Study - Initial XGBoost")
    plt.legend(loc="lower left")
    plt.grid(axis="y", alpha=0.2)

    save_plot("03_feature_ablation.png")


# 4. CLASS WEIGHT COMPARISON

def plot_class_weights():

    weights = ["Weight 1", "Weight 50", "Weight 172.82"]

    fp = [23, 150, 300]
    fn = [147, 55, 42]

    x = np.arange(len(weights))
    width = 0.35

    plt.figure(figsize=(10, 7))

    bars1 = plt.bar(
        x - width / 2,
        fp,
        width,
        label="False Positives"
    )

    bars2 = plt.bar(
        x + width / 2,
        fn,
        width,
        label="False Negatives"
    )

    plt.bar_label(bars1, padding=4)
    plt.bar_label(bars2, padding=4)

    plt.xticks(x, weights)
    plt.ylim(0, 350)
    plt.ylabel("Number of Transactions")
    plt.title("Class Weight Comparison at Threshold 0.5")
    plt.legend()
    plt.grid(axis="y", alpha=0.2)

    save_plot("04_class_weight_comparison.png")


# 5-6. SINGLE FEATURE ANALYSIS

FEATURES = [
    "amt",
    "city_pop",
    "hour",
    "day_of_week",
    "month",
    "is_weekend",
    "age",
    "distance_km",
    "previous_tx_count",
    "previous_avg_amt",
    "amount_ratio",
    "minutes_since_last_tx",
    "tx_count_last_1h",
    "tx_count_last_24h",
    "amount_sum_last_24h",
    "category",
    "gender"
]

ROC_AUC = [
    0.9648, 0.4676, 0.8234,
    0.5570, 0.5226, 0.5155,
    0.5460, 0.5060, 0.6444,
    0.5663, 0.9026, 0.7089,
    0.6497, 0.5889, 0.9093,
    0.7261, 0.5152
]

PR_AUC = [
    0.2589, 0.0055, 0.0250,
    0.0068, 0.0063, 0.0061,
    0.0069, 0.0061, 0.1268,
    0.1223, 0.1701, 0.0285,
    0.0299, 0.0076, 0.2454,
    0.0134, 0.0061
]


def plot_single_features(
    scores,
    metric,
    baseline,
    filename
):

    order = np.argsort(scores)

    names = np.array(FEATURES)[order]
    values = np.array(scores)[order]

    plt.figure(figsize=(12, 9))

    bars = plt.barh(names, values)

    plt.bar_label(
        bars,
        fmt="%.4f",
        padding=4,
        fontsize=10
    )

    plt.axvline(
        baseline,
        linestyle="--",
        label=f"Random baseline: {baseline:.4f}"
    )

    plt.xlim(
        0,
        max(values) * 1.15
    )

    plt.xlabel(metric)

    plt.title(
        f"Single Feature Predictive Power - {metric}"
    )

    plt.legend(loc="lower right")
    plt.grid(axis="x", alpha=0.2)

    save_plot(filename)


# 7. THRESHOLD ANALYSIS

def plot_threshold_analysis():

    thresholds = [
        0.05, 0.10, 0.20, 0.30,
        0.40, 0.50, 0.60, 0.70,
        0.80, 0.90, 0.95, 0.99
    ]

    precision = [
        0.4368, 0.5495, 0.6614, 0.7397,
        0.7960, 0.8330, 0.8684, 0.8972,
        0.9264, 0.9514, 0.9738, 0.9953
    ]

    recall = [
        0.9915, 0.9896, 0.9857, 0.9811,
        0.9766, 0.9727, 0.9694, 0.9649,
        0.9577, 0.9421, 0.9168, 0.8244
    ]

    f1 = [
        0.6065, 0.7066, 0.7916, 0.8435,
        0.8771, 0.8974, 0.9161, 0.9298,
        0.9418, 0.9467, 0.9444, 0.9018
    ]

    plt.figure(figsize=(11, 7))

    plt.plot(
        thresholds,
        precision,
        marker="o",
        label="Precision"
    )

    plt.plot(
        thresholds,
        recall,
        marker="o",
        label="Recall"
    )

    plt.plot(
        thresholds,
        f1,
        marker="o",
        label="F1-score"
    )

    plt.axhline(
        0.95,
        linestyle=":",
        label="95% Recall target"
    )

    plt.axvline(
        0.5,
        linestyle="--",
        label="Default threshold"
    )

    plt.xlabel("Decision Threshold")
    plt.ylabel("Score")

    plt.title(
        "Threshold Analysis - Weight 172.82"
    )

    plt.legend()
    plt.grid(alpha=0.2)

    save_plot("07_threshold_analysis.png")


# 8. FRAUD BURST ANALYSIS

def plot_fraud_bursts():

    labels = [
        "First Observed Fraud",
        "Subsequent Fraud"
    ]

    detected = [153, 1343]
    total = [159, 1379]

    recall = [
        d / t for d, t in zip(detected, total)
    ]

    plt.figure(figsize=(9, 7))

    bars = plt.bar(labels, recall)

    for bar, d, t, r in zip(
        bars, detected, total, recall
    ):

        plt.text(
            bar.get_x() + bar.get_width() / 2,
            r + 0.015,
            f"{r:.2%}\n({d}/{t})",
            ha="center"
        )

    plt.ylim(0, 1.12)
    plt.ylabel("Recall")
    plt.title("Fraud Burst Analysis - Initial XGBoost")
    plt.grid(axis="y", alpha=0.2)

    save_plot("08_fraud_burst_analysis.png")


# 9. LEAKAGE AUDIT

def plot_leakage_audit():

    features = [
        "previous_tx_count",
        "previous_avg_amt",
        "amount_ratio",
        "minutes_since_last_tx",
        "tx_count_last_1h",
        "tx_count_last_24h",
        "amount_sum_last_24h"
    ]

    passed = [1000] * len(features)

    plt.figure(figsize=(12, 7))

    bars = plt.barh(
        features,
        passed
    )

    plt.bar_label(
        bars,
        labels=["1000/1000"] * len(features),
        padding=5
    )

    plt.xlim(0, 1250)
    plt.xlabel("Successful Feature Checks")

    plt.title(
        "Historical Feature Leakage Audit\n"
        "7,000 Checks | 0 Mismatches"
    )

    plt.grid(axis="x", alpha=0.2)

    save_plot("09_leakage_audit.png")


def main():

    print("\n=== GENERATING PRESENTATION PLOTS ===")

    plot_model_evolution()

    plot_false_positives()

    plot_feature_ablation()

    plot_class_weights()

    plot_single_features(
        ROC_AUC,
        "ROC-AUC",
        0.5,
        "05_single_feature_roc_auc.png"
    )

    plot_single_features(
        PR_AUC,
        "Average Precision",
        1538 / 259335,
        "06_single_feature_pr_auc.png"
    )

    plot_threshold_analysis()

    plot_fraud_bursts()

    plot_leakage_audit()

    print("\n=== ALL PLOTS SAVED ===")

    print(RESULTS_DIR.resolve())


if __name__ == "__main__":
    main()
