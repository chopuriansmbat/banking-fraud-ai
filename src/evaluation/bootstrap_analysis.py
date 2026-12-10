
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.metrics import average_precision_score

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[2]

RESULTS = ROOT / "results" / "statistical_analysis"

INPUT = RESULTS / "paired_test_predictions.csv"

N_BOOTSTRAP = 1000
SEED = 42
SMALL_LIMIT = 250.0

MODEL_NAMES = [
    "V1 Global",
    "V2 Global",
    "V2 Adaptive",
]

METRICS = [
    "Precision",
    "Recall",
    "F1",
    "Small_Amount_Recall",
    "Amount_Recall",
    "FP",
    "FN",
    "Missed_Fraud_Amount",
    "PR_AUC",
]

COMPARISONS = [
    (0, 1),
    (1, 2),
    (0, 2),
]


def safe_divide(a, b):
    return a / b if b > 0 else np.nan


def main():

    print("=" * 65)
    print("PAIRED STATISTICAL SIGNIFICANCE ANALYSIS")
    print("=" * 65)

    df = pd.read_csv(INPUT)

    assert len(df) == 555719
    assert df["test_index"].is_unique
    assert df["actual_label"].sum() == 2145

    y = df["actual_label"].to_numpy()
    amount = df["amount"].to_numpy()

    groups, unique_groups = pd.factorize(
        df["card_group"]
    )

    n_groups = len(unique_groups)

    assert n_groups == 924
    assert (groups >= 0).all()

    fraud = y == 1
    legitimate = y == 0

    small = fraud & (amount <= SMALL_LIMIT)

    predictions = [
        df["v1_prediction"].to_numpy(),
        df["v2_global_prediction"].to_numpy(),
        df["v2_adaptive_prediction"].to_numpy(),
    ]

    scores = [
        df["v1_score"].to_numpy(),
        df["v2_score"].to_numpy(),
    ]

    n = len(df)

    # Precompute additive transaction statistics.

    base = np.column_stack([
        fraud,
        small,
        fraud * amount,
    ]).astype(float)

    model_arrays = []

    for pred in predictions:

        model_arrays.append(
            np.column_stack([
                fraud & (pred == 1),
                legitimate & (pred == 1),
                small & (pred == 1),
                fraud * (pred == 1) * amount,
            ]).astype(float)
        )

    values = np.column_stack(
        [base] + model_arrays
    )

    # Aggregate statistics at card level.

    cluster_values = np.zeros(
        (n_groups, values.shape[1])
    )

    np.add.at(
        cluster_values,
        groups,
        values,
    )

    # Pre-sort scores for weighted AP.

    orders = [
        np.argsort(-s, kind="stable")
        for s in scores
    ]

    def weighted_ap(order, weights):

        # Handle tied scores using score groups.

        ordered_scores = (
            scores[0][order]
            if order is orders[0]
            else scores[1][order]
        )

        ordered_y = y[order]
        ordered_w = weights[order]

        tp = np.cumsum(
            ordered_w * ordered_y
        )

        total = np.cumsum(ordered_w)

        ends = np.r_[
            np.flatnonzero(
                np.diff(ordered_scores)
            ),
            len(order) - 1,
        ]

        tp = tp[ends]
        total = total[ends]

        if tp[-1] == 0:
            return np.nan

        precision = np.divide(
            tp,
            total,
            out=np.zeros_like(tp, dtype=float),
            where=total > 0,
        )

        recall_increment = (
            np.diff(np.r_[0, tp]) / tp[-1]
        )

        return np.sum(
            precision * recall_increment
        )

    def calculate(total, ap1, ap2):

        fraud_count = total[0]
        small_count = total[1]
        fraud_amount = total[2]

        result = []

        for i in range(3):

            start = 3 + i * 4

            tp, fp, small_tp, detected = (
                total[start:start + 4]
            )

            fn = fraud_count - tp

            result.append([
                safe_divide(tp, tp + fp),
                safe_divide(tp, fraud_count),
                safe_divide(
                    2 * tp,
                    2 * tp + fp + fn,
                ),
                safe_divide(
                    small_tp,
                    small_count,
                ),
                safe_divide(
                    detected,
                    fraud_amount,
                ),
                fp,
                fn,
                fraud_amount - detected,
                ap1 if i == 0 else ap2,
            ])

        return np.asarray(result)

    observed = calculate(
        values.sum(axis=0),
        average_precision_score(y, scores[0]),
        average_precision_score(y, scores[1]),
    )

    # Verify optimized AP implementation.

    ones = np.ones(n, dtype=np.int64)

    for i in range(2):

        expected = average_precision_score(
            y, scores[i]
        )

        actual = weighted_ap(
            orders[i], ones
        )

        assert np.isclose(
            expected,
            actual,
            atol=1e-10,
            rtol=0,
        )

    print("[PASS] Weighted AP verified")
    print("[PASS] Paired dataset verified")

    print(f"Transactions: {n:,}")
    print(f"Card groups: {n_groups}")
    print(f"Bootstrap repetitions: {N_BOOTSTRAP}")

    rows = []

    for method_index, method in enumerate([
        "Paired Bootstrap",
        "Paired Cluster Bootstrap",
    ]):

        print(f"\n=== {method.upper()} ===")

        rng = np.random.default_rng(
            SEED + method_index
        )

        samples = np.empty(
            (N_BOOTSTRAP, 3, len(METRICS))
        )

        for b in range(N_BOOTSTRAP):

            if method == "Paired Bootstrap":

                selected = rng.integers(
                    0, n, size=n
                )

                weights = np.bincount(
                    selected,
                    minlength=n,
                )

                total = weights @ values

            else:

                selected = rng.integers(
                    0,
                    n_groups,
                    size=n_groups,
                )

                cluster_weights = np.bincount(
                    selected,
                    minlength=n_groups,
                )

                weights = cluster_weights[groups]

                total = (
                    cluster_weights
                    @ cluster_values
                )

            ap1 = weighted_ap(
                orders[0], weights
            )

            ap2 = weighted_ap(
                orders[1], weights
            )

            samples[b] = calculate(
                total, ap1, ap2
            )

            if (b + 1) % 100 == 0:

                print(
                    f"Completed: "
                    f"{b + 1}/{N_BOOTSTRAP}"
                )

        assert np.isfinite(samples).all()

        for a, b in COMPARISONS:

            difference = (
                samples[:, b, :]
                - samples[:, a, :]
            )

            point = observed[b] - observed[a]

            lower = np.percentile(
                difference, 2.5, axis=0
            )

            upper = np.percentile(
                difference, 97.5, axis=0
            )

            for j, metric in enumerate(METRICS):

                if lower[j] > 0:
                    direction = "Positive"

                elif upper[j] < 0:
                    direction = "Negative"

                else:
                    direction = "Inconclusive"

                rows.append({
                    "Method": method,
                    "Comparison": (
                        f"{MODEL_NAMES[b]} "
                        f"vs {MODEL_NAMES[a]}"
                    ),
                    "Metric": metric,
                    "Baseline": observed[a, j],
                    "Compared": observed[b, j],
                    "Difference": point[j],
                    "CI_Lower": lower[j],
                    "CI_Upper": upper[j],
                    "CI_Excludes_Zero": (
                        lower[j] > 0
                        or upper[j] < 0
                    ),
                    "Direction": direction,
                    "Bootstrap_Repetitions": (
                        N_BOOTSTRAP
                    ),
                })

    results = pd.DataFrame(rows)

    results.to_csv(
        RESULTS / "bootstrap_results.csv",
        index=False,
    )

    cluster = results.loc[
        results["Method"]
        == "Paired Cluster Bootstrap"
    ].copy()

    cluster.to_csv(
        RESULTS / "cluster_bootstrap_results.csv",
        index=False,
    )

    plot_metrics = [
        "PR_AUC",
        "Precision",
        "Recall",
        "F1",
        "Small_Amount_Recall",
        "Amount_Recall",
    ]

    for i, comparison in enumerate(
        cluster["Comparison"].unique(),
        start=1,
    ):

        plot = (
            cluster.loc[
                cluster["Comparison"] == comparison
            ]
            .set_index("Metric")
            .loc[plot_metrics]
        )

        fig, ax = plt.subplots(
            figsize=(11, 6)
        )

        for j, metric in enumerate(plot_metrics):

            row = plot.loc[metric]

            color = (
                "#16a34a"
                if row["CI_Lower"] > 0
                else "#dc2626"
                if row["CI_Upper"] < 0
                else "#64748b"
            )

            ax.hlines(
                j,
                row["CI_Lower"] * 100,
                row["CI_Upper"] * 100,
                color=color,
                linewidth=3,
            )

            ax.scatter(
                row["Difference"] * 100,
                j,
                color=color,
                s=65,
                zorder=3,
            )

        ax.axvline(
            0,
            color="black",
            linestyle="--",
        )

        ax.set_yticks(
            range(len(plot_metrics)),
            plot_metrics,
        )

        ax.invert_yaxis()

        ax.set_xlabel(
            "Difference (percentage points)"
        )

        ax.set_title(
            comparison
            + "\n95% Cluster Bootstrap Intervals"
        )

        ax.grid(axis="x", alpha=0.2)

        fig.tight_layout()

        fig.savefig(
            RESULTS / f"bootstrap_ci_{i:02d}.png",
            dpi=300,
            bbox_inches="tight",
        )

        plt.close(fig)

    print("\n=== CLUSTER BOOTSTRAP RESULTS ===")

    print(
        cluster[[
            "Comparison",
            "Metric",
            "Difference",
            "CI_Lower",
            "CI_Upper",
            "CI_Excludes_Zero",
        ]].to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}",
        )
    )

    print("\n=== SAVED RESULTS ===")

    print("bootstrap_results.csv")
    print("cluster_bootstrap_results.csv")
    print("bootstrap_ci_01.png")
    print("bootstrap_ci_02.png")
    print("bootstrap_ci_03.png")

    print("\nModel retrained: NO")
    print("Thresholds changed: NO")

    print(
        "\nStatistical analysis completed successfully."
    )


if __name__ == "__main__":
    main()
