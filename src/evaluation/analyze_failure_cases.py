
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[2]

INPUT = (
    ROOT / "results" / "statistical_analysis"
    / "paired_test_predictions.csv"
)

OUTPUT = ROOT / "results" / "failure_analysis"

V1_CONFIG = ROOT / "models" / "model_config.json"
V2_CONFIG = ROOT / "models" / "model_config_v2.json"


def main():

    start = perf_counter()

    OUTPUT.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("=" * 65)
    print("FAILURE CASE ANALYSIS")
    print("=" * 65)

    # Load saved model configurations.

    with open(V1_CONFIG, encoding="utf-8") as f:
        v1_config = json.load(f)

    with open(V2_CONFIG, encoding="utf-8") as f:
        v2_config = json.load(f)

    v1_threshold = float(
        v1_config["threshold"]
    )

    v2_global_threshold = float(
        v2_config["global_threshold"]
    )

    v2_small_threshold = float(
        v2_config["small_threshold"]
    )

    small_limit = float(
        v2_config["small_amount_limit"]
    )

    assert (
        0 < v2_small_threshold
        <= v2_global_threshold < 1
    )

    # Load paired test predictions.

    df = pd.read_csv(INPUT)

    assert len(df) == 555719
    assert df["test_index"].is_unique
    assert df["actual_label"].sum() == 2145
    assert df["card_group"].nunique() == 924

    required_columns = [
        "test_index",
        "card_group",
        "amount",
        "actual_label",
        "v1_score",
        "v1_prediction",
        "v2_score",
        "v2_global_prediction",
        "v2_adaptive_prediction",
    ]

    assert all(
        col in df.columns
        for col in required_columns
    )

    assert not df[
        required_columns
    ].isna().any().any()

    assert np.isfinite(df["amount"]).all()
    assert (df["amount"] >= 0).all()

    for col in [
        "actual_label",
        "v1_prediction",
        "v2_global_prediction",
        "v2_adaptive_prediction",
    ]:

        assert df[col].isin([0, 1]).all()

    for col in ["v1_score", "v2_score"]:

        assert np.isfinite(df[col]).all()
        assert df[col].between(0, 1).all()

    y = df["actual_label"]

    v1 = df["v1_prediction"]
    v2g = df["v2_global_prediction"]
    v2a = df["v2_adaptive_prediction"]

    print("[PASS] Dataset integrity")
    print("[PASS] Model configurations loaded")

    # Reconstruct thresholds and decision margins.

    df["v1_threshold"] = v1_threshold

    df["v2_global_threshold"] = (
        v2_global_threshold
    )

    df["v2_threshold"] = np.where(
        df["amount"] <= small_limit,
        v2_small_threshold,
        v2_global_threshold,
    )

    df["v1_margin"] = (
        df["v1_score"]
        - df["v1_threshold"]
    )

    df["v2_global_margin"] = (
        df["v2_score"]
        - df["v2_global_threshold"]
    )

    df["v2_margin"] = (
        df["v2_score"]
        - df["v2_threshold"]
    )

    assert np.array_equal(
        v1,
        (df["v1_margin"] >= 0).astype(int),
    )

    assert np.array_equal(
        v2a,
        (df["v2_margin"] >= 0).astype(int),
    )

    assert np.array_equal(
        v2g,
        (
            df["v2_score"]
            >= v2_global_threshold
        ).astype(int),
    )

    df["amount_group"] = np.where(
        df["amount"] <= small_limit,
        "Small",
        "Large",
    )

    print("[PASS] Threshold consistency")

    # All eight possible decision combinations.

    conditions = {

        "Recovered_Fraud": (
            (y == 1)
            & (v1 == 0)
            & (v2a == 1)
        ),

        "Regressed_Fraud": (
            (y == 1)
            & (v1 == 1)
            & (v2a == 0)
        ),

        "Persistent_Failure": (
            (y == 1)
            & (v1 == 0)
            & (v2a == 0)
        ),

        "New_False_Alarm": (
            (y == 0)
            & (v1 == 0)
            & (v2a == 1)
        ),

        "Resolved_False_Alarm": (
            (y == 0)
            & (v1 == 1)
            & (v2a == 0)
        ),

        "Persistent_False_Alarm": (
            (y == 0)
            & (v1 == 1)
            & (v2a == 1)
        ),

        "Consistent_TP": (
            (y == 1)
            & (v1 == 1)
            & (v2a == 1)
        ),

        "Consistent_TN": (
            (y == 0)
            & (v1 == 0)
            & (v2a == 0)
        ),
    }

    df["case_type"] = np.select(
        list(conditions.values()),
        list(conditions.keys()),
        default="Unknown",
    )

    unknown = df.loc[
        df["case_type"] == "Unknown"
    ]

    assert unknown.empty, (
        f"Unclassified transactions: {len(unknown)}"
    )

    membership_count = sum(
        mask.astype(int)
        for mask in conditions.values()
    )

    assert (membership_count == 1).all()

    print("[PASS] All eight case types classified")

    # Isolate the adaptive threshold effect.

    df["adaptive_changed_decision"] = (
        v2g != v2a
    )

    assert not (
        (v2g == 1) & (v2a == 0)
    ).any()

    assert (
        df.loc[
            df["adaptive_changed_decision"],
            "amount",
        ] <= small_limit
    ).all()

    print("[PASS] Adaptive threshold consistency")

    # Summarize decision transitions.

    summary = []
    selected_cases = []

    important_cases = [
        "Recovered_Fraud",
        "Regressed_Fraud",
        "Persistent_Failure",
        "New_False_Alarm",
        "Resolved_False_Alarm",
        "Persistent_False_Alarm",
    ]

    for name, mask in conditions.items():

        cases = df.loc[mask].copy()

        summary.append({

            "Case_Type": name,

            "Transactions": len(cases),

            "Small_Transactions": int(
                (
                    cases["amount"]
                    <= small_limit
                ).sum()
            ),

            "Large_Transactions": int(
                (
                    cases["amount"]
                    > small_limit
                ).sum()
            ),

            "Total_Amount": (
                cases["amount"].sum()
            ),

            "Mean_Amount": (
                cases["amount"].mean()
            ),

            "Median_Amount": (
                cases["amount"].median()
            ),

            "Mean_V1_Score": (
                cases["v1_score"].mean()
            ),

            "Mean_V2_Score": (
                cases["v2_score"].mean()
            ),

            "Adaptive_Decision_Changes": int(
                cases[
                    "adaptive_changed_decision"
                ].sum()
            ),
        })

        if name not in important_cases:
            continue

        cases = cases.sort_values(
            ["amount", "test_index"],
            ascending=[False, True],
        )

        cases.to_csv(
            OUTPUT / f"{name.lower()}.csv",
            index=False,
        )

        if cases.empty:
            continue

        # Case 1: highest transaction amount.

        highest = cases.head(1).copy()

        highest["selection_reason"] = (
            "Highest transaction amount"
        )

        selected_cases.append(highest)

        # Case 2: closest to V2 threshold.

        nearest_index = (
            cases["v2_margin"]
            .abs()
            .idxmin()
        )

        nearest = cases.loc[
            [nearest_index]
        ].copy()

        nearest["selection_reason"] = (
            "Closest to V2 decision threshold"
        )

        selected_cases.append(nearest)

        # Case 3: closest to median amount.

        median_amount = (
            cases["amount"].median()
        )

        median_index = (
            cases["amount"] - median_amount
        ).abs().idxmin()

        representative = cases.loc[
            [median_index]
        ].copy()

        representative["selection_reason"] = (
            "Closest to median transaction amount"
        )

        selected_cases.append(representative)

    summary = pd.DataFrame(summary)

    counts = summary.set_index(
        "Case_Type"
    )["Transactions"]

    # Reconcile all decision groups.

    assert counts.sum() == 555719

    assert (
        counts["Recovered_Fraud"]
        + counts["Regressed_Fraud"]
        + counts["Persistent_Failure"]
        + counts["Consistent_TP"]
        == 2145
    )

    assert (
        counts["New_False_Alarm"]
        + counts["Resolved_False_Alarm"]
        + counts["Persistent_False_Alarm"]
        + counts["Consistent_TN"]
        == 553574
    )

    # V1 false negatives.

    assert (
        counts["Persistent_Failure"]
        + counts["Recovered_Fraud"]
        == 157
    )

    # V2 false negatives.

    assert (
        counts["Persistent_Failure"]
        + counts["Regressed_Fraud"]
        == 125
    )

    # V1 true positives.

    assert (
        counts["Consistent_TP"]
        + counts["Regressed_Fraud"]
        == 1988
    )

    # V2 true positives.

    assert (
        counts["Consistent_TP"]
        + counts["Recovered_Fraud"]
        == 2020
    )

    # V1 false positives.

    assert (
        counts["Persistent_False_Alarm"]
        + counts["Resolved_False_Alarm"]
        == 151
    )

    # V2 false positives.

    assert (
        counts["Persistent_False_Alarm"]
        + counts["New_False_Alarm"]
        == 348
    )

    # V1 true negatives.

    assert (
        counts["Consistent_TN"]
        + counts["New_False_Alarm"]
        == 553423
    )

    # V2 true negatives.

    assert (
        counts["Consistent_TN"]
        + counts["Resolved_False_Alarm"]
        == 553226
    )

    # Net changes.

    assert (
        counts["Recovered_Fraud"]
        - counts["Regressed_Fraud"]
        == 32
    )

    assert (
        counts["New_False_Alarm"]
        - counts["Resolved_False_Alarm"]
        == 197
    )

    print("[PASS] Fraud case reconciliation")
    print("[PASS] False alarm reconciliation")
    print("[PASS] All confusion matrix counts verified")

    # Adaptive threshold recovered fraud.

    adaptive_recovered = df.loc[
        (y == 1)
        & (v2g == 0)
        & (v2a == 1)
    ].copy()

    # Adaptive threshold additional false alarms.

    adaptive_false_alarms = df.loc[
        (y == 0)
        & (v2g == 0)
        & (v2a == 1)
    ].copy()

    assert len(adaptive_recovered) == 34
    assert len(adaptive_false_alarms) == 142

    assert (
        df["adaptive_changed_decision"].sum()
        == 176
    )

    assert np.isclose(
        adaptive_recovered["amount"].sum(),
        1641.72,
        atol=0.01,
        rtol=0,
    )

    adaptive_recovered.to_csv(
        OUTPUT / "adaptive_recovered_fraud.csv",
        index=False,
    )

    adaptive_false_alarms.to_csv(
        OUTPUT / "adaptive_false_alarms.csv",
        index=False,
    )

    # Select a fraud recovered exclusively
    # through the adaptive threshold.

    if not adaptive_recovered.empty:

        adaptive_example = (
            adaptive_recovered
            .sort_values(
                ["amount", "test_index"],
                ascending=[False, True],
            )
            .head(1)
            .copy()
        )

        adaptive_example["selection_reason"] = (
            "Fraud recovered by adaptive threshold"
        )

        selected_cases.append(
            adaptive_example
        )

    # Select an additional false alarm
    # caused by the adaptive threshold.

    if not adaptive_false_alarms.empty:

        adaptive_fp_example = (
            adaptive_false_alarms
            .sort_values(
                ["v2_score", "test_index"],
                ascending=[False, True],
            )
            .head(1)
            .copy()
        )

        adaptive_fp_example["selection_reason"] = (
            "False alarm caused by adaptive threshold"
        )

        selected_cases.append(
            adaptive_fp_example
        )

    print("[PASS] Adaptive threshold effect verified")

    # Combine selected cases.

    selected = pd.concat(
        selected_cases,
        ignore_index=True,
    )

    # Preserve every selection reason while
    # avoiding duplicate transactions.

    selection_reasons = (
        selected.groupby(
            "test_index",
            sort=False,
        )["selection_reason"]
        .agg(
            lambda values: " | ".join(
                dict.fromkeys(values)
            )
        )
    )

    selected = (
        selected.drop_duplicates(
            subset="test_index"
        )
        .copy()
    )

    selected["selection_reason"] = (
        selected["test_index"]
        .map(selection_reasons)
    )

    assert selected["test_index"].is_unique

    selected.to_csv(
        OUTPUT / "selected_cases.csv",
        index=False,
    )

    summary.to_csv(
        OUTPUT / "failure_summary.csv",
        index=False,
    )

    # Fraud decision transition matrix.

    fraud_matrix = pd.crosstab(
        v1[y == 1],
        v2a[y == 1],
    ).reindex(
        index=[0, 1],
        columns=[0, 1],
        fill_value=0,
    )

    fraud_matrix.index = [
        "V1 Missed",
        "V1 Detected",
    ]

    fraud_matrix.columns = [
        "V2 Missed",
        "V2 Detected",
    ]

    fraud_matrix.to_csv(
        OUTPUT / "fraud_transition_matrix.csv"
    )

    # Legitimate transaction transition matrix.

    legitimate_matrix = pd.crosstab(
        v1[y == 0],
        v2a[y == 0],
    ).reindex(
        index=[0, 1],
        columns=[0, 1],
        fill_value=0,
    )

    legitimate_matrix.index = [
        "V1 Legitimate",
        "V1 False Alarm",
    ]

    legitimate_matrix.columns = [
        "V2 Legitimate",
        "V2 False Alarm",
    ]

    legitimate_matrix.to_csv(
        OUTPUT / "legitimate_transition_matrix.csv"
    )

    # Financial impact analysis.

    recovered_amount = df.loc[
        conditions["Recovered_Fraud"],
        "amount",
    ].sum()

    regressed_amount = df.loc[
        conditions["Regressed_Fraud"],
        "amount",
    ].sum()

    persistent_amount = df.loc[
        conditions["Persistent_Failure"],
        "amount",
    ].sum()

    net_detected_amount = (
        recovered_amount
        - regressed_amount
    )

    assert np.isclose(
        net_detected_amount,
        4874.15,
        atol=0.01,
        rtol=0,
    )

    financial_summary = pd.DataFrame([

        {
            "Metric": "Recovered_Fraud_Amount",
            "Amount": recovered_amount,
        },

        {
            "Metric": "Regressed_Fraud_Amount",
            "Amount": regressed_amount,
        },

        {
            "Metric": "Persistent_Failure_Amount",
            "Amount": persistent_amount,
        },

        {
            "Metric": "Net_Additional_Detected_Amount",
            "Amount": net_detected_amount,
        },

        {
            "Metric": "Adaptive_Recovered_Amount",
            "Amount": (
                adaptive_recovered["amount"].sum()
            ),
        },

    ])

    financial_summary.to_csv(
        OUTPUT / "financial_summary.csv",
        index=False,
    )

    print("[PASS] Financial amount reconciliation")

    # Plot 1: failure case comparison.

    plot_data = (
        summary.set_index("Case_Type")
        .loc[important_cases]
    )

    fig, ax = plt.subplots(
        figsize=(12, 7)
    )

    bars = ax.barh(
        [
            name.replace("_", " ")
            for name in plot_data.index
        ],
        plot_data["Transactions"],
        color=[
            "#16a34a",
            "#dc2626",
            "#991b1b",
            "#d97706",
            "#16a34a",
            "#b45309",
        ],
    )

    ax.bar_label(
        bars,
        padding=5,
    )

    ax.set_xlim(
        0,
        max(
            plot_data["Transactions"].max(),
            1,
        ) * 1.20,
    )

    ax.set_xlabel("Transactions")

    ax.set_title(
        "V1 vs V2 Adaptive: Decision Changes"
    )

    ax.invert_yaxis()

    ax.grid(
        axis="x",
        alpha=0.2,
    )

    fig.tight_layout()

    fig.savefig(
        OUTPUT / "01_failure_case_comparison.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    # Plot 2: small vs large fraud errors.

    fraud_cases = [
        "Recovered_Fraud",
        "Regressed_Fraud",
        "Persistent_Failure",
    ]

    plot_data = (
        summary.set_index("Case_Type")
        .loc[fraud_cases]
        .copy()
    )

    plot_data.index = [
        name.replace("_", " ")
        for name in plot_data.index
    ]

    ax = plot_data[
        [
            "Small_Transactions",
            "Large_Transactions",
        ]
    ].plot(
        kind="bar",
        stacked=True,
        figsize=(10, 6),
        rot=10,
        color=[
            "#2563eb",
            "#94a3b8",
        ],
    )

    for bar_container in ax.containers:

        labels = [
            str(int(bar.get_height()))
            if bar.get_height() > 0
            else ""
            for bar in bar_container
        ]

        ax.bar_label(
            bar_container,
            labels=labels,
            label_type="center",
            color="white",
        )

    ax.set_ylabel("Fraud transactions")

    ax.set_title(
        "Failure Cases by Transaction Amount"
    )

    ax.legend(
        [
            f"Small (<= ${small_limit:.0f})",
            f"Large (> ${small_limit:.0f})",
        ]
    )

    ax.grid(
        axis="y",
        alpha=0.2,
    )

    plt.tight_layout()

    plt.savefig(
        OUTPUT / "02_failure_amount_groups.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()

    # Plot 3: financial impact.

    financial_labels = [
        "Recovered fraud",
        "Regressed fraud",
        "Persistent failure",
        "Net additional detected",
    ]

    financial_values = [
        recovered_amount,
        regressed_amount,
        persistent_amount,
        net_detected_amount,
    ]

    fig, ax = plt.subplots(
        figsize=(11, 6)
    )

    bars = ax.barh(
        financial_labels,
        financial_values,
        color=[
            "#16a34a",
            "#dc2626",
            "#991b1b",
            "#2563eb",
        ],
    )

    ax.bar_label(
        bars,
        labels=[
            f"${value:,.2f}"
            for value in financial_values
        ],
        padding=5,
    )

    ax.set_xlim(
        min(0, min(financial_values)) * 1.2,
        max(financial_values) * 1.25,
    )

    ax.set_xlabel("Fraud transaction amount ($)")

    ax.set_title(
        "Financial Impact of Decision Changes"
    )

    ax.invert_yaxis()

    ax.grid(
        axis="x",
        alpha=0.2,
    )

    fig.tight_layout()

    fig.savefig(
        OUTPUT / "03_failure_financial_impact.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    # Plot 4: adaptive threshold trade-off.

    fig, ax = plt.subplots(
        figsize=(9, 6)
    )

    bars = ax.bar(
        [
            "Recovered fraud",
            "Additional false alarms",
        ],
        [
            len(adaptive_recovered),
            len(adaptive_false_alarms),
        ],
        color=[
            "#16a34a",
            "#d97706",
        ],
        width=0.55,
    )

    ax.bar_label(
        bars,
        padding=5,
    )

    ax.set_ylim(
        0,
        len(adaptive_false_alarms) * 1.2,
    )

    ax.set_ylabel("Transactions")

    ax.set_title(
        "Adaptive Threshold: Detection Trade-off"
    )

    ax.grid(
        axis="y",
        alpha=0.2,
    )

    fig.tight_layout()

    fig.savefig(
        OUTPUT / "04_adaptive_threshold_effect.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    # Terminal results.

    print("\n=== FAILURE SUMMARY ===")

    print(
        summary[[
            "Case_Type",
            "Transactions",
            "Small_Transactions",
            "Large_Transactions",
            "Total_Amount",
            "Adaptive_Decision_Changes",
        ]].to_string(
            index=False,
            float_format=lambda x: f"{x:.2f}",
        )
    )

    print("\n=== FRAUD TRANSITION MATRIX ===")

    print(
        fraud_matrix.to_string()
    )

    print("\n=== LEGITIMATE TRANSITION MATRIX ===")

    print(
        legitimate_matrix.to_string()
    )

    print("\n=== NET DECISION CHANGES ===")

    print(
        "Recovered fraud:",
        counts["Recovered_Fraud"],
    )

    print(
        "Regressed fraud:",
        counts["Regressed_Fraud"],
    )

    print(
        "Persistent missed fraud:",
        counts["Persistent_Failure"],
    )

    print(
        "New false alarms:",
        counts["New_False_Alarm"],
    )

    print(
        "Resolved false alarms:",
        counts["Resolved_False_Alarm"],
    )

    print(
        "Persistent false alarms:",
        counts["Persistent_False_Alarm"],
    )

    print(
        "Net additional detected fraud:",
        counts["Recovered_Fraud"]
        - counts["Regressed_Fraud"],
    )

    print(
        "Net additional false alarms:",
        counts["New_False_Alarm"]
        - counts["Resolved_False_Alarm"],
    )

    print("\n=== ADAPTIVE THRESHOLD EFFECT ===")

    print(
        "Recovered fraud:",
        len(adaptive_recovered),
    )

    print(
        "Additional false alarms:",
        len(adaptive_false_alarms),
    )

    print(
        "Additional detected fraud amount:",
        f"${adaptive_recovered['amount'].sum():,.2f}",
    )

    print(
        "False alarms per additional detected fraud:",
        f"{len(adaptive_false_alarms) / len(adaptive_recovered):.2f}",
    )

    print("\n=== FINANCIAL IMPACT ===")

    print(
        financial_summary.to_string(
            index=False,
            float_format=lambda x: f"${x:,.2f}",
        )
    )

    print("\n=== SELECTED CASES FOR SHAP ===")

    print(
        selected[[
            "test_index",
            "case_type",
            "amount",
            "v1_score",
            "v2_score",
            "v1_threshold",
            "v2_threshold",
            "selection_reason",
        ]].to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}",
        )
    )

    print(
        f"\nUnique selected cases: {len(selected)}"
    )

    print("\n=== SAVED FILES ===")

    for path in sorted(OUTPUT.iterdir()):

        if path.is_file():
            print(path.name)

    print("\nModel retrained: NO")
    print("Thresholds changed: NO")
    print("Feature engineering repeated: NO")

    print(
        f"Execution time: "
        f"{perf_counter() - start:.2f} seconds"
    )

    print(
        "\nFailure case analysis completed successfully."
    )


if __name__ == "__main__":
    main()
