from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap

from src.explainability.shap_engine import ShapEngine

from src.preprocessing.prepare_model_data import (
    prepare_data,
    select_features,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]

SHAP_DIR = PROJECT_ROOT / "results" / "shap"

RESULTS_DIR = SHAP_DIR / "dependence"


FEATURE_PAIRS = [
    ("amt", "amount_ratio"),
    ("amount_sum_last_24h", "tx_count_last_24h"),
    ("hour", "amt"),
    ("previous_tx_count", "age"),
    ("amount_ratio", "previous_avg_amt"),
    ("tx_count_last_24h", "tx_count_last_1h"),
    ("minutes_since_last_tx", "tx_count_last_24h"),
    ("tx_count_last_1h", "amount_sum_last_24h"),
    ("age", "previous_tx_count"),
    ("distance_km", "amt"),
]


def create_dependence_plot(
    X,
    shap_df,
    feature,
    interaction_feature,
):

    feature_explanation = shap.Explanation(
        values=shap_df[feature].to_numpy(),
        data=X[feature].to_numpy(dtype=float),
        feature_names=feature,
    )

    interaction_explanation = shap.Explanation(
        values=shap_df[
            interaction_feature
        ].to_numpy(),
        data=X[
            interaction_feature
        ].to_numpy(dtype=float),
        feature_names=interaction_feature,
    )

    fig, ax = plt.subplots(
        figsize=(11, 7)
    )

    shap.plots.scatter(
        feature_explanation,
        color=interaction_explanation,
        hist=False,
        alpha=0.65,
        ax=ax,
        show=False,
    )

    ax.axhline(
        0,
        color="gray",
        linestyle="--",
        linewidth=1,
    )

    ax.set_title(
        f"SHAP Dependence Plot\n"
        f"{feature} vs {interaction_feature}",
        fontsize=14,
    )

    ax.grid(alpha=0.15)

    fig.tight_layout()

    output_path = (
        RESULTS_DIR
        / f"dependence_{feature}.png"
    )

    fig.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    print("Saved:", output_path.name)


def create_hour_analysis(X, shap_df, y):

    hour_data = pd.DataFrame({
        "Hour": X["hour"].to_numpy(),
        "SHAP": shap_df["hour"].to_numpy(),
        "Actual_Class": y.to_numpy(),
    })

    summary = (
        hour_data.groupby("Hour")
        .agg(
            Transactions=("SHAP", "size"),
            Mean_SHAP=("SHAP", "mean"),
            Median_SHAP=("SHAP", "median"),
            Mean_Absolute_SHAP=(
                "SHAP",
                lambda x: x.abs().mean(),
            ),
            Fraud_Count=("Actual_Class", "sum"),
            Fraud_Rate=("Actual_Class", "mean"),
        )
        .reset_index()
    )

    print("\n=== HOURLY SHAP ANALYSIS ===")

    print(
        summary.round(6).to_string(
            index=False
        )
    )

    summary.to_csv(
        RESULTS_DIR / "hour_shap_summary.csv",
        index=False,
    )

    fig, ax = plt.subplots(
        figsize=(12, 6)
    )

    colors = [
        "#E84B64" if value > 0
        else "#3478B8"
        for value in summary["Mean_SHAP"]
    ]

    ax.bar(
        summary["Hour"],
        summary["Mean_SHAP"],
        color=colors,
    )

    ax.axhline(
        0,
        color="black",
        linewidth=0.8,
    )

    ax.set_xticks(range(24))
    ax.set_xlabel("Transaction Hour")
    ax.set_ylabel("Mean SHAP Value")

    ax.set_title(
        "Average SHAP Contribution by Hour"
    )

    ax.grid(
        axis="y",
        alpha=0.2,
    )

    fig.tight_layout()

    fig.savefig(
        RESULTS_DIR / "hour_shap_analysis.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)


def create_binned_analysis(
    X,
    shap_df,
    feature,
):

    data = pd.DataFrame({
        "Feature_Value": X[feature].to_numpy(),
        "SHAP": shap_df[feature].to_numpy(),
    })

    data = data.replace(
        [np.inf, -np.inf],
        np.nan,
    ).dropna()

    if data["Feature_Value"].nunique() <= 20:

        data["Group"] = data["Feature_Value"]

    else:

        data["Group"] = pd.qcut(
            data["Feature_Value"],
            q=10,
            duplicates="drop",
        )

    summary = (
        data.groupby(
            "Group",
            observed=True,
        )
        .agg(
            Transactions=("SHAP", "size"),
            Mean_Feature_Value=(
                "Feature_Value",
                "mean",
            ),
            Mean_SHAP=("SHAP", "mean"),
            Median_SHAP=("SHAP", "median"),
            Positive_SHAP_Rate=(
                "SHAP",
                lambda x: (x > 0).mean(),
            ),
        )
        .reset_index()
    )

    summary.to_csv(
        RESULTS_DIR / f"binned_{feature}.csv",
        index=False,
    )

    fig, ax = plt.subplots(
        figsize=(11, 6)
    )

    ax.plot(
        summary["Mean_Feature_Value"],
        summary["Mean_SHAP"],
        marker="o",
        linewidth=2,
        color="#3478B8",
    )

    ax.axhline(
        0,
        color="gray",
        linestyle="--",
    )

    ax.set_xlabel(feature)
    ax.set_ylabel("Mean SHAP Value")

    ax.set_title(
        f"Binned SHAP Analysis - {feature}"
    )

    ax.grid(alpha=0.2)

    fig.tight_layout()

    fig.savefig(
        RESULTS_DIR / f"binned_{feature}.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    print(f"\n=== BINNED ANALYSIS: {feature} ===")

    print(
        summary.round(6).to_string(
            index=False
        )
    )


def main():

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("=== SHAP DEPENDENCE ANALYSIS ===")

    engine = ShapEngine()

    # Load existing SHAP values
    shap_df = pd.read_csv(
        SHAP_DIR / "shap_values.csv",
        index_col="validation_index",
    )

    if list(shap_df.columns) != engine.features:
        raise ValueError("SHAP feature mismatch")

    if not shap_df.index.is_unique:
        raise ValueError("Duplicate SHAP indices")

    print("Loaded SHAP values:", shap_df.shape)

    # Restore validation feature values
    train_df, val_df = prepare_data()

    X_train, X_val, y_train, y_val = (
        select_features(
            train_df,
            val_df,
        )
    )

    X_sample = X_val.loc[
        shap_df.index,
        engine.features,
    ].copy()

    y_sample = y_val.loc[
        shap_df.index
    ].copy()

    if not X_sample.index.equals(shap_df.index):
        raise ValueError("Feature index mismatch")

    if not y_sample.index.equals(shap_df.index):
        raise ValueError("Target index mismatch")

    print("\n=== DEPENDENCE PLOTS ===")

    for feature, interaction_feature in FEATURE_PAIRS:

        create_dependence_plot(
            X_sample,
            shap_df,
            feature,
            interaction_feature,
        )

    # Detailed hour analysis
    create_hour_analysis(
        X_sample,
        shap_df,
        y_sample,
    )

    # Binned feature analysis
    for feature in [
        "amt",
        "amount_sum_last_24h",
        "amount_ratio",
        "previous_tx_count",
        "tx_count_last_24h",
        "minutes_since_last_tx",
        "tx_count_last_1h",
    ]:

        create_binned_analysis(
            X_sample,
            shap_df,
            feature,
        )

    print("\n=== RESULTS SAVED ===")

    files = sorted(
        RESULTS_DIR.iterdir()
    )

    for path in files:
        print(path.name)

    print("\nTotal files:", len(files))
    print("Output directory:", RESULTS_DIR)

    print(
        "\nSUCCESS: SHAP dependence analysis completed"
    )


if __name__ == "__main__":
    main()
