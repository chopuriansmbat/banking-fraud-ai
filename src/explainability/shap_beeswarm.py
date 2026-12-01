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

RESULTS_DIR = PROJECT_ROOT / "results" / "shap"


def main():

    print("=== SHAP BEESWARM ANALYSIS ===")

    engine = ShapEngine()

    # Load previously calculated SHAP values
    shap_df = pd.read_csv(
    RESULTS_DIR / "shap_values.csv",
    index_col="validation_index",
)

    print("Loaded SHAP values:", shap_df.shape)

    if list(shap_df.columns) != engine.features:
        raise ValueError("SHAP feature names mismatch")

    if not shap_df.index.is_unique:
        raise ValueError("Duplicate SHAP indices")

    # Prepare original feature values
    train_df, val_df = prepare_data()

    X_train, X_val, y_train, y_val = select_features(
        train_df,
        val_df,
    )

    # Restore the same transactions and order
    X_sample = X_val.loc[
        shap_df.index,
        engine.features,
    ].copy()

    if not X_sample.index.equals(shap_df.index):
        raise ValueError("Transaction index mismatch")

    # Numerical features only for color visualization
    numeric_features = [
        feature
        for feature in engine.features
        if feature not in engine.categorical_features
    ]

    explanation = shap.Explanation(
        values=shap_df[numeric_features].to_numpy(),
        data=X_sample[numeric_features].to_numpy(
            dtype=float
        ),
        feature_names=numeric_features,
    )

    # Create numerical feature beeswarm plot
    shap.plots.beeswarm(
        explanation,
        max_display=len(numeric_features),
        show=False,
        plot_size=(12, 9),
    )

    plt.title(
        "SHAP Beeswarm Plot - Numerical Features\n"
        "Final XGBoost Model",
        pad=20,
    )

    plt.savefig(
        RESULTS_DIR / "shap_beeswarm.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close("all")

    # All features, including categorical features
    all_feature_explanation = shap.Explanation(
        values=shap_df.to_numpy(),
        feature_names=engine.features,
    )

    shap.plots.beeswarm(
        all_feature_explanation,
        max_display=len(engine.features),
        show=False,
        color="#3478B8",
        color_bar=False,
        plot_size=(12, 10),
    )

    plt.title(
        "SHAP Distribution - All Features\n"
        "Final XGBoost Model",
        pad=20,
    )

    plt.savefig(
        RESULTS_DIR / "shap_beeswarm_all.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close("all")

    # Analyze categorical features separately
    for feature in engine.categorical_features:

        category_data = pd.DataFrame({
            "Category": X_sample[feature].astype(str),
            "SHAP": shap_df[feature].to_numpy(),
        })

        summary = (
            category_data
            .groupby("Category")["SHAP"]
            .agg(["count", "mean", "median", "std"])
            .sort_values("mean")
        )

        summary.to_csv(
            RESULTS_DIR / f"shap_{feature}_summary.csv"
        )

        fig, ax = plt.subplots(
            figsize=(12, 7)
        )

        colors = [
            "#D94B64" if value > 0 else "#3478B8"
            for value in summary["mean"]
        ]

        ax.barh(
            summary.index,
            summary["mean"],
            color=colors,
        )

        ax.axvline(
            0,
            color="black",
            linewidth=0.8,
        )

        ax.set_xlabel("Mean SHAP Value")

        ax.set_title(
            f"SHAP Analysis by {feature.title()}"
        )

        ax.grid(axis="x", alpha=0.2)

        fig.tight_layout()

        fig.savefig(
            RESULTS_DIR / f"shap_{feature}.png",
            dpi=300,
            bbox_inches="tight",
        )

        plt.close(fig)

        print(f"\n=== {feature.upper()} SHAP ===")

        print(
            summary.round(6).to_string()
        )

    print("\n=== RESULTS SAVED ===")

    for filename in [
        "shap_beeswarm.png",
        "shap_beeswarm_all.png",
        "shap_category.png",
        "shap_gender.png",
        "shap_category_summary.csv",
        "shap_gender_summary.csv",
    ]:

        print(RESULTS_DIR / filename)

    print("\nSUCCESS: SHAP beeswarm analysis completed")


if __name__ == "__main__":
    main()
