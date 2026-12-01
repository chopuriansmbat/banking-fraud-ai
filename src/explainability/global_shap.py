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

SAMPLE_SIZE = 10000
RANDOM_STATE = 42


def main():

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("=== GLOBAL SHAP ANALYSIS ===")

    engine = ShapEngine()

    train_df, val_df = prepare_data()

    X_train, X_val, y_train, y_val = select_features(
        train_df,
        val_df,
    )

    # Random validation sample
    X_sample = X_val.sample(
        n=SAMPLE_SIZE,
        random_state=RANDOM_STATE,
    )

    y_sample = y_val.loc[X_sample.index]

    print("\n=== SAMPLE INFORMATION ===")
    print("Transactions:", len(X_sample))
    print("Legitimate:", int((y_sample == 0).sum()))
    print("Fraud:", int((y_sample == 1).sum()))
    print("Fraud rate:", f"{y_sample.mean():.4%}")

    print("\nCalculating SHAP values...")

    results = engine.explain(X_sample)

    engine.verify(results)

    shap_values = results["shap_values"]

    # Calculate global importance
    importance = pd.DataFrame({
        "Feature": engine.features,
        "Mean_Absolute_SHAP": np.abs(
            shap_values
        ).mean(axis=0),
        "Mean_SHAP": shap_values.mean(axis=0),
        "SHAP_Std": shap_values.std(axis=0),
    })

    importance = importance.sort_values(
        "Mean_Absolute_SHAP",
        ascending=False,
    ).reset_index(drop=True)

    importance["Importance_Percent"] = (
        importance["Mean_Absolute_SHAP"]
        / importance["Mean_Absolute_SHAP"].sum()
        * 100
    )

    importance.insert(
        0,
        "Rank",
        np.arange(1, len(importance) + 1),
    )

    print("\n=== GLOBAL SHAP IMPORTANCE ===")

    print(
        importance.round(6).to_string(
            index=False
        )
    )

    # Save importance table
    importance.to_csv(
        RESULTS_DIR / "global_shap_importance.csv",
        index=False,
    )

    # Create horizontal importance chart
    plot_data = importance.sort_values(
        "Mean_Absolute_SHAP",
        ascending=True,
    )

    fig, ax = plt.subplots(
        figsize=(11, 8)
    )

    bars = ax.barh(
        plot_data["Feature"],
        plot_data["Mean_Absolute_SHAP"],
        color="#3478B8",
    )

    ax.bar_label(
        bars,
        fmt="%.3f",
        padding=4,
        fontsize=9,
    )

    ax.set_xlabel(
        "Mean Absolute SHAP Value"
    )

    ax.set_title(
        "Global SHAP Feature Importance\n"
        "Final XGBoost Model"
    )

    ax.grid(
        axis="x",
        alpha=0.2,
    )

    ax.set_xlim(
        0,
        plot_data["Mean_Absolute_SHAP"].max() * 1.18,
    )

    fig.tight_layout()

    fig.savefig(
        RESULTS_DIR / "global_shap_importance.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    # Create SHAP Explanation object
    explanation = shap.Explanation(
        values=shap_values,
        base_values=results["base_values"],
        feature_names=engine.features,
    )

    # Standard SHAP bar plot
    shap.plots.bar(
        explanation,
        max_display=len(engine.features),
        show=False,
    )

    plt.savefig(
        RESULTS_DIR / "shap_bar_plot.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close("all")

    # Save calculated SHAP values
    shap_df = pd.DataFrame(
        shap_values,
        columns=engine.features,
        index=X_sample.index,
    )

    shap_df.to_csv(
        RESULTS_DIR / "shap_values.csv",
        index_label="validation_index",
    )

    print("\n=== RESULTS SAVED ===")

    for filename in [
        "global_shap_importance.csv",
        "global_shap_importance.png",
        "shap_bar_plot.png",
        "shap_values.csv",
    ]:

        print(RESULTS_DIR / filename)

    print("\nSUCCESS: Global SHAP analysis completed")


if __name__ == "__main__":
    main()
