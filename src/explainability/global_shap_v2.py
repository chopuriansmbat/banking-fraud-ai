import gc
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from src.explainability.shap_engine_v2 import (
    ShapEngineV2
)

from src.evaluation.compare_advanced_features import (
    prepare_dataset,
    chronological_split
)


ROOT = Path(__file__).resolve().parents[2]

RESULTS_DIR = ROOT / "results" / "shap_v2"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

SAMPLE_SIZE = 10000
RANDOM_STATE = 42


def main():

    start_time = time.perf_counter()

    print("=" * 65)
    print("GLOBAL SHAP ANALYSIS")
    print("=" * 65)

    engine = ShapEngineV2()

    print("\nModel:", engine.config["model_name"])
    print("Features:", len(engine.features))

    # Prepare comparison validation data

    data = prepare_dataset()

    train, inner, comparison = chronological_split(data)

    del data, train, inner
    gc.collect()

    # Representative random sample

    sample = comparison.sample(
        n=min(SAMPLE_SIZE, len(comparison)),
        random_state=RANDOM_STATE
    ).copy()

    del comparison
    gc.collect()

    print("\nSAMPLE SUMMARY")

    print(f"Transactions: {len(sample):,}")
    print(f"Fraud: {sample['is_fraud'].sum():,}")

    print(
        f"Fraud rate: "
        f"{sample['is_fraud'].mean():.4%}"
    )

    # Calculate SHAP values

    print("\nCalculating SHAP values...")

    shap_start = time.perf_counter()

    results = engine.explain(sample)

    shap_seconds = time.perf_counter() - shap_start

    print(f"SHAP calculation time: {shap_seconds:.3f} s")

    engine.verify(results)

    X = results["features"]
    shap_values = results["shap_values"]
    base_values = results["base_values"]

    # Calculate global feature importance

    importance = pd.DataFrame({
        "Feature": engine.features,
        "Mean_Absolute_SHAP": np.abs(
            shap_values
        ).mean(axis=0),
        "Mean_SHAP": shap_values.mean(axis=0),
        "Std_SHAP": shap_values.std(axis=0)
    })

    importance["Importance_Percent"] = (
        importance["Mean_Absolute_SHAP"]
        / importance["Mean_Absolute_SHAP"].sum()
        * 100
    )

    importance = importance.sort_values(
        "Mean_Absolute_SHAP",
        ascending=False
    ).reset_index(drop=True)

    importance.insert(
        0,
        "Rank",
        np.arange(1, len(importance) + 1)
    )

    importance.to_csv(
        RESULTS_DIR / "global_shap_importance.csv",
        index=False
    )

    print("\nGLOBAL FEATURE IMPORTANCE")

    print(
        importance.to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}"
        )
    )

    # Save SHAP values

    shap_df = pd.DataFrame(
        shap_values,
        columns=engine.features,
        index=X.index
    )

    shap_df.to_csv(
        RESULTS_DIR / "shap_values.csv",
        index_label="validation_index"
    )

    # Save aligned sample features

    X.to_csv(
        RESULTS_DIR / "sample_features.csv",
        index_label="validation_index"
    )

    # Save aligned prediction information

    predictions = results[
        "prediction_results"
    ].copy()

    predictions["actual_label"] = (
        sample["is_fraud"].to_numpy()
    )

    predictions["base_value"] = base_values

    predictions["raw_margin"] = results[
        "raw_margins"
    ]

    predictions.to_csv(
        RESULTS_DIR / "sample_predictions.csv",
        index_label="validation_index"
    )

    # Plot global importance

    plot_data = importance.sort_values(
        "Mean_Absolute_SHAP",
        ascending=True
    )

    fig, ax = plt.subplots(figsize=(12, 13))

    ax.barh(
        plot_data["Feature"],
        plot_data["Mean_Absolute_SHAP"],
        color="#2563eb"
    )

    ax.set_title(
        "Global SHAP Feature Importance",
        fontsize=16,
        fontweight="bold",
        pad=20
    )

    ax.set_xlabel("Mean absolute SHAP value")

    ax.grid(
        axis="x",
        alpha=0.2
    )

    ax.set_axisbelow(True)

    fig.tight_layout()

    fig.savefig(
        RESULTS_DIR / "global_shap_importance.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("\n[PASS] Global importance plot saved")

    # Numeric feature beeswarm

    numeric_indices = [
        i
        for i, feature in enumerate(engine.features)
        if feature not in engine.predictor.categorical_features
    ]

    numeric_features = [
        engine.features[i]
        for i in numeric_indices
    ]

    numeric_explanation = shap.Explanation(
        values=shap_values[:, numeric_indices],
        base_values=base_values,
        data=X[numeric_features].to_numpy(
            dtype=float,
            na_value=np.nan
        ),
        feature_names=numeric_features
    )

    shap.plots.beeswarm(
        numeric_explanation,
        max_display=20,
        show=False,
        plot_size=(12, 10)
    )

    plt.title(
        "SHAP Beeswarm — Numeric Features",
        fontsize=15,
        pad=20
    )

    plt.savefig(
        RESULTS_DIR / "shap_beeswarm.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close("all")

    print("[PASS] Numeric beeswarm plot saved")

    # All-feature beeswarm without feature-value colors

    all_explanation = shap.Explanation(
        values=shap_values,
        base_values=base_values,
        feature_names=engine.features
    )

    shap.plots.beeswarm(
        all_explanation,
        max_display=32,
        color="#64748b",
        show=False,
        plot_size=(12, 14)
    )

    plt.title(
        "SHAP Distribution — All Features",
        fontsize=15,
        pad=20
    )

    plt.savefig(
        RESULTS_DIR / "shap_beeswarm_all.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close("all")

    print("[PASS] All-feature beeswarm plot saved")

    # Final verification

    checks = {
        "Feature importance count": (
            len(importance) == len(engine.features)
        ),

        "Importance percentages": np.isclose(
            importance["Importance_Percent"].sum(),
            100,
            atol=1e-6
        ),

        "Finite importance values": np.isfinite(
            importance["Mean_Absolute_SHAP"]
        ).all(),

        "SHAP and feature alignment": (
            shap_df.index.equals(X.index)
        ),

        "Prediction alignment": (
            predictions.index.equals(X.index)
        ),

        "Saved plots": all(
            (RESULTS_DIR / name).is_file()
            for name in [
                "global_shap_importance.png",
                "shap_beeswarm.png",
                "shap_beeswarm_all.png"
            ]
        )
    }

    print("\nFINAL CHECKS")

    for name, passed in checks.items():

        print(
            f"[{'PASS' if passed else 'FAIL'}] "
            f"{name}"
        )

    assert all(checks.values()), (
        "Global SHAP verification failed"
    )

    print("\nTOP 10 FEATURES")

    print(
        importance.head(10)[
            [
                "Rank",
                "Feature",
                "Mean_Absolute_SHAP",
                "Importance_Percent"
            ]
        ].to_string(index=False)
    )

    print("\nSaved files:")

    for path in sorted(RESULTS_DIR.iterdir()):

        if path.is_file():
            print(path.name)

    total_seconds = time.perf_counter() - start_time

    print(f"\nTotal execution time: {total_seconds:.2f} s")

    print("Independent test dataset: NOT USED")
    print("Global SHAP analysis completed successfully.")


if __name__ == "__main__":
    main()