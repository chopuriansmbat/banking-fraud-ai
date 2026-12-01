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

RESULTS_DIR = (
    PROJECT_ROOT / "results" / "shap" / "heatmap"
)

RANDOM_STATE = 42


def sample_positions(positions, size, rng):

    positions = np.asarray(positions)

    if len(positions) <= size:
        return positions

    return rng.choice(
        positions,
        size=size,
        replace=False,
    )


def create_heatmap(
    engine,
    X_group,
    y_group,
    group_name,
):

    print(f"\n=== {group_name} HEATMAP ===")

    print("Transactions:", len(X_group))
    print("Actual fraud:", int(y_group.sum()))

    # Calculate SHAP explanations
    results = engine.explain(X_group)

    engine.verify(results)

    shap_values = results["shap_values"]

    base_values = results["base_values"]

    risk_scores = results["model_scores"]

    predictions = results["predictions"]

    raw_margins = results["raw_margins"]

    # Create SHAP Explanation object
    explanation = shap.Explanation(
        values=shap_values,
        base_values=base_values,
        feature_names=engine.features,
    )

    # Order transactions by model score
    instance_order = np.argsort(
        risk_scores
    )

    # Create Heatmap
    shap.plots.heatmap(
        explanation,
        instance_order=instance_order,
        max_display=17,
        plot_width=14,
        show=False,
    )

    fig = plt.gcf()

    fig.suptitle(
        f"SHAP Heatmap - {group_name}\n"
        f"Transactions: {len(X_group)} | "
        f"Sorted by model score",
        fontsize=14,
        y=1.03,
    )

    output_path = (
        RESULTS_DIR
        / f"heatmap_{group_name}.png"
    )

    fig.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close("all")

    # Save transaction-level SHAP values
    shap_df = pd.DataFrame(
        shap_values,
        columns=engine.features,
        index=X_group.index,
    )

    shap_df.index.name = "validation_index"

    shap_df.insert(
        0,
        "actual_class",
        y_group.to_numpy(),
    )

    shap_df.insert(
        1,
        "predicted_class",
        predictions,
    )

    shap_df.insert(
        2,
        "risk_score",
        risk_scores,
    )

    shap_df.insert(
        3,
        "raw_margin",
        raw_margins,
    )

    shap_df.insert(
        4,
        "base_value",
        base_values,
    )

    shap_df.to_csv(
        RESULTS_DIR
        / f"heatmap_{group_name}_values.csv"
    )

    # Group-level SHAP statistics
    importance = pd.DataFrame({
        "Feature": engine.features,
        "Mean_SHAP": np.mean(
            shap_values,
            axis=0,
        ),
        "Mean_Absolute_SHAP": np.mean(
            np.abs(shap_values),
            axis=0,
        ),
        "Positive_SHAP_Rate": np.mean(
            shap_values > 0,
            axis=0,
        ),
    })

    importance = importance.sort_values(
        "Mean_Absolute_SHAP",
        ascending=False,
    )

    importance.to_csv(
        RESULTS_DIR
        / f"heatmap_{group_name}_importance.csv",
        index=False,
    )

    print("\nTop 5 features:")

    print(
        importance.head(5)
        .round(6)
        .to_string(index=False)
    )

    print("\nSaved:", output_path.name)

    return {
        "Group": group_name,
        "Transactions": len(X_group),
        "Actual_Fraud": int(y_group.sum()),
        "Predicted_Fraud": int(
            predictions.sum()
        ),
        "Min_Score": float(
            risk_scores.min()
        ),
        "Mean_Score": float(
            risk_scores.mean()
        ),
        "Median_Score": float(
            np.median(risk_scores)
        ),
        "Max_Score": float(
            risk_scores.max()
        ),
    }


def main():

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("=== SHAP HEATMAP ANALYSIS ===")

    rng = np.random.default_rng(
        RANDOM_STATE
    )

    engine = ShapEngine()

    train_df, val_df = prepare_data()

    X_train, X_val, y_train, y_val = (
        select_features(
            train_df,
            val_df,
        )
    )

    X_val = engine.prepare_features(X_val)

    print("\nPredicting validation transactions...")

    scores = engine.model.predict_proba(
        X_val,
        iteration_range=engine.iteration_range,
    )[:, 1]

    predictions = (
        scores >= engine.threshold
    ).astype(int)

    actual = y_val.to_numpy()

    tp_positions = np.flatnonzero(
        (actual == 1) & (predictions == 1)
    )

    tn_positions = np.flatnonzero(
        (actual == 0) & (predictions == 0)
    )

    fp_positions = np.flatnonzero(
        (actual == 0) & (predictions == 1)
    )

    fn_positions = np.flatnonzero(
        (actual == 1) & (predictions == 0)
    )

    print("\n=== CONFUSION MATRIX GROUPS ===")

    print("TP:", len(tp_positions))
    print("TN:", len(tn_positions))
    print("FP:", len(fp_positions))
    print("FN:", len(fn_positions))

    groups = {
        "General": sample_positions(
            np.arange(len(X_val)),
            500,
            rng,
        ),

        "TP": sample_positions(
            tp_positions,
            100,
            rng,
        ),

        "TN": sample_positions(
            tn_positions,
            100,
            rng,
        ),

        "FP": fp_positions,

        "FN": fn_positions,
    }

    summary = []

    for group_name, positions in groups.items():

        X_group = X_val.iloc[
            positions
        ].copy()

        y_group = y_val.iloc[
            positions
        ].copy()

        group_summary = create_heatmap(
            engine,
            X_group,
            y_group,
            group_name,
        )

        summary.append(group_summary)

    summary_df = pd.DataFrame(summary)

    summary_df.to_csv(
        RESULTS_DIR / "heatmap_summary.csv",
        index=False,
    )

    print("\n=== HEATMAP SUMMARY ===")

    print(
        summary_df.round(8)
        .to_string(index=False)
    )

    print("\n=== RESULTS SAVED ===")

    for path in sorted(
        RESULTS_DIR.iterdir()
    ):
        print(path.name)

    print(
        "\nTotal files:",
        len(list(RESULTS_DIR.iterdir())),
    )

    print(
        "\nOutput directory:",
        RESULTS_DIR,
    )

    print(
        "\nSUCCESS: SHAP heatmap analysis completed"
    )


if __name__ == "__main__":
    main()
