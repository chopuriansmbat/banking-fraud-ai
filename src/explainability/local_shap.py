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
    PROJECT_ROOT / "results" / "shap" / "local"
)

RANDOM_STATE = 42


def select_cases(X_val, y_val, predictions):

    rng = np.random.default_rng(RANDOM_STATE)

    actual = y_val.to_numpy()

    masks = {
        "TP": (actual == 1) & (predictions == 1),
        "TN": (actual == 0) & (predictions == 0),
        "FP": (actual == 0) & (predictions == 1),
        "FN": (actual == 1) & (predictions == 0),
    }

    selected_cases = {}

    print("\n=== CONFUSION MATRIX GROUPS ===")

    for case_name, mask in masks.items():

        positions = np.flatnonzero(mask)

        print(
            f"{case_name}: {len(positions)} transactions"
        )

        if len(positions) == 0:
            raise ValueError(
                f"No transactions found for {case_name}"
            )

        selected_position = int(
            rng.choice(positions)
        )

        selected_cases[case_name] = (
            selected_position
        )

    return selected_cases


def explain_case(
    engine,
    X_case,
    actual_class,
    case_name,
):

    results = engine.explain(X_case)

    shap_values = results["shap_values"][0]

    base_value = float(
        results["base_values"][0]
    )

    raw_margin = float(
        results["raw_margins"][0]
    )

    risk_score = float(
        results["model_scores"][0]
    )

    predicted_class = int(
        results["predictions"][0]
    )

    feature_values = (
        results["features"].iloc[0].tolist()
    )

    # Preserve readable categorical values
    display_values = [
        round(float(value), 4)
        if isinstance(
            value,
            (int, float, np.number),
        )
        else str(value)
        for value in feature_values
    ]

    print(f"\n=== {case_name} EXPLANATION ===")

    print("Actual class:", actual_class)
    print("Predicted class:", predicted_class)
    print("Risk score:", f"{risk_score:.8f}")
    print("Threshold:", engine.threshold)
    print("Base value:", f"{base_value:.6f}")
    print("Raw margin:", f"{raw_margin:.6f}")

    engine.verify(results)

    # Feature contribution table
    explanation_table = pd.DataFrame({
        "Feature": engine.features,
        "Value": feature_values,
        "SHAP": shap_values,
    })

    explanation_table["Absolute_SHAP"] = (
        explanation_table["SHAP"].abs()
    )

    explanation_table = (
        explanation_table.sort_values(
            "Absolute_SHAP",
            ascending=False,
        )
    )

    print(
        explanation_table.to_string(
            index=False
        )
    )

    explanation_table.to_csv(
        RESULTS_DIR / f"{case_name}_explanation.csv",
        index=False,
    )

    # Create SHAP Explanation object
    explanation = shap.Explanation(
        values=shap_values,
        base_values=base_value,
        data=np.array(
            display_values,
            dtype=object,
        ),
        feature_names=engine.features,
    )

    # Waterfall Plot
    shap.plots.waterfall(
        explanation,
        max_display=17,
        show=False,
    )

    fig = plt.gcf()

    fig.set_size_inches(12, 10)

    fig.suptitle(
        f"{case_name} - SHAP Waterfall Plot\n"
        f"Risk Score: {risk_score:.4%} | "
        f"Threshold: {engine.threshold:.4%}",
        fontsize=14,
        y=1.02,
    )

    fig.savefig(
        RESULTS_DIR / f"{case_name}_waterfall.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close("all")

    # Force Plot - static PNG
    shap.force_plot(
        base_value,
        shap_values,
        features=display_values,
        feature_names=engine.features,
        matplotlib=True,
        show=False,
        figsize=(20, 4),
        text_rotation=20,
        contribution_threshold=0.05,
    )

    plt.savefig(
        RESULTS_DIR / f"{case_name}_force.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close("all")

    # Interactive Force Plot - HTML
    force_plot = shap.force_plot(
        base_value,
        shap_values,
        features=display_values,
        feature_names=engine.features,
    )

    shap.save_html(
        str(
            RESULTS_DIR
            / f"{case_name}_force.html"
        ),
        force_plot,
    )

    return {
        "Case": case_name,
        "Validation_Index": X_case.index[0],
        "Actual_Class": actual_class,
        "Predicted_Class": predicted_class,
        "Risk_Score": risk_score,
        "Threshold": engine.threshold,
        "Base_Value": base_value,
        "Raw_Margin": raw_margin,
        "SHAP_Sum": float(
            shap_values.sum(dtype=np.float64)
        ),
    }


def main():

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("=== LOCAL SHAP ANALYSIS ===")

    engine = ShapEngine()

    train_df, val_df = prepare_data()

    X_train, X_val, y_train, y_val = (
        select_features(
            train_df,
            val_df,
        )
    )

    print("\nPredicting validation transactions...")

    X_val = engine.prepare_features(X_val)

    risk_scores = engine.model.predict_proba(
        X_val,
        iteration_range=engine.iteration_range,
    )[:, 1]

    predictions = (
        risk_scores >= engine.threshold
    ).astype(int)

    selected_cases = select_cases(
        X_val,
        y_val,
        predictions,
    )

    summary = []

    for case_name, position in selected_cases.items():

        X_case = X_val.iloc[
            [position]
        ].copy()

        actual_class = int(
            y_val.iloc[position]
        )

        case_result = explain_case(
            engine,
            X_case,
            actual_class,
            case_name,
        )

        summary.append(case_result)

    summary_df = pd.DataFrame(summary)

    summary_df.to_csv(
        RESULTS_DIR / "local_shap_summary.csv",
        index=False,
    )

    print("\n=== LOCAL SHAP SUMMARY ===")

    print(
        summary_df.round(8).to_string(
            index=False
        )
    )

    print("\n=== RESULTS SAVED ===")

    for path in sorted(RESULTS_DIR.iterdir()):

        print(path.name)

    print("\nOutput directory:", RESULTS_DIR)

    print(
        "\nSUCCESS: Local SHAP analysis completed"
    )


if __name__ == "__main__":
    main()
