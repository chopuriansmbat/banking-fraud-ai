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

RESULTS_DIR = ROOT / "results" / "shap_v2" / "local"

PREDICTIONS_PATH = (
    ROOT
    / "results"
    / "final_model_v2"
    / "validation_predictions.csv"
)

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42

CASE_TYPES = ["TP", "TN", "FP", "FN"]

CASE_NAMES = {
    "TP": "True Positive",
    "TN": "True Negative",
    "FP": "False Positive",
    "FN": "False Negative"
}


def main():

    start_time = time.perf_counter()

    print("=" * 65)
    print("LOCAL SHAP ANALYSIS")
    print("=" * 65)

    engine = ShapEngineV2()

    # Load previously verified predictions

    saved_predictions = pd.read_csv(
        PREDICTIONS_PATH,
        index_col="validation_index"
    )

    assert saved_predictions.index.is_unique

    print("\nSaved predictions:", len(saved_predictions))

    # Prepare validation dataset

    data = prepare_dataset()

    train, inner, comparison = chronological_split(data)

    del data, train, inner
    gc.collect()

    assert saved_predictions.index.equals(
        comparison.index
    )

    assert np.array_equal(
        saved_predictions["actual_label"].to_numpy(),
        comparison["is_fraud"].to_numpy()
    )

    print("[PASS] Validation alignment verified")

    # Select one transaction from each result group

    selected_indices = []

    print("\nSELECTED CASES")

    for case_type in CASE_TYPES:

        candidates = saved_predictions[
            saved_predictions["result"] == case_type
        ]

        if candidates.empty:
            raise ValueError(
                f"No transactions found for {case_type}"
            )

        selected_index = candidates.sample(
            n=1,
            random_state=RANDOM_STATE
        ).index[0]

        selected_indices.append(selected_index)

        print(
            f"{case_type}: "
            f"Selected index {selected_index} "
            f"from {len(candidates):,} transactions"
        )

    sample = comparison.loc[
        selected_indices
    ].copy()

    del comparison
    gc.collect()

    # Calculate local SHAP explanations

    results = engine.explain(sample)

    engine.verify(results)

    original = saved_predictions.loc[
        selected_indices
    ]

    assert np.allclose(
        results["model_scores"],
        original["fraud_score"].to_numpy(),
        atol=1e-7,
        rtol=0
    )

    assert np.array_equal(
        results["predictions"],
        original["prediction"].to_numpy()
    )

    assert np.array_equal(
        results["thresholds"],
        original["threshold"].to_numpy()
    )

    print("[PASS] Saved predictions reproduced")

    summary_rows = []

    # Generate individual explanations

    for position, case_type in enumerate(CASE_TYPES):

        prediction = results[
            "prediction_results"
        ].iloc[position]

        actual_label = int(
            sample["is_fraud"].iloc[position]
        )

        predicted_label = int(
            prediction["prediction"]
        )

        base_value = float(
            results["base_values"][position]
        )

        raw_margin = float(
            results["raw_margins"][position]
        )

        reconstructed_score = float(
            results["reconstructed_scores"][position]
        )

        contributions = engine.feature_contributions(
            results,
            position
        )

        contributions.to_csv(
            RESULTS_DIR / f"{case_type}_contributions.csv",
            index=False
        )

        print("\n" + "=" * 65)
        print(CASE_NAMES[case_type].upper())
        print("=" * 65)

        print(f"Amount: ${prediction['amount']:.2f}")

        print(
            f"Fraud score: "
            f"{prediction['fraud_score']:.8f}"
        )

        print(
            f"Threshold: "
            f"{prediction['threshold']:.8f}"
        )

        print(
            "Threshold type:",
            prediction["threshold_type"]
        )

        print("Actual label:", actual_label)
        print("Predicted label:", predicted_label)
        print("Decision:", prediction["decision"])

        print(f"Base value: {base_value:.8f}")
        print(f"Raw margin: {raw_margin:.8f}")

        print("\nTOP 10 CONTRIBUTIONS")

        print(
            contributions.head(10).to_string(
                index=False
            )
        )

        # Prepare display values for categorical
        # and numeric features

        display_values = []

        for value in results["features"].iloc[position]:

            if pd.isna(value):
                display_values.append("Missing")

            elif isinstance(value, (float, np.floating)):
                display_values.append(
                    f"{value:.4g}"
                )

            else:
                display_values.append(str(value))

        # Create waterfall explanation

        explanation = shap.Explanation(
            values=results["shap_values"][position],
            base_values=base_value,
            data=np.array(
                display_values,
                dtype=object
            ),
            feature_names=engine.features
        )

        shap.plots.waterfall(
            explanation,
            max_display=15,
            show=False
        )

        fig = plt.gcf()

        fig.set_size_inches(12, 9)

        fig.suptitle(
            f"{CASE_NAMES[case_type]} — "
            f"Score: {prediction['fraud_score']:.4f} | "
            f"Threshold: {prediction['threshold']:.4f}",
            fontsize=14,
            fontweight="bold",
            y=0.99
        )

        fig.tight_layout(
            rect=[0, 0, 1, 0.95]
        )

        fig.savefig(
            RESULTS_DIR / f"{case_type}_waterfall.png",
            dpi=300,
            bbox_inches="tight"
        )

        plt.close("all")

        summary_rows.append({
            "Case": case_type,
            "Validation_Index": selected_indices[position],
            "Amount": prediction["amount"],
            "Fraud_Score": prediction["fraud_score"],
            "Threshold": prediction["threshold"],
            "Threshold_Type": prediction["threshold_type"],
            "Actual_Label": actual_label,
            "Predicted_Label": predicted_label,
            "Decision": prediction["decision"],
            "Base_Value": base_value,
            "Raw_Margin": raw_margin,
            "Reconstructed_Score": reconstructed_score
        })

        print(f"[PASS] {case_type} explanation saved")

    # Save case summary

    summary = pd.DataFrame(summary_rows)

    summary.to_csv(
        RESULTS_DIR / "local_cases_summary.csv",
        index=False
    )

    # Save selected model features

    results["features"].to_csv(
        RESULTS_DIR / "local_case_features.csv",
        index_label="validation_index"
    )

    # Final verification

    expected_labels = {
        "TP": (1, 1),
        "TN": (0, 0),
        "FP": (0, 1),
        "FN": (1, 0)
    }

    checks = {
        "Four unique cases": (
            len(summary) == 4
            and summary["Validation_Index"].is_unique
        ),

        "Correct case classifications": all(
            (
                row.Actual_Label,
                row.Predicted_Label
            ) == expected_labels[row.Case]

            for row in summary.itertuples()
        ),

        "Waterfall plots saved": all(
            (
                RESULTS_DIR
                / f"{case_type}_waterfall.png"
            ).is_file()

            for case_type in CASE_TYPES
        ),

        "Contribution files saved": all(
            (
                RESULTS_DIR
                / f"{case_type}_contributions.csv"
            ).is_file()

            for case_type in CASE_TYPES
        ),

        "Score reconstruction": np.allclose(
            summary["Fraud_Score"],
            summary["Reconstructed_Score"],
            atol=1e-5,
            rtol=0
        )
    }

    print("\nFINAL CHECKS")

    for name, passed in checks.items():

        print(
            f"[{'PASS' if passed else 'FAIL'}] "
            f"{name}"
        )

    assert all(checks.values()), (
        "Local SHAP verification failed"
    )

    print("\n" + "=" * 65)
    print("LOCAL CASES SUMMARY")
    print("=" * 65)

    print(
        summary[
            [
                "Case",
                "Amount",
                "Fraud_Score",
                "Threshold",
                "Actual_Label",
                "Predicted_Label"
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
    print("Local SHAP analysis completed successfully.")


if __name__ == "__main__":
    main()