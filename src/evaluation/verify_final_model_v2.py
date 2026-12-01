import gc
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.inference.predictor import FraudPredictor

from src.evaluation.compare_advanced_features import (
    prepare_dataset,
    chronological_split
)

from src.evaluation.compare_sample_weights import (
    evaluate_strategy
)


ROOT = Path(__file__).resolve().parents[2]

RESULTS_DIR = ROOT / "results" / "final_model_v2"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def main():

    start_time = time.perf_counter()

    print("=" * 70)
    print("FINAL MODEL VERIFICATION")
    print("=" * 70)

    # 1. Load final model

    predictor = FraudPredictor()

    print("\nModel:", predictor.config["model_name"])
    print("Features:", len(predictor.features))

    # 2. Prepare validation data

    print("\nPreparing dataset...")

    data = prepare_dataset()

    train, inner, comparison = chronological_split(data)

    del data
    gc.collect()

    print(f"Training rows: {len(train):,}")
    print(f"Inner validation rows: {len(inner):,}")
    print(f"Comparison validation rows: {len(comparison):,}")

    assert len(comparison) == 259335
    assert int(comparison["is_fraud"].sum()) == 1538

    print("[PASS] Validation dataset verified")

    # 3. Verify training category levels

    for feature in predictor.categorical_features:

        actual = (
            train[feature]
            .astype("category")
            .cat.categories
            .tolist()
        )

        expected = predictor.category_levels[feature]

        assert actual == expected, (
            f"Category mismatch: {feature}"
        )

    print("[PASS] Training category levels verified")

    del train, inner
    gc.collect()

    # 4. Generate predictions

    print("\nGenerating predictions...")

    inference_start = time.perf_counter()

    predictions = predictor.predict(comparison)

    inference_seconds = (
        time.perf_counter() - inference_start
    )

    scores = predictions["fraud_score"].to_numpy()

    labels = predictions["prediction"].to_numpy()

    thresholds = predictions["threshold"].to_numpy()

    print(f"Predictions: {len(predictions):,}")
    print(f"Inference time: {inference_seconds:.3f} seconds")

    # 5. Validate prediction output

    assert len(predictions) == len(comparison)

    print("[PASS] Prediction count")

    assert predictions.index.equals(comparison.index)

    print("[PASS] Prediction index alignment")

    assert np.isfinite(scores).all()

    print("[PASS] Finite prediction scores")

    assert ((scores >= 0) & (scores <= 1)).all()

    print("[PASS] Prediction score range")

    expected_thresholds = np.where(
        comparison["amt"].to_numpy() <= 250,
        predictor.small_threshold,
        predictor.global_threshold
    )

    assert np.array_equal(
        thresholds,
        expected_thresholds
    )

    print("[PASS] Adaptive threshold assignment")

    assert np.array_equal(
        labels,
        (scores >= expected_thresholds).astype(int)
    )

    print("[PASS] Prediction decision consistency")

    # 6. Verify threshold boundaries

    boundary_amounts = [
        0,
        100,
        249.99,
        250,
        250.01,
        500
    ]

    boundary_thresholds = predictor.get_thresholds(
        boundary_amounts
    )

    expected_boundaries = np.array(
        [predictor.small_threshold] * 4
        + [predictor.global_threshold] * 2
    )

    assert np.array_equal(
        boundary_thresholds,
        expected_boundaries
    )

    print("[PASS] Threshold boundary conditions")

    # 7. Recalculate validation metrics

    metrics = evaluate_strategy(
        1,
        "Adaptive",
        comparison,
        scores,
        predictor.global_threshold,
        predictor.small_threshold
    )

    expected_metrics = predictor.config[
        "validation_metrics"
    ]

    metric_mapping = {
        "pr_auc": "PR_AUC",
        "roc_auc": "ROC_AUC",
        "precision": "Precision",
        "recall": "Recall",
        "f1": "F1",
        "fpr": "FPR",
        "small_amount_recall": "Small_Amount_Recall",
        "tiny_amount_recall": "Tiny_Amount_Recall",
        "large_amount_recall": "Large_Amount_Recall",
        "amount_recall": "Amount_Recall",
        "missed_fraud_amount": "Missed_Fraud_Amount",
        "tp": "TP",
        "tn": "TN",
        "fp": "FP",
        "fn": "FN",
        "alerts": "Alerts"
    }

    verification_rows = []

    print("\n" + "=" * 70)
    print("METRIC REPRODUCIBILITY")
    print("=" * 70)

    for config_name, metric_name in metric_mapping.items():

        expected = expected_metrics[config_name]

        actual = metrics[metric_name]

        if config_name in [
            "tp", "tn", "fp", "fn", "alerts"
        ]:

            passed = actual == expected

        else:

            passed = np.isclose(
                actual,
                expected,
                atol=1e-8,
                rtol=0
            )

        verification_rows.append({
            "Metric": metric_name,
            "Expected": expected,
            "Actual": actual,
            "Difference": actual - expected,
            "Status": "PASS" if passed else "FAIL"
        })

        print(
            f"[{'PASS' if passed else 'FAIL'}] "
            f"{metric_name:25s} "
            f"Expected: {expected:.8f} "
            f"Actual: {actual:.8f}"
        )

    verification = pd.DataFrame(
        verification_rows
    )

    verification.to_csv(
        RESULTS_DIR / "metric_verification.csv",
        index=False
    )

    assert (
        verification["Status"] == "PASS"
    ).all(), "Validation metrics mismatch"

    # 8. Verify confusion matrix totals

    assert (
        metrics["TP"]
        + metrics["TN"]
        + metrics["FP"]
        + metrics["FN"]
    ) == len(comparison)

    assert (
        metrics["TP"] + metrics["FN"]
    ) == int(comparison["is_fraud"].sum())

    print("\n[PASS] Confusion matrix totals")

    # 9. Save validation predictions

    output = predictions.copy()

    output["actual_label"] = (
        comparison["is_fraud"].to_numpy()
    )

    output["result"] = np.select(
        [
            (output["actual_label"] == 1)
            & (output["prediction"] == 1),

            (output["actual_label"] == 0)
            & (output["prediction"] == 0),

            (output["actual_label"] == 0)
            & (output["prediction"] == 1),

            (output["actual_label"] == 1)
            & (output["prediction"] == 0)
        ],
        ["TP", "TN", "FP", "FN"],
        default="Unknown"
    )

    output.to_csv(
        RESULTS_DIR / "validation_predictions.csv",
        index=True,
        index_label="validation_index"
    )

    pd.DataFrame([metrics]).to_csv(
        RESULTS_DIR / "validation_metrics.csv",
        index=False
    )

    # 10. Print final summary

    total_seconds = (
        time.perf_counter() - start_time
    )

    print("\n" + "=" * 70)
    print("VERIFICATION SUMMARY")
    print("=" * 70)

    print(f"Transactions: {len(comparison):,}")

    print(
        f"Metrics reproduced: "
        f"{len(verification)}/{len(metric_mapping)}"
    )

    print(f"PR-AUC: {metrics['PR_AUC']:.6f}")
    print(f"Precision: {metrics['Precision']:.6f}")
    print(f"Recall: {metrics['Recall']:.6f}")
    print(f"F1: {metrics['F1']:.6f}")

    print(
        f"Small amount recall: "
        f"{metrics['Small_Amount_Recall']:.6f}"
    )

    print(f"True positives: {metrics['TP']:,}")
    print(f"True negatives: {metrics['TN']:,}")
    print(f"False positives: {metrics['FP']:,}")
    print(f"False negatives: {metrics['FN']:,}")

    print(f"Inference time: {inference_seconds:.3f} s")

    print(
        f"Throughput: "
        f"{len(comparison) / inference_seconds:,.2f} "
        "transactions/second"
    )

    print(f"Total execution time: {total_seconds:.2f} s")

    print("\nSaved files:")

    for path in sorted(RESULTS_DIR.glob("*.csv")):
        print(path.name)

    print("\nIndependent test dataset: NOT USED")
    print("All verification checks passed.")


if __name__ == "__main__":
    main()