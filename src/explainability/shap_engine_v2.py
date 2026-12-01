import gc
import time

import numpy as np
import pandas as pd
import xgboost as xgb

from scipy.special import expit

from src.inference.predictor import FraudPredictor

from src.evaluation.compare_advanced_features import (
    prepare_dataset,
    chronological_split,
)


class ShapEngineV2:

    def __init__(self, predictor=None):

        self.predictor = (
            predictor
            if predictor is not None
            else FraudPredictor()
        )

        self.config = self.predictor.config
        self.features = self.predictor.features

        self.model = self.predictor.model
        self.booster = self.predictor.booster

        self.iteration_range = (
            0,
            self.predictor.best_iteration + 1,
        )

    def explain(self, data):

        # Prepare features using the prediction engine

        X = self.predictor.prepare_features(data)

        # Obtain model scores and adaptive decisions

        prediction_results = self.predictor.predict(X)

        dmatrix = xgb.DMatrix(
            X,
            enable_categorical=True,
        )

        # Calculate exact TreeSHAP contributions

        contributions = self.booster.predict(
            dmatrix,
            pred_contribs=True,
            approx_contribs=False,
            iteration_range=self.iteration_range,
        )

        # Separate feature contributions and base values

        shap_values = contributions[:, :-1]
        base_values = contributions[:, -1]

        # Calculate original raw margins

        raw_margins = self.booster.predict(
            dmatrix,
            output_margin=True,
            iteration_range=self.iteration_range,
        )

        # Reconstruct raw margins from SHAP values

        reconstructed_margins = (
            base_values.astype(np.float64)
            + shap_values.sum(
                axis=1,
                dtype=np.float64,
            )
        )

        # Convert reconstructed margins into scores

        reconstructed_scores = expit(
            reconstructed_margins
        )

        model_scores = prediction_results[
            "fraud_score"
        ].to_numpy()

        thresholds = prediction_results[
            "threshold"
        ].to_numpy()

        predictions = prediction_results[
            "prediction"
        ].to_numpy()

        return {
            "features": X,
            "shap_values": shap_values,
            "base_values": base_values,
            "raw_margins": raw_margins,
            "reconstructed_margins": reconstructed_margins,
            "model_scores": model_scores,
            "reconstructed_scores": reconstructed_scores,
            "thresholds": thresholds,
            "predictions": predictions,
            "prediction_results": prediction_results,
        }

    def verify(self, results):

        shap_values = results["shap_values"]
        base_values = results["base_values"]

        raw_margins = results["raw_margins"]
        reconstructed_margins = results[
            "reconstructed_margins"
        ]

        model_scores = results["model_scores"]
        reconstructed_scores = results[
            "reconstructed_scores"
        ]

        thresholds = results["thresholds"]
        predictions = results["predictions"]

        X = results["features"]

        expected_thresholds = (
            self.predictor.get_thresholds(
                X["amt"].to_numpy()
            )
        )

        margin_errors = np.abs(
            raw_margins - reconstructed_margins
        )

        score_errors = np.abs(
            model_scores - reconstructed_scores
        )

        checks = {
            "SHAP dimensions": (
                shap_values.shape
                == (len(X), len(self.features))
            ),

            "Finite SHAP values": (
                np.isfinite(shap_values).all()
                and np.isfinite(base_values).all()
                and np.isfinite(raw_margins).all()
            ),

            "Raw margin reconstruction": np.allclose(
                raw_margins,
                reconstructed_margins,
                atol=1e-4,
                rtol=0,
            ),

            "Risk score reconstruction": np.allclose(
                model_scores,
                reconstructed_scores,
                atol=1e-5,
                rtol=0,
            ),

            "Valid risk scores": (
                np.isfinite(model_scores).all()
                and np.isfinite(reconstructed_scores).all()
                and ((model_scores >= 0)
                     & (model_scores <= 1)).all()
            ),

            "Adaptive threshold assignment": (
                np.array_equal(
                    thresholds,
                    expected_thresholds,
                )
            ),

            "Prediction consistency": (
                np.array_equal(
                    predictions,
                    (model_scores >= thresholds).astype(int),
                )
            ),

            "Feature and index alignment": (
                X.columns.tolist() == self.features
                and X.index.equals(
                    results["prediction_results"].index
                )
            ),
        }

        print("\n=== SHAP VERIFICATION ===")

        print("SHAP shape:", shap_values.shape)

        print(
            "Maximum margin error:",
            f"{margin_errors.max():.10f}",
        )

        print(
            "Maximum score error:",
            f"{score_errors.max():.10f}",
        )

        for name, passed in checks.items():

            status = "PASS" if passed else "FAIL"

            print(f"[{status}] {name}")

        passed_count = sum(checks.values())

        print(
            f"\nPassed checks: "
            f"{passed_count}/{len(checks)}"
        )

        if not all(checks.values()):
            raise AssertionError(
                "SHAP verification failed"
            )

        print("All SHAP verification checks passed.")

        return checks

    def feature_contributions(self, results, position=0):

        if not 0 <= position < len(results["features"]):
            raise IndexError("Invalid transaction position")

        explanation = pd.DataFrame({
            "Feature": self.features,

            "Value": results["features"]
                .iloc[position]
                .tolist(),

            "SHAP": results["shap_values"][position],
        })

        explanation["Absolute_SHAP"] = (
            explanation["SHAP"].abs()
        )

        explanation["Direction"] = np.select(
            [
                explanation["SHAP"] > 0,
                explanation["SHAP"] < 0,
            ],
            [
                "Increases fraud score",
                "Decreases fraud score",
            ],
            default="Neutral",
        )

        return explanation.sort_values(
            "Absolute_SHAP",
            ascending=False,
        ).reset_index(drop=True)


def main():

    start_time = time.perf_counter()

    print("=" * 65)
    print("SHAP EXPLAINABILITY ENGINE")
    print("=" * 65)

    engine = ShapEngineV2()

    print("\nModel:", engine.config["model_name"])
    print("Features:", len(engine.features))
    print("Iteration range:", engine.iteration_range)

    print(
        "Global threshold:",
        engine.predictor.global_threshold,
    )

    print(
        "Small threshold:",
        engine.predictor.small_threshold,
    )

    # Prepare comparison validation dataset

    print("\nPreparing validation data...")

    data = prepare_dataset()

    train, inner, comparison = chronological_split(data)

    del data, train, inner
    gc.collect()

    # Select both fraud and legitimate transactions

    fraud_sample = comparison[
        comparison["is_fraud"] == 1
    ].sample(
        n=50,
        random_state=42,
    )

    legitimate_sample = comparison[
        comparison["is_fraud"] == 0
    ].sample(
        n=50,
        random_state=42,
    )

    sample = pd.concat(
        [fraud_sample, legitimate_sample]
    ).sample(
        frac=1,
        random_state=42,
    )

    del comparison
    gc.collect()

    print("\n=== EXPLANATION SAMPLE ===")

    print("Transactions:", len(sample))
    print("Fraud:", int(sample["is_fraud"].sum()))
    print(
        "Legitimate:",
        int((sample["is_fraud"] == 0).sum()),
    )

    # Calculate SHAP values

    print("\nCalculating SHAP values...")

    shap_start = time.perf_counter()

    results = engine.explain(sample)

    shap_seconds = time.perf_counter() - shap_start

    print(f"Explanation time: {shap_seconds:.3f} s")

    engine.verify(results)

    # Select a detected fraud example

    actual_labels = sample["is_fraud"].to_numpy()

    true_positive_positions = np.flatnonzero(
        (actual_labels == 1)
        & (results["predictions"] == 1)
    )

    position = (
        int(true_positive_positions[0])
        if len(true_positive_positions) > 0
        else 0
    )

    explanation = engine.feature_contributions(
        results,
        position,
    )

    prediction = results[
        "prediction_results"
    ].iloc[position]

    print("\n" + "=" * 65)
    print("TRANSACTION EXPLANATION")
    print("=" * 65)

    print(
        f"Amount: "
        f"${prediction['amount']:.2f}"
    )

    print(
        f"Fraud score: "
        f"{prediction['fraud_score']:.8f}"
    )

    print(
        f"Applied threshold: "
        f"{prediction['threshold']:.8f}"
    )

    print(
        "Threshold type:",
        prediction["threshold_type"],
    )

    print(
        "Decision:",
        prediction["decision"],
    )

    print(
        "Actual class:",
        int(actual_labels[position]),
    )

    print(
        f"Base value: "
        f"{results['base_values'][position]:.8f}"
    )

    print(
        f"Raw margin: "
        f"{results['raw_margins'][position]:.8f}"
    )

    print(
        f"Reconstructed margin: "
        f"{results['reconstructed_margins'][position]:.8f}"
    )

    print(
        f"Reconstructed score: "
        f"{results['reconstructed_scores'][position]:.8f}"
    )

    print("\nTOP 10 FEATURE CONTRIBUTIONS")

    print(
        explanation.head(10).to_string(
            index=False
        )
    )

    total_seconds = time.perf_counter() - start_time

    print(
        f"\nTotal execution time: "
        f"{total_seconds:.2f} s"
    )

    print("Independent test dataset: NOT USED")
    print("SHAP engine verification completed.")


if __name__ == "__main__":
    main()