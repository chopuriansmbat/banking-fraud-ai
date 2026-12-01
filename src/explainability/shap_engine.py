import json
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

from scipy.special import expit

from src.preprocessing.prepare_model_data import (
    prepare_data,
    select_features,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = PROJECT_ROOT / "models"


class ShapEngine:

    def __init__(self):

        # Load model configuration
        config_path = MODELS_DIR / "model_config.json"

        with open(config_path, "r", encoding="utf-8") as file:
            self.config = json.load(file)

        # Model parameters
        self.features = self.config["features"]
        self.threshold = self.config["threshold"]

        self.categorical_features = (
            self.config["categorical_features"]
        )

        self.category_levels = (
            self.config["category_levels"]
        )

        self.best_iteration = self.config["best_iteration"]

        self.iteration_range = (
            0,
            self.best_iteration + 1,
        )

        # Load trained model
        model_path = MODELS_DIR / self.config["model_file"]

        self.model = xgb.XGBClassifier()
        self.model.load_model(str(model_path))

        self.booster = self.model.get_booster()

        # Verify model configuration
        if self.model.best_iteration != self.best_iteration:
            raise ValueError("Best iteration mismatch")

        if self.booster.feature_names != self.features:
            raise ValueError("Model feature names mismatch")

    def prepare_features(self, X):

        # Check required features
        missing_features = [
            feature
            for feature in self.features
            if feature not in X.columns
        ]

        if missing_features:
            raise ValueError(
                f"Missing features: {missing_features}"
            )

        # Preserve the original feature order
        X = X[self.features].copy()

        # Restore categorical feature definitions
        for feature in self.categorical_features:

            levels = self.category_levels[feature]

            unknown = (
                X[feature].notna()
                & ~X[feature].isin(levels)
            )

            if unknown.any():
                raise ValueError(
                    f"Unknown categories in {feature}"
                )

            X[feature] = pd.Categorical(
                X[feature],
                categories=levels,
            )

        return X

    def explain(self, X):

        X = self.prepare_features(X)

        dmatrix = xgb.DMatrix(
            X,
            enable_categorical=True,
        )

        # Calculate native TreeSHAP contributions
        contributions = self.booster.predict(
            dmatrix,
            pred_contribs=True,
            approx_contribs=False,
            iteration_range=self.iteration_range,
        )

        # Separate SHAP values and base values
        shap_values = contributions[:, :-1]
        base_values = contributions[:, -1]

        # Get raw model predictions
        raw_margins = self.booster.predict(
            dmatrix,
            output_margin=True,
            iteration_range=self.iteration_range,
        )

        # Reconstruct raw predictions from SHAP
        reconstructed_margins = (
            base_values.astype(np.float64)
            + shap_values.sum(
                axis=1,
                dtype=np.float64,
            )
        )

        # Convert log-odds into risk scores
        reconstructed_scores = expit(
            reconstructed_margins
        )

        # Original model risk scores
        model_scores = self.model.predict_proba(
            X,
            iteration_range=self.iteration_range,
        )[:, 1]

        # Classification using the saved threshold
        predictions = (
            model_scores >= self.threshold
        ).astype(int)

        return {
            "features": X,
            "shap_values": shap_values,
            "base_values": base_values,
            "raw_margins": raw_margins,
            "reconstructed_margins": reconstructed_margins,
            "model_scores": model_scores,
            "reconstructed_scores": reconstructed_scores,
            "predictions": predictions,
        }

    def verify(self, results):

        margin_errors = np.abs(
            results["raw_margins"]
            - results["reconstructed_margins"]
        )

        score_errors = np.abs(
            results["model_scores"]
            - results["reconstructed_scores"]
        )

        margin_check = np.allclose(
            results["raw_margins"],
            results["reconstructed_margins"],
            atol=1e-4,
            rtol=0,
        )

        score_check = np.allclose(
            results["model_scores"],
            results["reconstructed_scores"],
            atol=1e-5,
            rtol=0,
        )

        shape_check = (
            results["shap_values"].shape
            == (
                len(results["features"]),
                len(self.features),
            )
        )

        finite_check = (
            np.isfinite(results["shap_values"]).all()
            and np.isfinite(results["base_values"]).all()
        )

        print("\n=== SHAP VERIFICATION ===")

        print(
            "SHAP shape:",
            results["shap_values"].shape,
        )

        print(
            "Maximum margin error:",
            f"{margin_errors.max():.10f}",
        )

        print(
            "Maximum score error:",
            f"{score_errors.max():.10f}",
        )

        checks = {
            "SHAP dimensions": shape_check,
            "Finite SHAP values": finite_check,
            "Raw margin reconstruction": margin_check,
            "Risk score reconstruction": score_check,
        }

        for name, passed in checks.items():

            status = "PASS" if passed else "FAIL"

            print(f"{status}: {name}")

        passed_count = sum(checks.values())

        print(
            f"\nPassed checks: "
            f"{passed_count}/{len(checks)}"
        )

        if not all(checks.values()):
            raise AssertionError(
                "SHAP verification failed"
            )

        print("SUCCESS: SHAP explanations verified")


def main():

    print("=== SHAP ENGINE ===")

    engine = ShapEngine()

    print("Model:", engine.config["model_name"])
    print("Features:", len(engine.features))
    print("Threshold:", engine.threshold)
    print("Best iteration:", engine.best_iteration)
    print("Iteration range:", engine.iteration_range)

    # Prepare validation dataset
    train_df, val_df = prepare_data()

    X_train, X_val, y_train, y_val = select_features(
        train_df,
        val_df,
    )

    # Random validation sample
    X_sample = X_val.sample(
        n=100,
        random_state=42,
    )

    print("\n=== CALCULATING SHAP VALUES ===")
    print("Sample size:", len(X_sample))

    results = engine.explain(X_sample)

    engine.verify(results)

    # Explain one transaction
    index = 0

    explanation = pd.DataFrame({
        "Feature": engine.features,
        "Value": results["features"].iloc[index].tolist(),
        "SHAP": results["shap_values"][index],
    })

    explanation["Absolute_SHAP"] = (
        explanation["SHAP"].abs()
    )

    explanation = explanation.sort_values(
        "Absolute_SHAP",
        ascending=False,
    )

    print("\n=== FIRST TRANSACTION EXPLANATION ===")

    print(
        "Base value:",
        f"{results['base_values'][index]:.6f}",
    )

    print(
        "Raw margin:",
        f"{results['raw_margins'][index]:.6f}",
    )

    print(
        "Risk score:",
        f"{results['model_scores'][index]:.8f}",
    )

    print(
        "Reconstructed score:",
        f"{results['reconstructed_scores'][index]:.8f}",
    )

    print(
        "Actual class:",
        int(y_val.loc[X_sample.index[index]]),
    )

    print(
        "Predicted class:",
        results["predictions"][index],
    )

    print(
        "\n",
        explanation.to_string(index=False),
    )


if __name__ == "__main__":
    main()
