import json
from pathlib import Path

import numpy as np
import pandas as pd
from xgboost import XGBClassifier


ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = ROOT / "models" / "final_xgboost_v2.json"
CONFIG_PATH = ROOT / "models" / "model_config_v2.json"


class FraudPredictor:

    def __init__(
        self,
        model_path=MODEL_PATH,
        config_path=CONFIG_PATH
    ):

        with open(config_path, encoding="utf-8") as f:
            self.config = json.load(f)

        self.features = self.config["features"]

        self.categorical_features = (
            self.config["categorical_features"]
        )

        self.category_levels = (
            self.config["category_levels"]
        )

        self.global_threshold = float(
            self.config["global_threshold"]
        )

        self.small_threshold = float(
            self.config["small_threshold"]
        )

        self.small_amount_limit = float(
            self.config["small_amount_limit"]
        )

        self.best_iteration = int(
            self.config["best_iteration"]
        )

        self.model = XGBClassifier(
            enable_categorical=True
        )

        self.model.load_model(str(model_path))

        self.booster = self.model.get_booster()

        self.validate_model()

    def validate_model(self):

        if self.booster.feature_names != self.features:
            raise ValueError("Model feature mismatch")

        if self.booster.num_features() != len(self.features):
            raise ValueError("Incorrect feature count")

        if self.model.best_iteration != self.best_iteration:
            raise ValueError("Best iteration mismatch")

        if not (
            0 < self.small_threshold
            <= self.global_threshold < 1
        ):
            raise ValueError("Invalid thresholds")

    def prepare_features(self, data):

        if not isinstance(data, pd.DataFrame):
            raise TypeError("Input must be a DataFrame")

        if data.empty:
            raise ValueError("Input data is empty")

        if not data.columns.is_unique:
            raise ValueError("Duplicate input columns")

        missing = [
            feature
            for feature in self.features
            if feature not in data.columns
        ]

        if missing:
            raise ValueError(
                f"Missing required features: {missing}"
            )

        X = data[self.features].copy()

        for feature in self.categorical_features:

            allowed = self.category_levels[feature]

            unknown = (
                X[feature].notna()
                & ~X[feature].isin(allowed)
            )

            if unknown.any():

                values = (
                    X.loc[unknown, feature]
                    .unique()
                    .tolist()
                )

                raise ValueError(
                    f"Unknown categories in {feature}: {values}"
                )

            X[feature] = pd.Categorical(
                X[feature],
                categories=allowed
            )

        numeric_features = [
            feature
            for feature in self.features
            if feature not in self.categorical_features
        ]

        for feature in numeric_features:

            X[feature] = pd.to_numeric(
                X[feature],
                errors="raise"
            )

            values = X[feature].to_numpy(
                dtype=float,
                na_value=np.nan
            )

            if np.isinf(values).any():
                raise ValueError(
                    f"Infinite values in {feature}"
                )

        amounts = X["amt"].to_numpy(dtype=float)

        if not np.isfinite(amounts).all():
            raise ValueError("Invalid transaction amount")

        if (amounts < 0).any():
            raise ValueError("Negative transaction amount")

        return X

    def get_thresholds(self, amounts):

        amounts = np.asarray(amounts, dtype=float)

        if not np.isfinite(amounts).all():
            raise ValueError("Invalid transaction amounts")

        if (amounts < 0).any():
            raise ValueError("Negative transaction amounts")

        return np.where(
            amounts <= self.small_amount_limit,
            self.small_threshold,
            self.global_threshold
        )

    def predict(self, data):

        X = self.prepare_features(data)

        scores = self.model.predict_proba(
            X,
            iteration_range=(
                0,
                self.best_iteration + 1
            )
        )[:, 1]

        if not np.isfinite(scores).all():
            raise ValueError("Invalid prediction scores")

        if ((scores < 0) | (scores > 1)).any():
            raise ValueError("Scores outside valid range")

        amounts = X["amt"].to_numpy(dtype=float)

        thresholds = self.get_thresholds(amounts)

        predictions = (
            scores >= thresholds
        ).astype(int)

        results = pd.DataFrame(
            {
                "amount": amounts,
                "fraud_score": scores,
                "threshold": thresholds,
                "threshold_type": np.where(
                    amounts <= self.small_amount_limit,
                    "Small",
                    "Global"
                ),
                "prediction": predictions,
                "decision": np.where(
                    predictions == 1,
                    "Flagged for investigation",
                    "Not flagged"
                ),
                "score_margin": scores - thresholds
            },
            index=data.index
        )

        return results