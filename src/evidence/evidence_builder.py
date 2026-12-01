
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from src.explainability.shap_engine_v2 import ShapEngineV2


FEATURE_DESCRIPTIONS = {
    "amt": "Current transaction amount",
    "city_pop": "Customer city population",
    "hour": "Transaction hour",
    "day_of_week": "Day of the week (Monday = 0)",
    "month": "Transaction month",
    "is_weekend": "Weekend indicator",
    "age": "Customer age",
    "distance_km": "Customer-to-merchant distance",
    "previous_tx_count": "Number of previous transactions",
    "previous_avg_amt": "Average previous transaction amount",
    "amount_ratio": "Amount relative to historical average",
    "minutes_since_last_tx": "Minutes since previous transaction",
    "tx_count_last_1h": "Previous transactions within one hour",
    "tx_count_last_24h": "Previous transactions within 24 hours",
    "amount_sum_last_24h": "Previous spending within 24 hours",
    "category": "Transaction category",
    "gender": "Customer gender",
    "previous_std_amt": "Historical amount standard deviation",
    "amount_zscore": "Amount deviation from historical average",
    "previous_max_amt": "Maximum previous transaction amount",
    "amount_to_max_ratio": "Amount relative to historical maximum",
    "previous_category_count": "Previous transactions in this category",
    "category_frequency": "Historical category frequency",
    "category_avg_amt": "Historical average amount in this category",
    "category_amount_ratio": "Amount relative to category average",
    "previous_merchant_count": "Previous transactions with this merchant",
    "merchant_frequency": "Historical merchant frequency",
    "is_new_merchant": "No previous transactions with this merchant",
    "amount_sum_last_1h": "Previous spending within one hour",
    "amount_sum_last_7d": "Previous spending within seven days",
    "tx_count_last_7d": "Previous transactions within seven days",
    "hour_frequency": "Historical frequency of this transaction hour",
}


FEATURE_UNITS = {
    "amt": "USD",
    "previous_avg_amt": "USD",
    "previous_std_amt": "USD",
    "previous_max_amt": "USD",
    "category_avg_amt": "USD",
    "amount_sum_last_1h": "USD",
    "amount_sum_last_24h": "USD",
    "amount_sum_last_7d": "USD",
    "distance_km": "km",
    "minutes_since_last_tx": "minutes",
    "age": "years",
    "hour": "hour",
    "amount_ratio": "ratio",
    "amount_to_max_ratio": "ratio",
    "category_amount_ratio": "ratio",
    "category_frequency": "fraction",
    "merchant_frequency": "fraction",
    "hour_frequency": "fraction",
    "amount_zscore": "standard deviations",
}


BEHAVIORAL_FEATURES = [
    "previous_tx_count",
    "previous_avg_amt",
    "previous_std_amt",
    "previous_max_amt",
    "amount_ratio",
    "amount_zscore",
    "amount_to_max_ratio",
    "minutes_since_last_tx",
    "tx_count_last_1h",
    "tx_count_last_24h",
    "tx_count_last_7d",
    "amount_sum_last_1h",
    "amount_sum_last_24h",
    "amount_sum_last_7d",
    "previous_category_count",
    "category_frequency",
    "category_avg_amt",
    "category_amount_ratio",
    "previous_merchant_count",
    "merchant_frequency",
    "is_new_merchant",
    "hour_frequency",
]


SENSITIVE_FEATURES = {"age", "gender"}


def json_value(value):
    """Convert scalar values into valid JSON-compatible values."""

    if isinstance(value, np.generic):
        value = value.item()

    if pd.isna(value):
        return None

    if isinstance(value, float):
        if not math.isfinite(value):
            return None

    if isinstance(value, pd.Timestamp):
        return value.isoformat()

    return value


class EvidenceBuilder:

    def __init__(self, shap_engine=None):

        self.engine = (
            shap_engine
            if shap_engine is not None
            else ShapEngineV2()
        )

        self.predictor = self.engine.predictor

    def build(self, data, case_id="CASE-001", top_k=5):
        """Build structured evidence for one transaction."""

        if not isinstance(data, pd.DataFrame):
            raise TypeError("Input must be a pandas DataFrame")

        if len(data) != 1:
            raise ValueError("Exactly one transaction is required")

        if not isinstance(top_k, int) or top_k < 1:
            raise ValueError("top_k must be a positive integer")

        results = self.engine.explain(data)

        self.engine.verify(results)

        features = results["features"].iloc[0]

        prediction = results["prediction_results"].iloc[0]

        contributions = self.engine.feature_contributions(
            results,
            position=0
        )

        all_indicators = []

        for _, row in contributions.iterrows():

            feature = str(row["Feature"])

            shap_value = float(row["SHAP"])

            indicator = {
                "feature": feature,
                "description": FEATURE_DESCRIPTIONS.get(
                    feature,
                    feature
                ),
                "value": json_value(row["Value"]),
                "unit": FEATURE_UNITS.get(feature),
                "shap_value": shap_value,
                "direction": (
                    "increases_model_score"
                    if shap_value > 0
                    else "decreases_model_score"
                    if shap_value < 0
                    else "neutral"
                ),
                "sensitive_feature": (
                    feature in SENSITIVE_FEATURES
                )
            }

            all_indicators.append(indicator)

        # Demographic attributes are not standalone fraud evidence.

        eligible_indicators = [
            item
            for item in all_indicators
            if not item["sensitive_feature"]
        ]

        positive_indicators = sorted(
            [
                item
                for item in eligible_indicators
                if item["shap_value"] > 0
            ],
            key=lambda item: item["shap_value"],
            reverse=True
        )[:top_k]

        negative_indicators = sorted(
            [
                item
                for item in eligible_indicators
                if item["shap_value"] < 0
            ],
            key=lambda item: item["shap_value"]
        )[:top_k]

        behavioral_context = {
            feature: json_value(features[feature])
            for feature in BEHAVIORAL_FEATURES
        }

        fraud_score = float(prediction["fraud_score"])

        threshold = float(prediction["threshold"])

        flagged = bool(prediction["prediction"])

        base_value = float(results["base_values"][0])

        raw_margin = float(results["raw_margins"][0])

        reconstructed_margin = float(
            results["reconstructed_margins"][0]
        )

        reconstructed_score = float(
            results["reconstructed_scores"][0]
        )

        missing_features = [
            feature
            for feature in self.predictor.features
            if pd.isna(features[feature])
        ]

        evidence = {
            "schema_version": "1.0",

            "case_id": str(case_id),

            "transaction": {
                "amount": json_value(features["amt"]),
                "currency": "USD",
                "category": json_value(features["category"]),
                "hour": json_value(features["hour"]),
                "day_of_week": json_value(
                    features["day_of_week"]
                ),
                "month": json_value(features["month"]),
                "is_weekend": bool(features["is_weekend"]),
                "distance_km": json_value(
                    features["distance_km"]
                )
            },

            "model_prediction": {
                "model_name": self.predictor.config[
                    "model_name"
                ],
                "fraud_score": fraud_score,
                "threshold": threshold,
                "threshold_type": str(
                    prediction["threshold_type"]
                ),
                "score_margin": fraud_score - threshold,
                "prediction": int(flagged),
                "decision": str(prediction["decision"]),
                "score_calibrated": False
            },

            "behavioral_context": behavioral_context,

            "risk_indicators": positive_indicators,

            "score_reducing_indicators": negative_indicators,

            "explanation": {
                "method": "TreeSHAP",
                "contribution_scale": "raw_log_odds",
                "feature_count": len(
                    self.predictor.features
                ),
                "base_value": base_value,
                "raw_margin": raw_margin,
                "reconstructed_margin": reconstructed_margin,
                "reconstructed_score": reconstructed_score,
                "margin_reconstruction_error": abs(
                    raw_margin - reconstructed_margin
                ),
                "score_reconstruction_error": abs(
                    fraud_score - reconstructed_score
                ),
                "missing_features": missing_features
            },

            "investigation_required": flagged,

            "limitations": [
                "The fraud score is not a calibrated probability.",
                "A flagged transaction is not confirmed fraud.",
                "An unflagged transaction is not guaranteed legitimate.",
                "SHAP contributions explain model behavior, not causality.",
                "Score-reducing indicators do not establish legitimacy.",
                "Missing historical values do not imply zero activity.",
                "Demographic attributes must not be used as standalone fraud evidence.",
                "Human verification is required before adverse action."
            ],

            "data_source": {
                "type": "synthetic_card_payment_dataset",
                "historical_context": "strictly_prior_transactions"
            }
        }

        self.validate(evidence)

        return evidence

    def validate(self, evidence):
        """Validate evidence consistency and JSON compatibility."""

        prediction = evidence["model_prediction"]

        explanation = evidence["explanation"]

        score = prediction["fraud_score"]

        threshold = prediction["threshold"]

        expected_prediction = int(score >= threshold)

        expected_threshold = float(
            self.predictor.get_thresholds(
                [evidence["transaction"]["amount"]]
            )[0]
        )

        checks = {
            "Valid fraud score": (
                0 <= score <= 1
            ),

            "Valid threshold": (
                0 <= threshold <= 1
            ),

            "Correct adaptive threshold": (
                abs(threshold - expected_threshold) < 1e-12
            ),

            "Prediction consistency": (
                prediction["prediction"] == expected_prediction
            ),

            "Investigation decision consistency": (
                evidence["investigation_required"]
                == bool(expected_prediction)
            ),

            "SHAP margin reconstruction": (
                explanation["margin_reconstruction_error"]
                <= 1e-4
            ),

            "SHAP score reconstruction": (
                explanation["score_reconstruction_error"]
                <= 1e-5
            ),

            "Positive indicator consistency": all(
                item["shap_value"] > 0
                for item in evidence["risk_indicators"]
            ),

            "Negative indicator consistency": all(
                item["shap_value"] < 0
                for item in evidence[
                    "score_reducing_indicators"
                ]
            ),

            "Sensitive indicator exclusion": all(
                item["feature"] not in SENSITIVE_FEATURES
                for item in (
                    evidence["risk_indicators"]
                    + evidence["score_reducing_indicators"]
                )
            ),

            "Correct feature count": (
                explanation["feature_count"]
                == len(self.predictor.features)
            )
        }

        # Reject non-standard JSON values such as NaN and Infinity.

        json.dumps(evidence, allow_nan=False)

        checks["Strict JSON compatibility"] = True

        failed = [
            name
            for name, passed in checks.items()
            if not passed
        ]

        if failed:
            raise ValueError(
                f"Evidence validation failed: {failed}"
            )

        return checks

    @staticmethod
    def save(evidence, output_path):
        """Save evidence as a UTF-8 JSON file."""

        output_path = Path(output_path)

        output_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        with output_path.open(
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                evidence,
                file,
                indent=4,
                ensure_ascii=False,
                allow_nan=False
            )

        return output_path
