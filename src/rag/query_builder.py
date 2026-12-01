
import json
import math
from pathlib import Path


class InvestigationQueryBuilder:

    TOPIC_QUERIES = {
        "transaction_amount": (
            "How should transaction amount be evaluated "
            "against previous customer spending behavior?"
        ),

        "low_value_payment": (
            "How should suspicious small card payments "
            "be investigated, including possible "
            "authentication-related risks?"
        ),

        "transaction_velocity": (
            "How should transaction frequency, recent "
            "spending and intervals between payments "
            "be evaluated against historical behavior?"
        ),

        "transaction_time": (
            "How should transaction timing be evaluated "
            "against the customer's usual payment hours?"
        ),

        "geographical_context": (
            "How should the distance between the "
            "customer's registered location and merchant "
            "location be interpreted during investigation?"
        ),

        "merchant_category": (
            "How should merchant category and category "
            "spending patterns be evaluated against "
            "previous customer behavior?"
        ),

        "new_merchant": (
            "What should an investigator verify when "
            "reviewing payments to unfamiliar merchants?"
        ),

        "limited_history": (
            "How should payment risk be investigated "
            "when customer transaction history is limited "
            "or historical statistics are unavailable?"
        ),

        "conflicting_indicators": (
            "How should conflicting score-increasing "
            "and score-reducing SHAP contributions "
            "be interpreted during fraud investigation?"
        ),

        "historical_similarity": (
            "How should similar historical fraudulent "
            "and legitimate transactions be compared "
            "without treating similarity as proof of fraud?"
        ),

        "below_threshold": (
            "How should score-increasing risk indicators "
            "be reviewed when a transaction remains below "
            "the configured model decision threshold?"
        ),

        "general_investigation": (
            "What evidence should be reviewed during "
            "a card payment fraud investigation?"
        ),
    }

    FEATURE_TOPICS = {
        "amt": "transaction_amount",
        "previous_avg_amt": "transaction_amount",
        "previous_std_amt": "transaction_amount",
        "previous_max_amt": "transaction_amount",
        "amount_ratio": "transaction_amount",
        "amount_zscore": "transaction_amount",
        "amount_to_max_ratio": "transaction_amount",

        "minutes_since_last_tx": "transaction_velocity",
        "tx_count_last_1h": "transaction_velocity",
        "tx_count_last_24h": "transaction_velocity",
        "tx_count_last_7d": "transaction_velocity",
        "amount_sum_last_1h": "transaction_velocity",
        "amount_sum_last_24h": "transaction_velocity",
        "amount_sum_last_7d": "transaction_velocity",

        "hour": "transaction_time",
        "hour_frequency": "transaction_time",

        "distance_km": "geographical_context",

        "category": "merchant_category",
        "previous_category_count": "merchant_category",
        "category_frequency": "merchant_category",
        "category_avg_amt": "merchant_category",
        "category_amount_ratio": "merchant_category",

        "is_new_merchant": "new_merchant",
        "previous_merchant_count": "new_merchant",
        "merchant_frequency": "new_merchant",
    }

    SENSITIVE_FEATURES = {
        "age",
        "gender",
        "cc_num",
        "first",
        "last",
        "street",
        "zip",
        "dob",
        "trans_num",
    }

    def __init__(
        self,
        max_queries=6,
        min_history_count=10,
        min_shap_contribution=0.25,
    ):
        if (
            isinstance(max_queries, bool)
            or not isinstance(max_queries, int)
            or max_queries < 1
        ):
            raise ValueError(
                "max_queries must be a positive integer."
            )

        if (
            isinstance(min_history_count, bool)
            or not isinstance(min_history_count, int)
            or min_history_count < 1
        ):
            raise ValueError(
                "min_history_count must be a positive integer."
            )

        if (
            not math.isfinite(min_shap_contribution)
            or min_shap_contribution < 0
        ):
            raise ValueError(
                "Invalid minimum SHAP contribution."
            )

        self.max_queries = max_queries
        self.min_history_count = min_history_count
        self.min_shap_contribution = min_shap_contribution

    @staticmethod
    def validate_input(evidence, historical=None):
        required = {
            "case_id",
            "transaction",
            "model_prediction",
            "behavioral_context",
            "risk_indicators",
            "score_reducing_indicators",
        }

        missing = required - set(evidence)

        if missing:
            raise ValueError(
                f"Missing evidence fields: {sorted(missing)}"
            )

        prediction = evidence["model_prediction"]

        score = float(prediction["fraud_score"])
        threshold = float(prediction["threshold"])

        if not (
            math.isfinite(score)
            and math.isfinite(threshold)
            and 0 <= score <= 1
            and 0 <= threshold <= 1
        ):
            raise ValueError(
                "Invalid score or threshold."
            )

        expected_prediction = int(score >= threshold)

        if prediction["prediction"] != expected_prediction:
            raise ValueError(
                "Model prediction and threshold disagree."
            )

        amount = float(evidence["transaction"]["amount"])

        if not math.isfinite(amount) or amount < 0:
            raise ValueError("Invalid transaction amount.")

        if historical is not None:
            if historical["case_id"] != evidence["case_id"]:
                raise ValueError(
                    "Evidence and historical case IDs differ."
                )

            historical_amount = float(
                historical["query_features"]["amt"]
            )

            if not math.isclose(
                amount,
                historical_amount,
                rel_tol=1e-9,
                abs_tol=1e-9,
            ):
                raise ValueError(
                    "Evidence and historical amounts differ."
                )

            for field in ("hour", "category"):
                if (
                    evidence["transaction"][field]
                    != historical["query_features"][field]
                ):
                    raise ValueError(
                        f"Historical query mismatch: {field}"
                    )

    def select_indicators(self, indicators, positive=True):
        selected = []

        for item in indicators:
            feature = item["feature"]

            if (
                feature in self.SENSITIVE_FEATURES
                or item.get("sensitive_feature", False)
            ):
                continue

            value = float(item["shap_value"])

            if not math.isfinite(value):
                continue

            if positive and value <= 0:
                continue

            if not positive and value >= 0:
                continue

            if abs(value) < self.min_shap_contribution:
                continue

            selected.append(item)

        return sorted(
            selected,
            key=lambda item: abs(item["shap_value"]),
            reverse=True,
        )

    def build(self, evidence, historical=None):
        self.validate_input(evidence, historical)

        prediction = evidence["model_prediction"]
        behavior = evidence["behavioral_context"]

        flagged = prediction["prediction"] == 1

        positive = self.select_indicators(
            evidence["risk_indicators"],
            positive=True,
        )

        negative = self.select_indicators(
            evidence["score_reducing_indicators"],
            positive=False,
        )

        candidates = {}

        def add_query(topic, priority, reason, features=None):
            features = features or []

            if topic not in candidates:
                candidates[topic] = {
                    "topic": topic,
                    "query": self.TOPIC_QUERIES[topic],
                    "priority": priority,
                    "reasons": [],
                    "trigger_features": [],
                }

            candidate = candidates[topic]

            candidate["priority"] = max(
                candidate["priority"],
                priority,
            )

            if reason not in candidate["reasons"]:
                candidate["reasons"].append(reason)

            for feature in features:
                if feature not in candidate["trigger_features"]:
                    candidate["trigger_features"].append(
                        feature
                    )

        # Use the existing model threshold group.
        if (
            prediction["threshold_type"] == "Small"
            and (flagged or positive)
        ):
            add_query(
                "low_value_payment",
                100 if flagged else 85,
                "Transaction belongs to the configured "
                "small-payment threshold group and has "
                "score-increasing indicators or a model alert.",
                ["amt"],
            )

        # Preserve the original model decision.
        if not flagged and positive:
            add_query(
                "below_threshold",
                100,
                "The transaction remains below the model "
                "threshold despite score-increasing indicators.",
                [item["feature"] for item in positive],
            )

        # Historical comparisons provide context only.
        if historical is not None:
            similar_cases = historical["similar_cases"]

            if (
                similar_cases.get("fraud")
                and similar_cases.get("legitimate")
            ):
                add_query(
                    "historical_similarity",
                    95,
                    "Both fraudulent and legitimate historical "
                    "comparison cases are available.",
                )

        # Missing history must not be treated as zero activity.
        history_count = behavior.get("previous_tx_count")

        if (
            history_count is None
            or history_count < self.min_history_count
            or behavior.get("previous_avg_amt") is None
            or behavior.get("previous_std_amt") is None
        ):
            add_query(
                "limited_history",
                90,
                "Historical observations or summary "
                "statistics are limited or unavailable.",
                [
                    "previous_tx_count",
                    "previous_avg_amt",
                    "previous_std_amt",
                ],
            )

        # Opposing SHAP contributions explain model behavior.
        if positive and negative:
            add_query(
                "conflicting_indicators",
                90,
                "Both score-increasing and score-reducing "
                "SHAP contributions are present.",
                [
                    positive[0]["feature"],
                    negative[0]["feature"],
                ],
            )

        # New merchant refers only to observed history.
        if behavior.get("is_new_merchant") == 1:
            add_query(
                "new_merchant",
                85,
                "No previous merchant activity is recorded "
                "in the available transaction history.",
                ["is_new_merchant"],
            )

        # Generate topics from positive SHAP contributions.
        for item in positive:
            feature = item["feature"]
            topic = self.FEATURE_TOPICS.get(feature)

            if topic is None:
                continue

            priority = 50 + min(
                abs(float(item["shap_value"])) * 10,
                35,
            )

            add_query(
                topic,
                priority,
                f"{feature} has a positive SHAP contribution. "
                "Review this feature without assuming "
                "that it represents a confirmed anomaly.",
                [feature],
            )

        if not candidates:
            add_query(
                "general_investigation",
                10,
                "No specific investigation topic was selected.",
            )

        ranked = sorted(
            candidates.values(),
            key=lambda item: (
                -item["priority"],
                item["topic"],
            ),
        )

        selected = ranked[:self.max_queries]
        omitted = ranked[self.max_queries:]

        for rank, item in enumerate(selected, start=1):
            item["query_id"] = f"IQ-{rank:03d}"
            item["priority"] = round(item["priority"], 4)

        result = {
            "schema_version": "1.0",
            "case_id": evidence["case_id"],
            "generation_method": "Rule-based query generation",
            "model_decision": prediction["decision"],
            "configuration": {
                "max_queries": self.max_queries,
                "min_history_count": self.min_history_count,
                "min_shap_contribution":
                    self.min_shap_contribution,
            },
            "queries": selected,
            "query_summary": {
                "candidate_topics": len(ranked),
                "selected_queries": len(selected),
                "omitted_topics": [
                    item["topic"] for item in omitted
                ],
            },
            "limitations": [
                "Query generation rules are project-defined.",
                "Priority values are heuristic, not probabilities.",
                "SHAP contributions do not prove anomalies.",
                "Historical similarity does not establish fraud.",
                "The original model decision is preserved.",
                "The current transaction label is not used.",
                "Human review is required before adverse action.",
            ],
        }

        self.validate_output(result)

        return result

    def validate_output(self, result):
        queries = result["queries"]

        if not 1 <= len(queries) <= self.max_queries:
            raise ValueError("Invalid query count.")

        topics = [item["topic"] for item in queries]

        if len(topics) != len(set(topics)):
            raise ValueError("Duplicate investigation topics.")

        for item in queries:
            if not item["query"].strip():
                raise ValueError("Empty investigation query.")

            if not item["reasons"]:
                raise ValueError("Missing query explanation.")

            if set(item["trigger_features"]) & self.SENSITIVE_FEATURES:
                raise ValueError(
                    "Sensitive feature in generated query."
                )

        json.dumps(result, allow_nan=False)

    @staticmethod
    def save(result, path):
        path = Path(path)

        path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        with path.open("w", encoding="utf-8") as file:
            json.dump(
                result,
                file,
                indent=4,
                ensure_ascii=False,
                allow_nan=False,
            )


def main():
    root = Path(__file__).resolve().parents[2]

    evidence_path = (
        root / "results" / "evidence"
        / "FP_evidence.json"
    )

    historical_path = (
        root / "results" / "rag"
        / "historical_cases"
        / "FP_historical.json"
    )

    with evidence_path.open(encoding="utf-8") as file:
        evidence = json.load(file)

    with historical_path.open(encoding="utf-8") as file:
        historical = json.load(file)

    builder = InvestigationQueryBuilder()

    result = builder.build(
        evidence,
        historical,
    )

    print("\nINVESTIGATION QUERY GENERATION")
    print("=" * 70)

    print(f"Case ID: {result['case_id']}")
    print(f"Model decision: {result['model_decision']}")
    print(f"Method: {result['generation_method']}")

    print("\nGENERATED QUERIES")
    print("=" * 70)

    for item in result["queries"]:
        print(
            f"\n{item['query_id']} | "
            f"{item['topic']} | "
            f"Priority: {item['priority']:.2f}"
        )

        print(f"Query: {item['query']}")

        print(
            "Trigger features:",
            ", ".join(item["trigger_features"])
            or "Historical retrieval context",
        )

        for reason in item["reasons"]:
            print(f"Reason: {reason}")

    print("\nQUERY SUMMARY")
    print("=" * 70)

    for key, value in result["query_summary"].items():
        print(f"{key}: {value}")

    output_path = (
        root / "results" / "rag"
        / "query_builder_smoke_test.json"
    )

    builder.save(result, output_path)

    print(f"\n[SAVED] {output_path.name}")
    print("[PASS] Investigation query generation completed.")


if __name__ == "__main__":
    main()
