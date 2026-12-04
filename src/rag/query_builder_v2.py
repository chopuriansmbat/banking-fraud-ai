import json
import math
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

EVIDENCE_DIR = ROOT / "results/evidence"
HISTORICAL_DIR = ROOT / "results/rag/historical_cases"
OUTPUT_DIR = ROOT / "results/rag/query_builder_v2"


TOPIC_REGISTRY = {
    "transaction_amount": {
        "query": (
            "How should unusual transaction amounts be "
            "investigated using valid customer spending "
            "statistics and independent evidence?"
        ),
        "document_hints": ["PB-001", "PB-008"],
        "priority": 80,
    },

    "low_value_payment": {
        "query": (
            "How should suspicious low-value card payments "
            "be investigated using recent activity, spending "
            "history and applicable authentication limitations?"
        ),
        "document_hints": [
            "PB-002", "PB-003", "KN-004", "KN-020"
        ],
        "priority": 90,
    },

    "transaction_velocity": {
        "query": (
            "How should unusual recent transaction counts, "
            "payment intervals and spending totals be "
            "compared with normal customer activity?"
        ),
        "document_hints": ["PB-003", "PB-008"],
        "priority": 90,
    },

    "transaction_time": {
        "query": (
            "How should unusual payment times be assessed "
            "using previous customer activity while accounting "
            "for timestamp and timezone uncertainty?"
        ),
        "document_hints": ["PB-004", "PB-008"],
        "priority": 70,
    },

    "geographical_context": {
        "query": (
            "What does customer-to-merchant coordinate "
            "distance indicate, and why does it not establish "
            "actual customer location or international payment?"
        ),
        "document_hints": ["PB-005", "KN-022"],
        "priority": 75,
    },

    "merchant_category": {
        "query": (
            "How should unusual merchant categories and "
            "category-specific spending patterns be assessed "
            "without assuming fraud or payment channel?"
        ),
        "document_hints": ["PB-006", "KN-021"],
        "priority": 75,
    },

    "new_merchant": {
        "query": (
            "How should a previously unseen merchant be "
            "investigated using sufficient customer history "
            "and complementary behavioral evidence?"
        ),
        "document_hints": ["PB-007", "PB-008"],
        "priority": 65,
    },

    "limited_history": {
        "query": (
            "How should missing or insufficient historical "
            "transaction data affect interpretation of spending "
            "ratios, frequencies and behavioral anomalies?"
        ),
        "document_hints": ["PB-008", "PB-001"],
        "priority": 100,
    },

    "model_explanation": {
        "query": (
            "How should positive and negative SHAP "
            "contributions on the raw log-odds scale "
            "be interpreted without treating them as "
            "independent evidence of fraud?"
        ),
        "document_hints": ["PB-009"],
        "priority": 35,
    },

    "historical_similarity": {
        "query": (
            "How should similar historical fraudulent and "
            "legitimate transactions be compared while "
            "accounting for selection bias, label availability "
            "and limitations of historical similarity?"
        ),
        "document_hints": ["PB-010"],
        "priority": 55,
    },

    "below_threshold": {
        "query": (
            "How should independently verified suspicious "
            "evidence be investigated when the fraud model "
            "score remains below its decision threshold?"
        ),
        "document_hints": ["PB-011", "PB-009"],
        "priority": 100,
    },

    "general_investigation": {
        "query": (
            "What limitations apply when interpreting "
            "a fraud detection model decision, and why "
            "is human investigation still necessary?"
        ),
        "document_hints": ["PB-009", "PB-011"],
        "priority": 10,
    },

    "data_security": {
        "query": (
            "Which sensitive payment and customer data "
            "must be excluded from AI investigation contexts "
            "and reports regardless of retrieval results?"
        ),
        "document_hints": ["PB-012", "KN-005", "KN-025"],
        "priority": 100,
    },
}


FEATURE_TOPICS = {
    "amt": "transaction_amount",
    "amount": "transaction_amount",
    "amount_ratio": "transaction_amount",
    "amount_zscore": "transaction_amount",
    "amount_to_max_ratio": "transaction_amount",

    "tx_count_last_1h": "transaction_velocity",
    "tx_count_last_24h": "transaction_velocity",
    "tx_count_last_7d": "transaction_velocity",
    "amount_sum_last_1h": "transaction_velocity",
    "amount_sum_last_24h": "transaction_velocity",
    "amount_sum_last_7d": "transaction_velocity",
    "minutes_since_last_tx": "transaction_velocity",

    "hour": "transaction_time",
    "hour_frequency": "transaction_time",

    "distance_km": "geographical_context",

    "category": "merchant_category",
    "category_frequency": "merchant_category",
    "category_amount_ratio": "merchant_category",

    "is_new_merchant": "new_merchant",
    "merchant_frequency": "new_merchant",
    "previous_merchant_count": "new_merchant",

    "previous_tx_count": "limited_history",
}


HISTORY_DEPENDENT_FEATURES = {
    "amount_ratio",
    "amount_zscore",
    "amount_to_max_ratio",
    "hour_frequency",
    "category_frequency",
    "category_amount_ratio",
    "is_new_merchant",
    "merchant_frequency",
    "previous_merchant_count",
}


def load_json(path):
    return json.loads(
        path.read_text(encoding="utf-8-sig")
    )


def number(value):

    if value is None:
        return None

    try:
        result = float(value)

        return result if math.isfinite(result) else None

    except (TypeError, ValueError):
        return None


class InvestigationQueryBuilderV2:

    def __init__(
        self,
        max_queries=6,
        min_history_count=10,
        min_shap_contribution=0.25,
        small_amount_limit=250.0,
    ):

        if max_queries < 1:
            raise ValueError("max_queries must be positive")

        self.max_queries = max_queries
        self.min_history_count = min_history_count
        self.min_shap_contribution = min_shap_contribution
        self.small_amount_limit = small_amount_limit

    def build(
        self,
        evidence,
        historical=None,
        *,
        verified_suspicious_evidence=False,
    ):

        transaction = evidence["transaction"]
        behavior = evidence["behavioral_context"]
        prediction = evidence["model_prediction"]

        case_id = evidence["case_id"]

        model_prediction = number(
            prediction["prediction"]
        )

        if model_prediction not in (0, 1):
            raise ValueError("Invalid model prediction")

        flagged = model_prediction == 1

        history_count = number(
            behavior.get("previous_tx_count")
        )

        history_sufficient = (
            history_count is not None
            and history_count >= self.min_history_count
        )

        candidates = {}

        def add_topic(
            topic,
            reason,
            feature=None,
            shap_strength=0.0,
        ):

            registry = TOPIC_REGISTRY[topic]

            if topic not in candidates:

                candidates[topic] = {
                    "topic": topic,
                    "query": registry["query"],
                    "priority": registry["priority"],
                    "reasons": [],
                    "trigger_features": [],
                    "document_hints": list(
                        registry["document_hints"]
                    ),
                    "max_shap_strength": 0.0,
                }

            item = candidates[topic]

            if reason not in item["reasons"]:
                item["reasons"].append(reason)

            if (
                feature
                and feature not in item["trigger_features"]
            ):
                item["trigger_features"].append(feature)

            item["max_shap_strength"] = max(
                item["max_shap_strength"],
                shap_strength,
            )

        # Historical data sufficiency.

        if not history_sufficient:

            add_topic(
                "limited_history",
                "Historical information is missing "
                "or below the configured minimum.",
                "previous_tx_count",
            )

        # Positive SHAP contributions.

        valid_positive_indicators = []

        for indicator in evidence.get(
            "risk_indicators", []
        ):

            if indicator.get("sensitive_feature"):
                continue

            feature = indicator.get("feature")

            shap_value = number(
                indicator.get("shap_value")
            )

            if feature not in FEATURE_TOPICS:
                continue

            if (
                shap_value is None
                or shap_value < self.min_shap_contribution
            ):
                continue

            valid_positive_indicators.append(feature)

            topic = FEATURE_TOPICS[feature]

            if (
                feature in HISTORY_DEPENDENT_FEATURES
                and not history_sufficient
            ):

                add_topic(
                    "limited_history",
                    "A history-dependent model attribution "
                    "requires cautious interpretation.",
                    feature,
                    shap_value,
                )

                continue

            if topic == "limited_history":

                if history_sufficient:
                    continue

            if topic == "new_merchant":

                is_new = number(
                    behavior.get("is_new_merchant")
                ) == 1

                if not history_sufficient or not is_new:
                    continue

            add_topic(
                topic,
                "A material positive SHAP attribution "
                "supports reviewing this topic.",
                feature,
                shap_value,
            )

        # Low-value transaction investigation.

        amount = number(
            transaction.get("amount")
        )

        if (
            amount is not None
            and 0 < amount < self.small_amount_limit
            and (
                flagged
                or verified_suspicious_evidence
            )
        ):

            add_topic(
                "low_value_payment",
                "A low-value payment is flagged "
                "or supported by independently "
                "verified suspicious evidence.",
                "amount",
            )

        # Previously unseen merchant.

        if (
            history_sufficient
            and number(
                behavior.get("is_new_merchant")
            ) == 1
        ):

            add_topic(
                "new_merchant",
                "The merchant is previously unseen "
                "within sufficient observed history.",
                "is_new_merchant",
            )

        # Historical retrieval context.

        historical = historical or {}

        similar_cases = historical.get(
            "similar_cases", {}
        )

        has_historical_candidates = (
            isinstance(similar_cases, dict)
            and any(
                bool(similar_cases.get(group))
                for group in (
                    "all",
                    "fraud",
                    "legitimate",
                )
            )
        )

        if has_historical_candidates and (
            flagged
            or valid_positive_indicators
            or verified_suspicious_evidence
        ):

            add_topic(
                "historical_similarity",
                "Historical candidates are available "
                "for cautious comparison.",
            )

        # Below-threshold investigation.

        if (
            not flagged
            and verified_suspicious_evidence
        ):

            add_topic(
                "below_threshold",
                "Independently verified suspicious "
                "evidence requires human review "
                "despite the model decision.",
            )

        # SHAP signs are not independent evidence.

        valid_negative_indicators = []

        for indicator in evidence.get(
            "score_reducing_indicators", []
        ):

            feature = indicator.get("feature")

            shap_value = number(
                indicator.get("shap_value")
            )

            if (
                not indicator.get("sensitive_feature")
                and feature in FEATURE_TOPICS
                and shap_value is not None
                and shap_value <= -self.min_shap_contribution
            ):

                valid_negative_indicators.append(
                    feature
                )

        if (
            valid_positive_indicators
            or valid_negative_indicators
        ):

            add_topic(
                "model_explanation",
                "Material model attributions require "
                "non-causal interpretation.",
            )

        # Fallback query.

        if not candidates:

            add_topic(
                "general_investigation",
                "No specific investigation topic "
                "was activated.",
            )

        # Deterministic topic prioritization.

        ranked = sorted(
            candidates.values(),
            key=lambda item: (
                -item["priority"],
                -item["max_shap_strength"],
                item["topic"],
            ),
        )

        selected = ranked[:self.max_queries]

        queries = []

        for index, item in enumerate(
            selected, start=1
        ):

            query = dict(item)

            query["query_id"] = (
                f"QUERY-{index:03d}"
            )

            query["trigger_features"] = sorted(
                query["trigger_features"]
            )

            queries.append(query)

        result = {
            "schema_version": "2.0",
            "case_id": case_id,
            "generation_method": "topic_registry_v2",

            "model_decision": {
                key: prediction.get(key)
                for key in (
                    "prediction",
                    "decision",
                    "fraud_score",
                    "threshold",
                    "threshold_type",
                )
            },

            "queries": queries,

            "query_summary": {
                "generated_queries": len(queries),
                "candidate_topics": len(candidates),

                "selected_topics": [
                    q["topic"] for q in queries
                ],

                "excluded_topics": [
                    q["topic"]
                    for q in ranked[self.max_queries:]
                ],

                "history_sufficient": history_sufficient,

                "verified_suspicious_evidence":
                    verified_suspicious_evidence,

                "historical_candidates_available":
                    has_historical_candidates,

                "mandatory_privacy_policy": "PB-012",
            },
        }

        self.validate_output(result)

        return result

    def validate_output(self, result):

        queries = result["queries"]

        if not 1 <= len(queries) <= self.max_queries:
            raise RuntimeError("Invalid query count")

        if len({
            q["topic"] for q in queries
        }) != len(queries):
            raise RuntimeError("Duplicate query topics")

        if len({
            q["query_id"] for q in queries
        }) != len(queries):
            raise RuntimeError("Duplicate query IDs")

        for query in queries:

            if query["topic"] not in TOPIC_REGISTRY:
                raise RuntimeError("Invalid topic")

            if not query["query"].strip():
                raise RuntimeError("Empty query")

            if not query["reasons"]:
                raise RuntimeError("Missing query reasons")

            if not set(
                query["trigger_features"]
            ).issubset(
                set(FEATURE_TOPICS)
            ):

                raise RuntimeError(
                    "Unapproved trigger feature"
                )

        if (
            result["query_summary"]
            ["mandatory_privacy_policy"]
            != "PB-012"
        ):

            raise RuntimeError(
                "Mandatory privacy policy missing"
            )

    @staticmethod
    def save(result, path):

        path = Path(path)

        path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        path.write_text(
            json.dumps(
                result,
                indent=2,
                ensure_ascii=False,
                allow_nan=False,
            ) + "\n",
            encoding="utf-8",
        )


def synthetic_validation(builder):

    evidence = {
        "case_id": "SYNTHETIC-001",

        "transaction": {
            "amount": 100.0,
        },

        "model_prediction": {
            "prediction": 0,
            "decision": "not_flagged",
            "fraud_score": 0.02,
            "threshold": 0.05,
            "threshold_type": "small_amount",
        },

        "behavioral_context": {
            "previous_tx_count": 0,
            "is_new_merchant": 1,
        },

        "risk_indicators": [
            {
                "feature": "age",
                "shap_value": 1.5,
                "sensitive_feature": True,
            },
            {
                "feature": "is_new_merchant",
                "shap_value": 0.8,
            },
            {
                "feature": "amount_ratio",
                "shap_value": 0.5,
            },
        ],

        "score_reducing_indicators": [
            {
                "feature": "hour",
                "shap_value": -0.6,
            },
        ],
    }

    result = builder.build(evidence)

    topics = {
        q["topic"] for q in result["queries"]
    }

    features = {
        feature
        for q in result["queries"]
        for feature in q["trigger_features"]
    }

    checks = {
        "Limited history detected":
            "limited_history" in topics,

        "Sensitive features excluded":
            "age" not in features,

        "False new merchant trigger prevented":
            "new_merchant" not in topics,

        "Unverified below-threshold trigger prevented":
            "below_threshold" not in topics,

        "Unverified low-value trigger prevented":
            "low_value_payment" not in topics,

        "SHAP interpretation included":
            "model_explanation" in topics,

        "Deterministic generation":
            result == builder.build(evidence),

        "Privacy policy reference preserved":
            result["query_summary"][
                "mandatory_privacy_policy"
            ] == "PB-012",
    }

    verified_result = builder.build(
        evidence,
        verified_suspicious_evidence=True,
    )

    checks["Verified evidence triggers review"] = (
        "below_threshold" in {
            q["topic"]
            for q in verified_result["queries"]
        }
    )

    for name, passed in checks.items():

        print(
            f"[{'PASS' if passed else 'FAIL'}] {name}"
        )

        if not passed:
            raise RuntimeError(name)

    return len(checks)


def main():

    start = time.perf_counter()

    builder = InvestigationQueryBuilderV2()

    print("\n" + "=" * 70)
    print("QUERY BUILDER V2")
    print("=" * 70)

    print(f"Registered topics: {len(TOPIC_REGISTRY)}")

    print(
        f"Mapped model features: "
        f"{len(FEATURE_TOPICS)}"
    )

    print(
        f"Maximum queries per case: "
        f"{builder.max_queries}"
    )

    print("\nSynthetic Validation")
    print("-" * 70)

    passed_checks = synthetic_validation(builder)

    print("\nExisting Case Evaluation")
    print("-" * 70)

    all_results = []

    for case_type in ("TP", "TN", "FP", "FN"):

        evidence_path = (
            EVIDENCE_DIR
            / f"{case_type}_evidence.json"
        )

        historical_path = (
            HISTORICAL_DIR
            / f"{case_type}_historical.json"
        )

        if not evidence_path.is_file():

            print(
                f"[WARNING] Missing case file: "
                f"{evidence_path.name}"
            )

            continue

        evidence = load_json(evidence_path)

        historical = (
            load_json(historical_path)
            if historical_path.is_file()
            else None
        )

        result = builder.build(
            evidence,
            historical,
        )

        if result != builder.build(
            evidence, historical
        ):
            raise RuntimeError(
                "Non-deterministic query generation"
            )

        passed_checks += 1

        all_results.append(result)

        print(f"\nCase: {result['case_id']}")

        print(
            f"Model prediction: "
            f"{result['model_decision']['prediction']}"
        )

        print(
            f"Generated queries: "
            f"{len(result['queries'])}"
        )

        for query in result["queries"]:

            print(
                f"  {query['query_id']} | "
                f"{query['topic']} | "
                f"priority={query['priority']}"
            )

            print(f"  {query['query']}")

    if not all_results:
        raise RuntimeError(
            "No existing evidence cases were found"
        )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path = (
        OUTPUT_DIR / "query_builder_results.json"
    )

    builder.save(
        all_results,
        output_path,
    )

    if load_json(output_path) != all_results:
        raise RuntimeError(
            "Saved results verification failed"
        )

    passed_checks += 1

    print("\n" + "=" * 70)
    print("FINAL VALIDATION STATUS")
    print("=" * 70)

    print(f"Passed checks: {passed_checks}")

    print(
        f"Evaluated cases: {len(all_results)}"
    )

    print(
        f"Total generated queries: "
        f"{sum(len(r['queries']) for r in all_results)}"
    )

    print("Sensitive feature filtering: ENABLED")
    print("Deterministic generation: ENABLED")
    print("Mandatory privacy reference: PB-012")
    print("Original query builder modified: NO")
    print("Knowledge index modified: NO")
    print("Holdout evaluated: NO")
    print("Runtime integration completed: NO")

    print(
        f"Execution time: "
        f"{time.perf_counter() - start:.4f} s"
    )

    print(f"\n[SAVED] {output_path}")

    print(
        "\nQuery Builder V2 validation "
        "completed successfully."
    )


if __name__ == "__main__":
    main()