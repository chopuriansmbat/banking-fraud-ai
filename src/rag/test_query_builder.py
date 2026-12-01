
import copy
import json
from pathlib import Path
from time import perf_counter

import pandas as pd

from src.rag.query_builder import InvestigationQueryBuilder


ROOT = Path(__file__).resolve().parents[2]

RESULTS_DIR = ROOT / "results" / "rag"

CASES = ("TP", "TN", "FP", "FN")


def load_json(path):
    with path.open(encoding="utf-8") as file:
        return json.load(file)


def load_case(case):
    evidence = load_json(
        ROOT / "results" / "evidence"
        / f"{case}_evidence.json"
    )

    historical = load_json(
        RESULTS_DIR / "historical_cases"
        / f"{case}_historical.json"
    )

    return evidence, historical


def get_topics(result):
    return {
        item["topic"]
        for item in result["queries"]
    }


def expect_error(function):
    try:
        function()
    except ValueError:
        return True

    return False


def main():
    start = perf_counter()

    builder = InvestigationQueryBuilder()

    verification = []
    summaries = []
    query_rows = []

    def check(case, name, passed):
        verification.append({
            "case": case,
            "check": name,
            "status": "PASS" if passed else "FAIL",
        })

        status = "PASS" if passed else "FAIL"
        print(f"[{status}] {name}")

    print("\nINVESTIGATION QUERY BUILDER VERIFICATION")
    print("=" * 70)

    output_dir = RESULTS_DIR / "generated_queries"
    output_dir.mkdir(parents=True, exist_ok=True)

    for case in CASES:
        evidence, historical = load_case(case)

        original_evidence = copy.deepcopy(evidence)
        original_historical = copy.deepcopy(historical)

        case_start = perf_counter()

        result = builder.build(evidence, historical)

        latency_ms = (
            perf_counter() - case_start
        ) * 1000

        queries = result["queries"]
        topics = get_topics(result)

        priorities = [
            item["priority"] for item in queries
        ]

        prediction = evidence["model_prediction"]

        positive = builder.select_indicators(
            evidence["risk_indicators"],
            positive=True,
        )

        negative = builder.select_indicators(
            evidence["score_reducing_indicators"],
            positive=False,
        )

        print(f"\nCASE: {case}")
        print("=" * 70)

        print(f"Case ID: {result['case_id']}")
        print(f"Amount: ${evidence['transaction']['amount']:.2f}")
        print(f"Fraud score: {prediction['fraud_score']:.8f}")
        print(f"Threshold: {prediction['threshold']:.8f}")
        print(f"Decision: {prediction['decision']}")

        print("\nGenerated topics:")

        for item in queries:
            print(
                f"  {item['query_id']} | "
                f"{item['topic']:<26} | "
                f"{item['priority']:.2f}"
            )

            query_rows.append({
                "case": case,
                "case_id": result["case_id"],
                "query_id": item["query_id"],
                "topic": item["topic"],
                "priority": item["priority"],
                "query": item["query"],
                "trigger_features": "|".join(
                    item["trigger_features"]
                ),
                "reasons": " | ".join(item["reasons"]),
            })

        print(
            "\nOmitted topics:",
            result["query_summary"]["omitted_topics"],
        )

        print("\nVerification:")

        check(
            case,
            "Case ID preserved",
            result["case_id"] == evidence["case_id"],
        )

        check(
            case,
            "Model decision preserved",
            result["model_decision"]
            == prediction["decision"],
        )

        check(
            case,
            "Valid query count",
            1 <= len(queries) <= builder.max_queries,
        )

        check(
            case,
            "Unique topics",
            len(topics) == len(queries),
        )

        check(
            case,
            "Unique query IDs",
            len({
                item["query_id"] for item in queries
            }) == len(queries),
        )

        check(
            case,
            "Correct priority order",
            priorities == sorted(
                priorities,
                reverse=True,
            ),
        )

        check(
            case,
            "Nonempty query text",
            all(item["query"].strip() for item in queries),
        )

        check(
            case,
            "Query reasons available",
            all(item["reasons"] for item in queries),
        )

        check(
            case,
            "Sensitive features excluded",
            all(
                not (
                    set(item["trigger_features"])
                    & builder.SENSITIVE_FEATURES
                )
                for item in queries
            ),
        )

        check(
            case,
            "Historical comparison included",
            "historical_similarity" in topics,
        )

        expected_small = (
            prediction["threshold_type"] == "Small"
            and (
                prediction["prediction"] == 1
                or bool(positive)
            )
        )

        check(
            case,
            "Small-payment rule",
            ("low_value_payment" in topics)
            == expected_small,
        )

        expected_below = (
            prediction["prediction"] == 0
            and bool(positive)
        )

        check(
            case,
            "Below-threshold rule",
            ("below_threshold" in topics)
            == expected_below,
        )

        check(
            case,
            "Conflicting-indicator rule",
            ("conflicting_indicators" in topics)
            == bool(positive and negative),
        )

        check(
            case,
            "Deterministic generation",
            result == builder.build(
                evidence,
                historical,
            ),
        )

        check(
            case,
            "Input evidence unchanged",
            evidence == original_evidence,
        )

        check(
            case,
            "Historical input unchanged",
            historical == original_historical,
        )

        altered_label = copy.deepcopy(evidence)

        altered_label["actual_label"] = 0
        result_zero = builder.build(
            altered_label,
            historical,
        )

        altered_label["actual_label"] = 1
        result_one = builder.build(
            altered_label,
            historical,
        )

        check(
            case,
            "Current label independence",
            result_zero == result_one == result,
        )

        output_path = (
            output_dir / f"{case}_queries.json"
        )

        builder.save(result, output_path)

        check(
            case,
            "JSON round-trip",
            load_json(output_path) == result,
        )

        summaries.append({
            "case": case,
            "case_id": result["case_id"],
            "amount": evidence["transaction"]["amount"],
            "fraud_score": prediction["fraud_score"],
            "threshold": prediction["threshold"],
            "decision": prediction["decision"],
            "candidate_topics":
                result["query_summary"]["candidate_topics"],
            "selected_queries": len(queries),
            "omitted_topics": "|".join(
                result["query_summary"]["omitted_topics"]
            ),
            "selected_topics": "|".join(
                item["topic"] for item in queries
            ),
            "latency_ms": latency_ms,
        })

        print(f"\nGeneration time: {latency_ms:.4f} ms")

    print("\nBOUNDARY AND INVALID INPUT TESTS")
    print("=" * 70)

    evidence, historical = load_case("FP")

    # Missing historical statistics.
    modified = copy.deepcopy(evidence)

    modified["behavioral_context"]["previous_tx_count"] = 0
    modified["behavioral_context"]["previous_avg_amt"] = None
    modified["behavioral_context"]["previous_std_amt"] = None

    result = builder.build(modified)

    check(
        "Boundary",
        "Limited history detected",
        "limited_history" in get_topics(result),
    )

    # Previously unseen merchant.
    modified = copy.deepcopy(evidence)

    modified["behavioral_context"]["is_new_merchant"] = 1
    modified["behavioral_context"]["previous_merchant_count"] = 0

    result = builder.build(modified)

    check(
        "Boundary",
        "New merchant detected",
        "new_merchant" in get_topics(result),
    )

    # Sensitive model feature.
    modified = copy.deepcopy(evidence)

    modified["risk_indicators"].append({
        "feature": "age",
        "value": 70,
        "shap_value": 100.0,
        "sensitive_feature": True,
    })

    check(
        "Boundary",
        "Sensitive indicator ignored",
        builder.build(modified, historical)
        == builder.build(evidence, historical),
    )

    # Repeated features must not create duplicate topics.
    modified = copy.deepcopy(evidence)

    modified["risk_indicators"].append(
        copy.deepcopy(modified["risk_indicators"][0])
    )

    check(
        "Boundary",
        "Duplicate indicator ignored",
        builder.build(modified, historical)
        == builder.build(evidence, historical),
    )

    # No historical retrieval supplied.
    result = builder.build(evidence)

    check(
        "Boundary",
        "Optional historical context",
        "historical_similarity" not in get_topics(result),
    )

    # No specific investigation signal.
    modified = copy.deepcopy(evidence)

    modified["risk_indicators"] = []
    modified["score_reducing_indicators"] = []

    modified["model_prediction"].update({
        "fraud_score": 0.0,
        "prediction": 0,
        "decision": "Not flagged",
        "score_margin":
            -modified["model_prediction"]["threshold"],
    })

    result = builder.build(modified)

    check(
        "Boundary",
        "General investigation fallback",
        get_topics(result) == {"general_investigation"},
    )

    # Query budget.
    small_builder = InvestigationQueryBuilder(
        max_queries=1
    )

    result = small_builder.build(
        evidence,
        historical,
    )

    check(
        "Boundary",
        "Query budget enforced",
        len(result["queries"]) == 1
        and result["queries"][0]["topic"]
        == "low_value_payment",
    )

    # Missing required evidence field.
    modified = copy.deepcopy(evidence)
    del modified["risk_indicators"]

    check(
        "Invalid",
        "Missing required field rejected",
        expect_error(
            lambda: builder.build(modified)
        ),
    )

    # Invalid fraud score.
    modified = copy.deepcopy(evidence)
    modified["model_prediction"]["fraud_score"] = 1.5

    check(
        "Invalid",
        "Invalid fraud score rejected",
        expect_error(
            lambda: builder.build(modified)
        ),
    )

    # Nonfinite score.
    modified = copy.deepcopy(evidence)
    modified["model_prediction"]["fraud_score"] = float("nan")

    check(
        "Invalid",
        "Nonfinite score rejected",
        expect_error(
            lambda: builder.build(modified)
        ),
    )

    # Prediction and threshold inconsistency.
    modified = copy.deepcopy(evidence)
    modified["model_prediction"]["prediction"] = 0

    check(
        "Invalid",
        "Inconsistent prediction rejected",
        expect_error(
            lambda: builder.build(modified)
        ),
    )

    # Negative transaction amount.
    modified = copy.deepcopy(evidence)
    modified["transaction"]["amount"] = -10

    check(
        "Invalid",
        "Negative amount rejected",
        expect_error(
            lambda: builder.build(modified)
        ),
    )

    # Historical case mismatch.
    modified_history = copy.deepcopy(historical)
    modified_history["case_id"] = "WRONG-CASE"

    check(
        "Invalid",
        "Historical case mismatch rejected",
        expect_error(
            lambda: builder.build(
                evidence,
                modified_history,
            )
        ),
    )

    # Historical amount mismatch.
    modified_history = copy.deepcopy(historical)
    modified_history["query_features"]["amt"] += 100

    check(
        "Invalid",
        "Historical amount mismatch rejected",
        expect_error(
            lambda: builder.build(
                evidence,
                modified_history,
            )
        ),
    )

    # Historical category mismatch.
    modified_history = copy.deepcopy(historical)
    modified_history["query_features"]["category"] = "travel"

    check(
        "Invalid",
        "Historical category mismatch rejected",
        expect_error(
            lambda: builder.build(
                evidence,
                modified_history,
            )
        ),
    )

    # Invalid query configuration.
    check(
        "Invalid",
        "Invalid query budget rejected",
        expect_error(
            lambda: InvestigationQueryBuilder(
                max_queries=0
            )
        ),
    )

    verification_df = pd.DataFrame(verification)
    summary_df = pd.DataFrame(summaries)
    queries_df = pd.DataFrame(query_rows)

    outputs = {
        "query_builder_verification.csv": verification_df,
        "query_builder_summary.csv": summary_df,
        "query_builder_queries.csv": queries_df,
    }

    for filename, frame in outputs.items():
        frame.to_csv(
            RESULTS_DIR / filename,
            index=False,
            encoding="utf-8-sig",
        )

    print("\nCASE SUMMARY")
    print("=" * 70)

    print(
        summary_df[[
            "case",
            "candidate_topics",
            "selected_queries",
            "omitted_topics",
            "latency_ms",
        ]].to_string(index=False)
    )

    passed = int(
        (verification_df["status"] == "PASS").sum()
    )

    failed = verification_df[
        verification_df["status"] == "FAIL"
    ]

    print("\nFINAL VERIFICATION STATUS")
    print("=" * 70)

    print(f"Cases evaluated: {len(CASES)}")
    print(f"Total checks: {len(verification_df)}")
    print(f"Passed checks: {passed}")
    print(f"Failed checks: {len(failed)}")

    print(
        f"Generated queries: "
        f"{summary_df['selected_queries'].sum()}"
    )

    print(
        f"Mean generation time: "
        f"{summary_df['latency_ms'].mean():.4f} ms"
    )

    print(
        f"Total execution time: "
        f"{perf_counter() - start:.4f} s"
    )

    print("Output files: 7")
    print("Model modification: No")
    print("Index modification: No")
    print("LLM used: No")

    if not failed.empty:
        print("\nFAILED CHECKS")
        print(failed.to_string(index=False))

        raise AssertionError(
            "Query builder verification failed."
        )

    print("\n[PASS] Query builder verification completed.")


if __name__ == "__main__":
    main()
