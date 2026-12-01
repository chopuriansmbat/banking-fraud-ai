
import copy
import json

from pathlib import Path
from time import perf_counter

import pandas as pd

from src.llm.context_builder import LLMContextBuilder


ROOT = Path(__file__).resolve().parents[2]

INPUT_DIR = ROOT / "results" / "rag" / "hybrid_cases"

OUTPUT_DIR = ROOT / "results" / "llm"

CONTEXT_DIR = OUTPUT_DIR / "contexts"

CASES = ["TP", "TN", "FP", "FN"]


def load_hybrid(case):

    path = INPUT_DIR / f"{case}_hybrid.json"

    with path.open("r", encoding="utf-8") as file:

        return json.load(file), path


def compact_json(data):

    return json.dumps(
        data,
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    )


def verify_selection(context, hybrid):

    knowledge = context["knowledge_evidence"]

    historical = context["historical_evidence"]

    original_documents = {
        item["document_id"]: item
        for item in hybrid[
            "knowledge_context"
        ]["documents"]
    }

    selected_documents = {
        item["document_id"]: item
        for item in knowledge["documents"]
    }

    rank_checks = []

    content_checks = []

    provenance_checks = []

    for coverage in knowledge["query_coverage"]:

        query_id = coverage["query_id"]

        for scope, document_id in (
            coverage["selected_documents"].items()
        ):

            original = original_documents[
                document_id
            ]

            selected = selected_documents[
                document_id
            ]

            references = [
                reference
                for reference in original[
                    "retrieval_references"
                ]
                if (
                    reference["query_id"] == query_id
                    and reference["scope"] == scope
                )
            ]

            rank_checks.append(
                any(
                    reference["rank"] == 1
                    for reference in references
                )
            )

            content_checks.append(
                selected["content"]
                == original["content"]
            )

            if scope == "source_based":

                provenance_checks.append(
                    all(
                        selected.get(field)
                        == original.get(field)
                        for field in [
                            "source_id",
                            "source_url",
                            "source_pages",
                            "article_number",
                            "publication_date",
                        ]
                    )
                )

    historical_rank_checks = []

    for group, limit in (
        LLMContextBuilder.HISTORICAL_LIMITS.items()
    ):

        expected = [
            f"HIST-{item['historical_id']}"
            for item in hybrid[
                "historical_context"
            ]["similar_cases"][group][:limit]
        ]

        historical_rank_checks.append(
            historical["group_references"][group]
            == expected
        )

    return {
        "top_ranked_knowledge_selected": (
            bool(rank_checks)
            and all(rank_checks)
        ),

        "knowledge_content_preserved": (
            bool(content_checks)
            and all(content_checks)
        ),

        "source_metadata_preserved": (
            bool(provenance_checks)
            and all(provenance_checks)
        ),

        "historical_rank_selection_correct": (
            all(historical_rank_checks)
        ),

        "historical_cases_strictly_prior": all(
            pd.Timestamp(item["transaction_time"])
            < pd.Timestamp(context["transaction_time"])
            for item in historical["cases"]
        ),

        "both_historical_classes_available": (
            {
                item["historical_label"]
                for item in historical["cases"]
            }
            == {"fraud", "legitimate"}
        ),
    }


def test_case(builder, case):

    hybrid, input_path = load_hybrid(case)

    original = copy.deepcopy(hybrid)

    start = perf_counter()

    context = builder.build(hybrid)

    elapsed_ms = (
        perf_counter() - start
    ) * 1000

    checks = builder.validate_output(
        context,
        hybrid,
    )

    checks.update(
        verify_selection(
            context,
            hybrid,
        )
    )

    checks["input_unchanged"] = (
        hybrid == original
    )

    checks["deterministic_context"] = (
        builder.build(hybrid) == context
    )

    label_zero = copy.deepcopy(hybrid)

    label_one = copy.deepcopy(hybrid)

    label_zero["actual_label"] = 0

    label_one["actual_label"] = 1

    checks["current_label_independence"] = (
        builder.build(label_zero)
        == builder.build(label_one)
        == context
    )

    sensitive = copy.deepcopy(hybrid)

    sensitive["evidence"]["risk_indicators"].insert(
        0,
        {
            "feature": "age",
            "description": "Sensitive test feature",
            "value": 45,
            "unit": "years",
            "shap_value": 100.0,
            "direction": "increases_model_score",
            "sensitive_feature": True,
        },
    )

    checks["sensitive_indicator_excluded"] = (
        builder.build(sensitive) == context
    )

    checks["technical_audit_excluded"] = (
        not builder.collect_keys(context).intersection(
            {
                "knowledge_retrieval_audit",
                "retrieval_references",
                "validation",
                "context_build_ms",
                "knowledge_retrieval_ms",
                "historical_retrieval_ms",
            }
        )
    )

    checks["json_roundtrip"] = (
        json.loads(compact_json(context))
        == context
    )

    prediction = context["model_prediction"]

    checks["investigation_flag_preserved"] = (
        context["investigation_required"]
        == hybrid["evidence"]["investigation_required"]
        == bool(prediction["prediction"])
    )

    checks["score_threshold_consistency"] = (
        prediction["prediction"]
        == int(
            prediction["fraud_score"]
            >= prediction["threshold"]
        )
    )

    failed = [
        name
        for name, passed in checks.items()
        if not passed
    ]

    if failed:

        raise AssertionError(
            f"{case}: failed checks: {failed}"
        )

    output_path = (
        CONTEXT_DIR / f"{case}_context.json"
    )

    builder.save(
        context,
        output_path,
    )

    input_bytes = input_path.stat().st_size

    output_bytes = output_path.stat().st_size

    compact_input = compact_json(hybrid)

    compact_output = compact_json(context)

    compact_input_bytes = len(
        compact_input.encode("utf-8")
    )

    compact_output_bytes = len(
        compact_output.encode("utf-8")
    )

    knowledge = context["knowledge_evidence"]

    historical = context["historical_evidence"]

    summary = {
        "case": case,
        "case_id": context["case_id"],
        "amount": context["transaction"]["amount"],
        "fraud_score": prediction["fraud_score"],
        "threshold": prediction["threshold"],
        "decision": prediction["decision"],

        "queries": len(
            context["investigation_topics"]
        ),

        "covered_queries": len(
            knowledge["query_coverage"]
        ),

        "original_historical_results": hybrid[
            "historical_context"
        ]["retrieval_summary"]["total_retrieved"],

        "selected_historical_cases": len(
            historical["cases"]
        ),

        "original_knowledge_documents": len(
            hybrid["knowledge_context"]["documents"]
        ),

        "selected_knowledge_documents": len(
            knowledge["documents"]
        ),

        "source_based_documents": sum(
            item["knowledge_type"] == "source_based"
            for item in knowledge["documents"]
        ),

        "project_derived_documents": sum(
            item["knowledge_type"] == "project_derived"
            for item in knowledge["documents"]
        ),

        "input_kb": input_bytes / 1024,

        "output_kb": output_bytes / 1024,

        "file_reduction_pct": (
            1 - output_bytes / input_bytes
        ) * 100,

        "compact_input_kb": (
            compact_input_bytes / 1024
        ),

        "compact_output_kb": (
            compact_output_bytes / 1024
        ),

        "compact_reduction_pct": (
            1
            - compact_output_bytes
            / compact_input_bytes
        ) * 100,

        "compact_characters": len(compact_output),

        "latency_ms": elapsed_ms,

        "passed_checks": sum(checks.values()),

        "total_checks": len(checks),
    }

    print(f"\nCASE: {case}")
    print("=" * 70)

    print(f"Case ID: {context['case_id']}")

    print(
        f"Amount: ${summary['amount']:.2f}"
    )

    print(
        f"Fraud score: {summary['fraud_score']:.8f}"
    )

    print(
        f"Threshold: {summary['threshold']:.8f}"
    )

    print(f"Decision: {summary['decision']}")

    print("\nKnowledge selection:")

    for coverage in knowledge["query_coverage"]:

        selected = coverage["selected_documents"]

        print(
            f"  {coverage['topic']} | "
            f"{selected['source_based']} | "
            f"{selected['project_derived']}"
        )

    print("\nContext statistics:")

    print(
        "Historical results: "
        f"{summary['original_historical_results']} -> "
        f"{summary['selected_historical_cases']}"
    )

    print(
        "Knowledge documents: "
        f"{summary['original_knowledge_documents']} -> "
        f"{summary['selected_knowledge_documents']}"
    )

    print(
        f"File size: {summary['input_kb']:.2f} KB -> "
        f"{summary['output_kb']:.2f} KB"
    )

    print(
        "File size reduction: "
        f"{summary['file_reduction_pct']:.2f}%"
    )

    print(
        "Compact JSON reduction: "
        f"{summary['compact_reduction_pct']:.2f}%"
    )

    print(
        "Compact JSON characters: "
        f"{summary['compact_characters']}"
    )

    print(
        f"Generation time: {elapsed_ms:.4f} ms"
    )

    print("\nVerification:")

    for name, passed in checks.items():

        status = "PASS" if passed else "FAIL"

        print(f"[{status}] {name}")

    print(
        f"\nChecks: {sum(checks.values())}/{len(checks)}"
    )

    print(f"[SAVED] {output_path.name}")

    verification = [
        {
            "case": case,
            "check": name,
            "status": "PASS" if passed else "FAIL",
        }
        for name, passed in checks.items()
    ]

    return summary, verification


def expect_error(builder, hybrid):

    try:

        builder.build(hybrid)

    except ValueError:

        return True

    return False


def test_invalid_inputs(builder):

    hybrid, _ = load_hybrid("FP")

    checks = {}

    invalid = copy.deepcopy(hybrid)

    del invalid["evidence"]

    checks["missing_evidence_rejected"] = (
        expect_error(builder, invalid)
    )

    invalid = copy.deepcopy(hybrid)

    invalid["historical_context"]["case_id"] = (
        "INVALID-CASE"
    )

    checks["case_mismatch_rejected"] = (
        expect_error(builder, invalid)
    )

    invalid = copy.deepcopy(hybrid)

    invalid["validation"]["passed"] = 0

    checks["failed_hybrid_validation_rejected"] = (
        expect_error(builder, invalid)
    )

    invalid = copy.deepcopy(hybrid)

    invalid["generated_queries"]["model_decision"] = (
        "INVALID DECISION"
    )

    checks["decision_mismatch_rejected"] = (
        expect_error(builder, invalid)
    )

    invalid = copy.deepcopy(hybrid)

    invalid["knowledge_context"]["documents"] = []

    checks["missing_knowledge_rejected"] = (
        expect_error(builder, invalid)
    )

    invalid = copy.deepcopy(hybrid)

    invalid["evidence"]["transaction"]["card_number"] = (
        "TEST-SENSITIVE-VALUE"
    )

    checks["forbidden_field_rejected"] = (
        expect_error(builder, invalid)
    )

    invalid = copy.deepcopy(hybrid)

    invalid["evidence"]["model_prediction"]["actual_label"] = 1

    checks["nested_label_leakage_rejected"] = (
        expect_error(builder, invalid)
    )

    invalid = copy.deepcopy(hybrid)

    invalid["evidence"]["transaction"]["amount"] = float(
        "nan"
    )

    checks["nonfinite_value_rejected"] = (
        expect_error(builder, invalid)
    )

    print("\nINVALID INPUT VERIFICATION")
    print("=" * 70)

    for name, passed in checks.items():

        status = "PASS" if passed else "FAIL"

        print(f"[{status}] {name}")

    if not all(checks.values()):

        raise AssertionError(
            "Invalid input verification failed"
        )

    print(
        f"\nChecks: {sum(checks.values())}/{len(checks)}"
    )

    return [
        {
            "case": "INVALID_INPUT",
            "check": name,
            "status": "PASS" if passed else "FAIL",
        }
        for name, passed in checks.items()
    ]


def main():

    start = perf_counter()

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    builder = LLMContextBuilder()

    summaries = []

    verification = []

    print("\nLLM CONTEXT EVALUATION")
    print("=" * 70)

    for case in CASES:

        summary, checks = test_case(
            builder,
            case,
        )

        summaries.append(summary)

        verification.extend(checks)

    verification.extend(
        test_invalid_inputs(builder)
    )

    summary_df = pd.DataFrame(summaries)

    verification_df = pd.DataFrame(verification)

    summary_df.to_csv(
        OUTPUT_DIR / "context_summary.csv",
        index=False,
    )

    verification_df.to_csv(
        OUTPUT_DIR / "context_verification.csv",
        index=False,
    )

    passed = int(
        verification_df["status"].eq("PASS").sum()
    )

    total = len(verification_df)

    print("\nCONTEXT EVALUATION SUMMARY")
    print("=" * 70)

    columns = [
        "case",
        "queries",
        "selected_historical_cases",
        "selected_knowledge_documents",
        "input_kb",
        "output_kb",
        "file_reduction_pct",
        "compact_reduction_pct",
        "latency_ms",
    ]

    print(
        summary_df[columns].to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}",
        )
    )

    print("\nAGGREGATE RESULTS")
    print("=" * 70)

    print(f"Cases evaluated: {len(summary_df)}")

    print(
        "Mean file size reduction: "
        f"{summary_df['file_reduction_pct'].mean():.2f}%"
    )

    print(
        "Mean compact JSON reduction: "
        f"{summary_df['compact_reduction_pct'].mean():.2f}%"
    )

    print(
        "Mean compact JSON characters: "
        f"{summary_df['compact_characters'].mean():.2f}"
    )

    print(
        "Mean generation latency: "
        f"{summary_df['latency_ms'].mean():.4f} ms"
    )

    print(
        "Maximum generation latency: "
        f"{summary_df['latency_ms'].max():.4f} ms"
    )

    print(
        f"Total verification checks: {passed}/{total}"
    )

    print(
        f"Total execution time: "
        f"{perf_counter() - start:.4f} s"
    )

    print("Generated context files: 4")
    print("Generated CSV files: 2")
    print("Model modification: No")
    print("Index modification: No")
    print("LLM used: No")

    print("\n[PASS] Context evaluation completed.")


if __name__ == "__main__":

    main()
