
import copy
import json
from collections import Counter
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from src.evidence.evidence_builder import EvidenceBuilder

from src.evidence.test_evidence import (
    verify_reference,
    collect_keys,
)

from src.rag.test_rag import load_queries
from src.rag.hybrid_retriever import HybridRetriever


ROOT = Path(__file__).resolve().parents[2]

RESULTS_DIR = ROOT / "results" / "rag"

OUTPUT_DIR = RESULTS_DIR / "hybrid_cases"

SUMMARY_PATH = (
    ROOT / "results" / "shap_v2" / "local"
    / "local_cases_summary.csv"
)


FORBIDDEN_KEYS = {
    "actual_label",
    "is_fraud",
    "cc_num",
    "card_number",
    "first",
    "last",
    "first_name",
    "last_name",
    "street",
    "address",
    "dob",
    "trans_num",
    "age",
    "gender",
    "cvv",
    "cvc",
}


def load_json(path):
    with path.open(encoding="utf-8") as file:
        return json.load(file)


def expect_error(function):
    try:
        function()
    except ValueError:
        return True

    return False


def verify_provenance(context):

    expected = Counter()

    for item in context["knowledge_retrieval_audit"]:

        query_id = item["query_id"]

        for scope, ids in item[
            "retrieved_document_ids"
        ].items():

            for rank, document_id in enumerate(
                ids,
                start=1,
            ):

                expected[
                    (
                        document_id,
                        query_id,
                        scope,
                        rank,
                    )
                ] += 1

    observed = Counter()

    for document in context[
        "knowledge_context"
    ]["documents"]:

        for reference in document[
            "retrieval_references"
        ]:

            observed[
                (
                    document["document_id"],
                    reference["query_id"],
                    reference["scope"],
                    reference["rank"],
                )
            ] += 1

    return expected == observed


def verify_historical_context(
    historical,
    transaction_time,
):

    groups = historical["similar_cases"]

    neighbors = [
        item
        for group in groups.values()
        for item in group
    ]

    query_time = pd.Timestamp(transaction_time)

    return {
        "Historical result counts": (
            len(groups["all"]) == 5
            and len(groups["fraud"]) == 3
            and len(groups["legitimate"]) == 3
        ),

        "Historical chronology preserved": all(
            pd.Timestamp(item["transaction_time"])
            < query_time
            for item in neighbors
        ),

        "Historical fraud labels valid": all(
            item["historical_label"] == "fraud"
            for item in groups["fraud"]
        ),

        "Historical legitimate labels valid": all(
            item["historical_label"] == "legitimate"
            for item in groups["legitimate"]
        ),

        "Historical distances valid": all(
            np.isfinite(item["squared_l2_distance"])
            and item["squared_l2_distance"] >= 0
            for item in neighbors
        ),

        "Historical unique count correct": (
            len({
                item["historical_id"]
                for item in neighbors
            })
            == historical["retrieval_summary"][
                "unique_historical_cases"
            ]
        ),
    }


def main():

    total_start = perf_counter()

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    verification = []
    summaries = []
    knowledge_rows = []
    query_rows = []

    def check(case, name, passed):

        passed = bool(passed)

        verification.append({
            "case": case,
            "check": name,
            "status": "PASS" if passed else "FAIL",
        })

        status = "PASS" if passed else "FAIL"

        print(f"[{status}] {name}")

    print("\nHYBRID RAG END-TO-END VERIFICATION")
    print("=" * 70)

    data_start = perf_counter()

    queries = load_queries()

    references = pd.read_csv(
        SUMMARY_PATH
    ).set_index("Validation_Index")

    data_loading_time = (
        perf_counter() - data_start
    )

    print(
        f"Reference data loading: "
        f"{data_loading_time:.4f} s"
    )

    print("\nSYSTEM INITIALIZATION")
    print("=" * 70)

    initialization_start = perf_counter()

    evidence_builder = EvidenceBuilder()

    retriever = HybridRetriever()

    initialization_time = (
        perf_counter() - initialization_start
    )

    print(
        f"Initialization time: "
        f"{initialization_time:.4f} s"
    )

    print(
        f"Hybrid retriever loading: "
        f"{retriever.load_time:.4f} s"
    )

    contexts = {}

    for query in queries:

        case = query["case"]
        case_id = query["case_id"]

        features = query["features"]

        original_features = features.copy(
            deep=True
        )

        reference = references.loc[
            query["validation_index"]
        ]

        print(f"\nCASE: {case}")
        print("=" * 70)

        print(f"Case ID: {case_id}")

        print(
            f"Transaction time: "
            f"{query['transaction_time']}"
        )

        pipeline_start = perf_counter()

        evidence_start = perf_counter()

        evidence = evidence_builder.build(
            data=features,
            case_id=case_id,
            top_k=5,
        )

        evidence_time_ms = (
            perf_counter() - evidence_start
        ) * 1000

        context = retriever.retrieve(
            data=features,
            transaction_time=query[
                "transaction_time"
            ],
            evidence=evidence,
        )

        pipeline_time_ms = (
            perf_counter() - pipeline_start
        ) * 1000

        contexts[case] = context

        prediction = context[
            "evidence"
        ]["model_prediction"]

        summary = context["retrieval_summary"]

        documents = context[
            "knowledge_context"
        ]["documents"]

        generated = context[
            "generated_queries"
        ]["queries"]

        historical = context[
            "historical_context"
        ]

        print(
            f"Amount: "
            f"${evidence['transaction']['amount']:.2f}"
        )

        print(
            f"Fraud score: "
            f"{prediction['fraud_score']:.8f}"
        )

        print(
            f"Threshold: "
            f"{prediction['threshold']:.8f}"
        )

        print(
            f"Decision: "
            f"{prediction['decision']}"
        )

        print("\nGENERATED QUERIES")

        for item in generated:

            print(
                f"  {item['query_id']} | "
                f"{item['topic']}"
            )

        print("\nTOP KNOWLEDGE DOCUMENTS")

        for item in documents[:5]:

            print(
                f"  {item['document_id']} | "
                f"{item['best_similarity_score']:.4f} | "
                f"{item['title']}"
            )

        print("\nREFERENCE EVIDENCE CHECKS")

        for name, passed in verify_reference(
            evidence,
            reference,
        ).items():

            check(case, name, passed)

        print("\nHYBRID CONTEXT CHECKS")

        for name, passed in context[
            "validation"
        ]["checks"].items():

            check(case, name, passed)

        print("\nHISTORICAL CONTEXT CHECKS")

        for name, passed in verify_historical_context(
            historical,
            query["transaction_time"],
        ).items():

            check(case, name, passed)

        print("\nADDITIONAL INTEGRATION CHECKS")

        check(
            case,
            "No forbidden context fields",
            not collect_keys(context).intersection(
                FORBIDDEN_KEYS
            ),
        )

        check(
            case,
            "Model evidence preserved",
            context["evidence"] == evidence,
        )

        check(
            case,
            "Input features unchanged",
            features.equals(original_features),
        )

        check(
            case,
            "Transaction timestamp preserved",
            pd.Timestamp(
                context["transaction_time"]
            )
            == pd.Timestamp(
                query["transaction_time"]
            ),
        )

        check(
            case,
            "Complete retrieval provenance",
            verify_provenance(context),
        )

        check(
            case,
            "Expected raw knowledge count",
            summary["raw_knowledge_results"]
            == len(generated) * 11,
        )

        check(
            case,
            "Knowledge ranks sequential",
            [
                item["merged_rank"]
                for item in documents
            ]
            == list(
                range(1, len(documents) + 1)
            ),
        )

        scores = [
            item["best_similarity_score"]
            for item in documents
        ]

        check(
            case,
            "Knowledge ranking preserved",
            scores == sorted(
                scores,
                reverse=True,
            ),
        )

        check(
            case,
            "Best similarity scores correct",
            all(
                np.isclose(
                    item["best_similarity_score"],
                    max(
                        reference["similarity_score"]
                        for reference in item[
                            "retrieval_references"
                        ]
                    ),
                    atol=1e-12,
                    rtol=0,
                )
                for item in documents
            ),
        )

        check(
            case,
            "Matched query counts correct",
            all(
                item["matched_query_count"]
                == len({
                    reference["query_id"]
                    for reference in item[
                        "retrieval_references"
                    ]
                })
                for item in documents
            ),
        )

        check(
            case,
            "Both knowledge types available",
            summary["source_based_documents"] > 0
            and summary["project_derived_documents"] > 0,
        )

        check(
            case,
            "Valid pipeline latency",
            np.isfinite(pipeline_time_ms)
            and pipeline_time_ms > 0,
        )

        output_path = (
            OUTPUT_DIR / f"{case}_hybrid.json"
        )

        retriever.save(
            context,
            output_path,
        )

        check(
            case,
            "Hybrid JSON round-trip",
            load_json(output_path) == context,
        )

        raw_count = summary[
            "raw_knowledge_results"
        ]

        unique_count = summary[
            "unique_knowledge_documents"
        ]

        reduction_pct = (
            (raw_count - unique_count)
            / raw_count * 100
        )

        summaries.append({
            "case": case,
            "case_id": case_id,
            "amount": evidence["transaction"]["amount"],
            "fraud_score": prediction["fraud_score"],
            "threshold": prediction["threshold"],
            "decision": prediction["decision"],
            "generated_queries": len(generated),
            "historical_results":
                summary["historical_results"],
            "unique_historical_cases":
                summary["unique_historical_cases"],
            "raw_knowledge_results": raw_count,
            "unique_knowledge_documents": unique_count,
            "duplicates_removed":
                raw_count - unique_count,
            "deduplication_pct": reduction_pct,
            "source_based_documents":
                summary["source_based_documents"],
            "project_derived_documents":
                summary["project_derived_documents"],
            "evidence_ms": evidence_time_ms,
            "historical_retrieval_ms":
                summary["historical_retrieval_ms"],
            "query_generation_ms":
                summary["query_generation_ms"],
            "knowledge_retrieval_ms":
                summary["knowledge_retrieval_ms"],
            "deduplication_ms":
                summary["deduplication_ms"],
            "pipeline_ms": pipeline_time_ms,
            "context_size_kb":
                output_path.stat().st_size / 1024,
        })

        for document in documents:

            knowledge_rows.append({
                "case": case,
                "case_id": case_id,
                "rank": document["merged_rank"],
                "document_id": document["document_id"],
                "title": document["title"],
                "knowledge_type":
                    document["knowledge_type"],
                "best_similarity_score":
                    document["best_similarity_score"],
                "retrieval_count":
                    document["retrieval_count"],
                "matched_query_count":
                    document["matched_query_count"],
                "matched_topics": "|".join(
                    document["matched_topics"]
                ),
            })

        for item in context[
            "knowledge_retrieval_audit"
        ]:

            groups = item[
                "retrieved_document_ids"
            ]

            query_rows.append({
                "case": case,
                "case_id": case_id,
                "query_id": item["query_id"],
                "topic": item["topic"],
                "query": item["query"],
                "top_all_document":
                    groups["all"][0],
                "all_documents":
                    "|".join(groups["all"]),
                "source_documents":
                    "|".join(groups["source_based"]),
                "playbook_documents":
                    "|".join(groups["project_derived"]),
            })

        print("\nCASE PERFORMANCE")

        print(
            f"Evidence generation: "
            f"{evidence_time_ms:.4f} ms"
        )

        print(
            f"Historical retrieval: "
            f"{summary['historical_retrieval_ms']:.4f} ms"
        )

        print(
            f"Knowledge retrieval: "
            f"{summary['knowledge_retrieval_ms']:.4f} ms"
        )

        print(
            f"End-to-end pipeline: "
            f"{pipeline_time_ms:.4f} ms"
        )

        print(
            f"Knowledge documents: "
            f"{raw_count} -> {unique_count}"
        )

        print(
            f"Deduplication: "
            f"{reduction_pct:.2f}%"
        )

        print(f"[SAVED] {output_path.name}")

    print("\nINVALID CONTEXT TESTS")
    print("=" * 70)

    original = contexts["FP"]

    modified = copy.deepcopy(original)

    modified["case_id"] = "INVALID-CASE"

    check(
        "Invalid",
        "Mismatched case rejected",
        expect_error(
            lambda: retriever.validate_context(
                modified
            )
        ),
    )

    modified = copy.deepcopy(original)

    modified["generated_queries"][
        "model_decision"
    ] = "Not flagged"

    check(
        "Invalid",
        "Modified model decision rejected",
        expect_error(
            lambda: retriever.validate_context(
                modified
            )
        ),
    )

    modified = copy.deepcopy(original)

    documents = modified[
        "knowledge_context"
    ]["documents"]

    documents.append(
        copy.deepcopy(documents[0])
    )

    check(
        "Invalid",
        "Duplicate knowledge document rejected",
        expect_error(
            lambda: retriever.validate_context(
                modified
            )
        ),
    )

    modified = copy.deepcopy(original)

    modified["knowledge_context"][
        "documents"
    ][0]["best_similarity_score"] = 2.0

    check(
        "Invalid",
        "Invalid similarity rejected",
        expect_error(
            lambda: retriever.validate_context(
                modified
            )
        ),
    )

    modified = copy.deepcopy(original)

    modified["retrieval_summary"][
        "raw_knowledge_results"
    ] += 1

    check(
        "Invalid",
        "Incorrect retrieval count rejected",
        expect_error(
            lambda: retriever.validate_context(
                modified
            )
        ),
    )

    modified = copy.deepcopy(original)

    modified["knowledge_context"][
        "documents"
    ][0]["matched_query_ids"].append(
        "INVALID-QUERY"
    )

    check(
        "Invalid",
        "Invalid query reference rejected",
        expect_error(
            lambda: retriever.validate_context(
                modified
            )
        ),
    )

    verification_df = pd.DataFrame(
        verification
    )

    summary_df = pd.DataFrame(summaries)

    knowledge_df = pd.DataFrame(
        knowledge_rows
    )

    queries_df = pd.DataFrame(query_rows)

    outputs = {
        "hybrid_verification.csv":
            verification_df,
        "hybrid_summary.csv":
            summary_df,
        "hybrid_knowledge_documents.csv":
            knowledge_df,
        "hybrid_query_results.csv":
            queries_df,
    }

    for filename, frame in outputs.items():

        frame.to_csv(
            RESULTS_DIR / filename,
            index=False,
            encoding="utf-8-sig",
        )

    print("\nHYBRID RETRIEVAL SUMMARY")
    print("=" * 70)

    print(
        summary_df[[
            "case",
            "generated_queries",
            "raw_knowledge_results",
            "unique_knowledge_documents",
            "duplicates_removed",
            "deduplication_pct",
        ]].round(4).to_string(index=False)
    )

    print("\nPIPELINE PERFORMANCE")
    print("=" * 70)

    print(
        summary_df[[
            "case",
            "evidence_ms",
            "historical_retrieval_ms",
            "query_generation_ms",
            "knowledge_retrieval_ms",
            "deduplication_ms",
            "pipeline_ms",
            "context_size_kb",
        ]].round(4).to_string(index=False)
    )

    passed = int(
        (
            verification_df["status"] == "PASS"
        ).sum()
    )

    failed = verification_df[
        verification_df["status"] == "FAIL"
    ]

    raw_total = int(
        summary_df[
            "raw_knowledge_results"
        ].sum()
    )

    unique_total = int(
        summary_df[
            "unique_knowledge_documents"
        ].sum()
    )

    print("\nFINAL VERIFICATION STATUS")
    print("=" * 70)

    print(f"Cases evaluated: {len(queries)}")

    print(
        f"Total checks: {len(verification_df)}"
    )

    print(f"Passed checks: {passed}")
    print(f"Failed checks: {len(failed)}")

    print(
        f"Generated queries: "
        f"{summary_df['generated_queries'].sum()}"
    )

    print(
        f"Raw knowledge results: {raw_total}"
    )

    print(
        f"Unique documents summed across cases: "
        f"{unique_total}"
    )

    print(
        f"Duplicate occurrences removed: "
        f"{raw_total - unique_total}"
    )

    print(
        f"Overall deduplication: "
        f"{(raw_total - unique_total) / raw_total * 100:.2f}%"
    )

    print(
        f"Mean pipeline latency: "
        f"{summary_df['pipeline_ms'].mean():.4f} ms"
    )

    print(
        f"Maximum pipeline latency: "
        f"{summary_df['pipeline_ms'].max():.4f} ms"
    )

    print(
        f"Initialization time: "
        f"{initialization_time:.4f} s"
    )

    print(
        f"Total execution time: "
        f"{perf_counter() - total_start:.4f} s"
    )

    print("Output files: 8")
    print("Model modification: No")
    print("Index modification: No")
    print("Independent test used: No")
    print("LLM used: No")

    if not failed.empty:

        print("\nFAILED CHECKS")

        print(
            failed.to_string(index=False)
        )

        raise AssertionError(
            "Hybrid RAG verification failed."
        )

    print(
        "\n[PASS] Hybrid RAG end-to-end "
        "verification completed."
    )


if __name__ == "__main__":
    main()
