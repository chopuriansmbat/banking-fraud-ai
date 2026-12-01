import json

from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from src.rag.historical_retriever import (
    HistoricalRetriever,
    json_value,
)


ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "data"

SHAP_DIR = ROOT / "results" / "shap_v2" / "local"

RESULTS_DIR = ROOT / "results" / "rag"

HISTORICAL_DIR = RESULTS_DIR / "historical_cases"


def load_queries():

    raw = pd.read_csv(
        DATA_DIR / "fraudTrain.csv",
        usecols=[
            "trans_date_trans_time",
            "amt",
            "category",
            "is_fraud",
        ],
        parse_dates=[
            "trans_date_trans_time"
        ],
    )

    raw = raw.sort_values(
        "trans_date_trans_time",
        kind="stable",
    ).reset_index(drop=True)

    cases = pd.read_csv(
        SHAP_DIR / "local_cases_summary.csv"
    )

    features = pd.read_csv(
        SHAP_DIR / "local_case_features.csv",
        index_col="validation_index",
    )

    assert len(cases) == 4

    assert len(features) == 4

    assert features.index.is_unique

    assert cases["Validation_Index"].is_unique

    assert set(cases["Case"]) == {
        "TP", "TN", "FP", "FN"
    }

    assert set(
        cases["Validation_Index"]
    ) == set(features.index)

    queries = []

    for position, (_, case) in enumerate(
        cases.iterrows(),
        start=1,
    ):

        idx = int(
            case["Validation_Index"]
        )

        raw_row = raw.loc[idx]

        query = features.loc[[idx]].copy()

        feature = query.iloc[0]

        timestamp = raw_row[
            "trans_date_trans_time"
        ]

        assert np.isclose(
            raw_row["amt"],
            feature["amt"],
            atol=1e-8,
            rtol=0,
        )

        assert (
            raw_row["category"]
            == feature["category"]
        )

        assert (
            timestamp.hour
            == feature["hour"]
        )

        assert (
            raw_row["is_fraud"]
            == case["Actual_Label"]
        )

        queries.append(
            {
                "case": case["Case"],
                "case_id": (
                    f"CASE-{position:03d}"
                ),
                "validation_index": idx,
                "transaction_time": timestamp,
                "features": query,
                "actual_label": int(
                    case["Actual_Label"]
                ),
                "predicted_label": int(
                    case["Predicted_Label"]
                ),
                "fraud_score": float(
                    case["Fraud_Score"]
                ),
            }
        )

    print(
        "[PASS] All query transactions aligned"
    )

    return queries


def verify_distances(
    retriever,
    query,
    neighbors,
):

    if not neighbors:
        return False

    ids = [
        item["historical_id"]
        for item in neighbors
    ]

    historical_rows = (
        retriever.metadata.loc[ids]
    )

    query_vector = (
        retriever.prepare_query(query)
        .astype(np.float64)
    )

    historical_vectors = (
        retriever.preprocessor.transform(
            prepare_historical_rows(
                historical_rows
            )
        )
    )

    historical_vectors = np.asarray(
        historical_vectors,
        dtype=np.float32,
    ).astype(np.float64)

    calculated_distances = np.sum(
        (
            historical_vectors
            - query_vector
        ) ** 2,
        axis=1,
    )

    stored_distances = np.array(
        [
            item["squared_l2_distance"]
            for item in neighbors
        ],
        dtype=np.float64,
    )

    return np.allclose(
        calculated_distances,
        stored_distances,
        atol=1e-4,
        rtol=1e-5,
    )


def prepare_historical_rows(data):

    from src.rag.build_history import (
        prepare_retrieval_features,
    )

    return prepare_retrieval_features(
        data
    )


def verify_metadata(
    retriever,
    neighbors,
):

    for item in neighbors:

        row = retriever.metadata.loc[
            item["historical_id"]
        ]

        expected_label = (
            "fraud"
            if int(row["historical_label"]) == 1
            else "legitimate"
        )

        if (
            item["historical_label"]
            != expected_label
        ):
            return False

        if (
            item["transaction_time"]
            != row[
                "trans_date_trans_time"
            ].isoformat()
        ):
            return False

        for feature in retriever.features:

            expected = json_value(
                row[feature]
            )

            actual = item[
                "features"
            ][feature]

            if expected != actual:
                return False

    return True


def verify_repeatability(
    first,
    second,
):

    for group in [
        "all",
        "fraud",
        "legitimate",
    ]:

        a = first["similar_cases"][group]

        b = second["similar_cases"][group]

        ids_a = [
            item["historical_id"]
            for item in a
        ]

        ids_b = [
            item["historical_id"]
            for item in b
        ]

        if ids_a != ids_b:
            return False

        distances_a = [
            item["squared_l2_distance"]
            for item in a
        ]

        distances_b = [
            item["squared_l2_distance"]
            for item in b
        ]

        if not np.allclose(
            distances_a,
            distances_b,
            atol=1e-6,
            rtol=1e-6,
        ):
            return False

    return True


def collect_keys(value):

    keys = set()

    if isinstance(value, dict):

        for key, item in value.items():

            keys.add(str(key).lower())

            keys.update(
                collect_keys(item)
            )

    elif isinstance(value, list):

        for item in value:

            keys.update(
                collect_keys(item)
            )

    return keys


def verify_evidence(
    retriever,
    query,
    evidence,
    repeated,
):

    groups = evidence["similar_cases"]

    combined = (
        groups["all"]
        + groups["fraud"]
        + groups["legitimate"]
    )

    timestamp = query[
        "transaction_time"
    ]

    forbidden_keys = {
        "actual_label",
        "predicted_label",
        "is_fraud",
        "cc_num",
        "trans_num",
        "first",
        "last",
        "street",
        "dob",
        "age",
        "gender",
    }

    unique_ids = {
        item["historical_id"]
        for item in combined
    }

    checks = {
        "All result count": (
            len(groups["all"]) == 5
        ),

        "Fraud result count": (
            len(groups["fraud"]) == 3
        ),

        "Legitimate result count": (
            len(groups["legitimate"]) == 3
        ),

        "Fraud label consistency": all(
            item["historical_label"]
            == "fraud"
            for item in groups["fraud"]
        ),

        "Legitimate label consistency": all(
            item["historical_label"]
            == "legitimate"
            for item in groups["legitimate"]
        ),

        "Strict historical timestamps": all(
            pd.Timestamp(
                item["transaction_time"]
            ) < timestamp
            for item in combined
        ),

        "Valid historical IDs": all(
            item["historical_id"]
            in retriever.metadata.index
            for item in combined
        ),

        "Unique IDs within groups": all(
            len({
                item["historical_id"]
                for item in items
            }) == len(items)
            for items in groups.values()
        ),

        "Finite nonnegative distances": all(
            np.isfinite(
                item["squared_l2_distance"]
            )
            and item["squared_l2_distance"] >= 0
            for item in combined
        ),

        "Sorted distances": all(
            np.all(
                np.diff([
                    item["squared_l2_distance"]
                    for item in items
                ]) >= -1e-6
            )
            for items in groups.values()
        ),

        "Distance reconstruction": (
            verify_distances(
                retriever,
                query["features"],
                combined,
            )
        ),

        "Metadata consistency": (
            verify_metadata(
                retriever,
                combined,
            )
        ),

        "Repeatable retrieval": (
            verify_repeatability(
                evidence,
                repeated,
            )
        ),

        "Unique case count": (
            evidence["retrieval_summary"][
                "unique_historical_cases"
            ] == len(unique_ids)
        ),

        "Overlap count": (
            evidence["retrieval_summary"][
                "overlapping_results"
            ] == len(combined) - len(unique_ids)
        ),

        "Sensitive data exclusion": (
            not forbidden_keys.intersection(
                collect_keys(evidence)
            )
        ),

        "Correct case ID": (
            evidence["case_id"]
            == query["case_id"]
        ),

        "Query timestamp consistency": (
            pd.Timestamp(
                evidence["query_time"]
            ) == timestamp
        ),

        "Correct vector dimension": (
            evidence["vector_dimension"]
            == retriever.dimension
        ),

        "Query feature consistency": all(
            evidence["query_features"][feature]
            == json_value(
                query["features"].iloc[0][feature]
            )
            for feature in retriever.features
        ),
    }

    json.dumps(
        evidence,
        allow_nan=False,
    )

    checks["Strict JSON compatibility"] = True

    return checks


def print_neighbors(evidence):

    for group, neighbors in (
        evidence["similar_cases"].items()
    ):

        print(
            f"\n{group.upper()} INDEX"
        )

        rows = []

        for item in neighbors:

            features = item["features"]

            rows.append(
                {
                    "Rank": item["rank"],
                    "ID": item["historical_id"],
                    "Label": item["historical_label"],
                    "Amount": features["amt"],
                    "Category": features["category"],
                    "Hour": features["hour"],
                    "Tx_24h": features[
                        "tx_count_last_24h"
                    ],
                    "Amount_24h": features[
                        "amount_sum_last_24h"
                    ],
                    "Distance": item[
                        "euclidean_distance"
                    ],
                }
            )

        print(
            pd.DataFrame(rows).to_string(
                index=False,
                float_format=lambda x: (
                    f"{x:.4f}"
                ),
            )
        )


def expect_rejection(function):

    try:

        function()

    except (ValueError, TypeError):

        return True

    return False


def verify_invalid_inputs(
    retriever,
    query,
):

    features = query["features"]

    timestamp = query["transaction_time"]

    wrong_hour = features.copy()

    wrong_hour["hour"] = (
        timestamp.hour + 1
    ) % 24

    invalid_amount = features.copy()

    invalid_amount["amt"] = -100

    unknown_category = features.copy()

    unknown_category["category"] = (
        "unknown_category"
    )

    infinite_value = features.copy()

    infinite_value["amount_zscore"] = np.inf

    checks = {
        "Pre-cutoff query rejected": (
            expect_rejection(
                lambda: retriever.retrieve(
                    features,
                    retriever.historical_end,
                )
            )
        ),

        "Missing timestamp rejected": (
            expect_rejection(
                lambda: retriever.retrieve(
                    features,
                    pd.NaT,
                )
            )
        ),

        "Wrong query hour rejected": (
            expect_rejection(
                lambda: retriever.retrieve(
                    wrong_hour,
                    timestamp,
                )
            )
        ),

        "Missing feature rejected": (
            expect_rejection(
                lambda: retriever.retrieve(
                    features.drop(
                        columns=["amt"]
                    ),
                    timestamp,
                )
            )
        ),

        "Negative amount rejected": (
            expect_rejection(
                lambda: retriever.retrieve(
                    invalid_amount,
                    timestamp,
                )
            )
        ),

        "Unknown category rejected": (
            expect_rejection(
                lambda: retriever.retrieve(
                    unknown_category,
                    timestamp,
                )
            )
        ),

        "Multiple transactions rejected": (
            expect_rejection(
                lambda: retriever.retrieve(
                    pd.concat(
                        [features, features]
                    ),
                    timestamp,
                )
            )
        ),

        "Invalid top-k rejected": (
            expect_rejection(
                lambda: retriever.retrieve(
                    features,
                    timestamp,
                    top_k_all=0,
                )
            )
        ),

        "Infinite feature rejected": (
            expect_rejection(
                lambda: retriever.retrieve(
                    infinite_value,
                    timestamp,
                )
            )
        ),
    }

    return checks


def main():

    start_time = perf_counter()

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    HISTORICAL_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("=" * 65)
    print("HISTORICAL RETRIEVAL EVALUATION")
    print("=" * 65)

    queries = load_queries()

    retriever = HistoricalRetriever()

    print(
        f"Database load time: "
        f"{retriever.load_time:.3f} s"
    )

    verification = []

    summary = []

    all_results = []

    for query in queries:

        case = query["case"]

        print("\n" + "=" * 65)
        print(
            f"CASE: {case} | "
            f"{query['case_id']}"
        )
        print("=" * 65)

        evidence = retriever.retrieve(
            data=query["features"],
            transaction_time=query[
                "transaction_time"
            ],
            case_id=query["case_id"],
        )

        repeated = retriever.retrieve(
            data=query["features"],
            transaction_time=query[
                "transaction_time"
            ],
            case_id=query["case_id"],
        )

        checks = verify_evidence(
            retriever,
            query,
            evidence,
            repeated,
        )

        output_path = (
            HISTORICAL_DIR
            / f"{case}_historical.json"
        )

        retriever.save(
            evidence,
            output_path,
        )

        with output_path.open(
            "r",
            encoding="utf-8",
        ) as file:

            restored = json.load(file)

        checks["JSON round trip"] = (
            restored == evidence
        )

        checks["Nonempty output file"] = (
            output_path.stat().st_size > 0
        )

        print(
            f"Transaction time: "
            f"{query['transaction_time']}"
        )

        print(
            f"Amount: "
            f"${query['features'].iloc[0]['amt']:.2f}"
        )

        print(
            f"Model score: "
            f"{query['fraud_score']:.8f}"
        )

        print_neighbors(evidence)

        groups = evidence[
            "similar_cases"
        ]

        stats = evidence[
            "retrieval_summary"
        ]

        nearest_fraud = groups[
            "fraud"
        ][0]["euclidean_distance"]

        nearest_legitimate = groups[
            "legitimate"
        ][0]["euclidean_distance"]

        print("\nRETRIEVAL SUMMARY")

        print(
            f"Total retrieved: "
            f"{stats['total_retrieved']}"
        )

        print(
            f"Unique historical cases: "
            f"{stats['unique_historical_cases']}"
        )

        print(
            f"Nearest fraud distance: "
            f"{nearest_fraud:.6f}"
        )

        print(
            f"Nearest legitimate distance: "
            f"{nearest_legitimate:.6f}"
        )

        print(
            f"Retrieval time: "
            f"{stats['retrieval_time_ms']:.3f} ms"
        )

        print("\nVERIFICATION")

        for name, passed in checks.items():

            passed = bool(passed)

            verification.append(
                {
                    "Case": case,
                    "Check": name,
                    "Passed": passed,
                }
            )

            print(
                f"[{'PASS' if passed else 'FAIL'}] "
                f"{name}"
            )

        passed_count = sum(
            bool(value)
            for value in checks.values()
        )

        print(
            f"\nVerification: "
            f"{passed_count}/{len(checks)}"
        )

        assert all(checks.values()), (
            f"Verification failed: {case}"
        )

        summary.append(
            {
                "Case": case,
                "Case_ID": query["case_id"],
                "Actual_Label": query[
                    "actual_label"
                ],
                "Predicted_Label": query[
                    "predicted_label"
                ],
                "Fraud_Score": query[
                    "fraud_score"
                ],
                "Amount": query[
                    "features"
                ].iloc[0]["amt"],
                "All_Fraud_Count": sum(
                    item["historical_label"]
                    == "fraud"
                    for item in groups["all"]
                ),
                "All_Legitimate_Count": sum(
                    item["historical_label"]
                    == "legitimate"
                    for item in groups["all"]
                ),
                "Nearest_Fraud_Distance": (
                    nearest_fraud
                ),
                "Nearest_Legitimate_Distance": (
                    nearest_legitimate
                ),
                "Unique_Historical_Cases": (
                    stats[
                        "unique_historical_cases"
                    ]
                ),
                "Retrieval_Time_ms": (
                    stats["retrieval_time_ms"]
                ),
                "Passed_Checks": passed_count,
                "Total_Checks": len(checks),
            }
        )

        for group, items in groups.items():

            for item in items:

                all_results.append(
                    {
                        "Case": case,
                        "Case_ID": query["case_id"],
                        "Index": group,
                        "Rank": item["rank"],
                        "Historical_ID": item[
                            "historical_id"
                        ],
                        "Transaction_Time": item[
                            "transaction_time"
                        ],
                        "Historical_Label": item[
                            "historical_label"
                        ],
                        "Euclidean_Distance": item[
                            "euclidean_distance"
                        ],
                        **item["features"],
                    }
                )

    print("\n" + "=" * 65)
    print("INVALID INPUT VERIFICATION")
    print("=" * 65)

    invalid_checks = verify_invalid_inputs(
        retriever,
        queries[0],
    )

    for name, passed in (
        invalid_checks.items()
    ):

        verification.append(
            {
                "Case": "Invalid_Input",
                "Check": name,
                "Passed": bool(passed),
            }
        )

        print(
            f"[{'PASS' if passed else 'FAIL'}] "
            f"{name}"
        )

    assert all(invalid_checks.values())

    summary_df = pd.DataFrame(summary)

    verification_df = pd.DataFrame(
        verification
    )

    results_df = pd.DataFrame(
        all_results
    )

    summary_df.to_csv(
        RESULTS_DIR
        / "historical_retrieval_summary.csv",
        index=False,
    )

    verification_df.to_csv(
        RESULTS_DIR
        / "historical_retrieval_verification.csv",
        index=False,
    )

    results_df.to_csv(
        RESULTS_DIR
        / "historical_retrieved_cases.csv",
        index=False,
    )

    print("\n" + "=" * 65)
    print("FINAL RETRIEVAL SUMMARY")
    print("=" * 65)

    print(
        summary_df.to_string(
            index=False
        )
    )

    print(
        f"\nTotal retrieved records: "
        f"{len(results_df)}"
    )

    print(
        f"Mean retrieval time: "
        f"{summary_df['Retrieval_Time_ms'].mean():.3f} ms"
    )

    print(
        f"Verification: "
        f"{verification_df['Passed'].sum()}"
        f"/{len(verification_df)}"
    )

    assert len(results_df) == 44

    assert verification_df[
        "Passed"
    ].all()

    print(
        f"Total execution time: "
        f"{perf_counter() - start_time:.2f} s"
    )

    print(
        "[PASS] Historical retrieval evaluation "
        "completed successfully"
    )

    print(
        "[PASS] Independent test dataset not used"
    )


if __name__ == "__main__":

    main()