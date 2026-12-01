
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from src.rag.knowledge_retriever import KnowledgeRetriever


ROOT = Path(__file__).resolve().parents[2]

EVALUATION_PATH = (
    ROOT / "knowledge_base" / "evaluation"
    / "knowledge_evaluation.json"
)

INDEX_DIR = ROOT / "indexes" / "knowledge"
RESULTS_DIR = ROOT / "results" / "rag"

K_VALUES = (1, 3, 5)

GROUPS = {
    "source_based": 18,
    "project_derived": 12,
    "combined": 3,
    "out_of_domain": 3,
}


def load_evaluation():
    with EVALUATION_PATH.open(encoding="utf-8") as file:
        queries = json.load(file)

    with (INDEX_DIR / "metadata.json").open(
        encoding="utf-8"
    ) as file:
        metadata = json.load(file)

    document_ids = {
        item["document_id"] for item in metadata
    }

    referenced_ids = {
        document_id
        for item in queries
        for document_id in item["relevant_ids"]
    }

    group_counts = (
        pd.Series([q["group"] for q in queries])
        .value_counts()
        .to_dict()
    )

    checks = {
        "Query count": len(queries) == 36,

        "Unique query IDs":
            len({q["query_id"] for q in queries})
            == len(queries),

        "Expected groups": group_counts == GROUPS,

        "Valid document references":
            referenced_ids.issubset(document_ids),

        "Nonempty query text":
            all(q["query"].strip() for q in queries),

        "Valid relevance labels":
            all(
                bool(q["relevant_ids"])
                == (q["group"] != "out_of_domain")
                for q in queries
            ),

        "Unique relevance labels":
            all(
                len(q["relevant_ids"])
                == len(set(q["relevant_ids"]))
                for q in queries
            ),

        "Correct document types":
            all(
                all(
                    doc.startswith("KN-")
                    for doc in q["relevant_ids"]
                )
                if q["group"] == "source_based"
                else all(
                    doc.startswith("PB-")
                    for doc in q["relevant_ids"]
                )
                if q["group"] == "project_derived"
                else True
                for q in queries
            ),
    }

    print("\nEVALUATION DATASET VALIDATION")
    print("=" * 65)

    for name, passed in checks.items():
        status = "PASS" if passed else "FAIL"
        print(f"[{status}] {name}")

    if not all(checks.values()):
        raise ValueError("Evaluation dataset validation failed.")

    print(f"\nChecks: {sum(checks.values())}/{len(checks)}")
    print(f"Queries: {len(queries)}")
    print(f"Referenced documents: {len(referenced_ids)}")
    print(f"Total documents: {len(document_ids)}")

    print(
        "Document coverage: "
        f"{len(referenced_ids) / len(document_ids):.2%}"
    )

    print(
        "Unreferenced documents:",
        sorted(document_ids - referenced_ids)
    )

    return queries


def calculate_metrics(retrieved_ids, relevant_ids, k):
    relevant = set(relevant_ids)
    retrieved = retrieved_ids[:k]

    if not relevant:
        raise ValueError(
            "Ranking metrics require relevant documents."
        )

    relevance = [
        int(document_id in relevant)
        for document_id in retrieved
    ]

    hits = sum(relevance)

    hit = float(hits > 0)

    precision = hits / k
    recall = hits / len(relevant)

    reciprocal_rank = next(
        (
            1.0 / rank
            for rank, value in enumerate(relevance, start=1)
            if value == 1
        ),
        0.0,
    )

    dcg = sum(
        value / math.log2(rank + 1)
        for rank, value in enumerate(relevance, start=1)
    )

    ideal_dcg = sum(
        1.0 / math.log2(rank + 1)
        for rank in range(
            1, min(k, len(relevant)) + 1
        )
    )

    ndcg = dcg / ideal_dcg if ideal_dcg else 0.0

    return {
        f"Hit@{k}": hit,
        f"Precision@{k}": precision,
        f"Recall@{k}": recall,
        f"RR@{k}": reciprocal_rank,
        f"nDCG@{k}": ndcg,
    }


def validate_metrics():
    perfect = calculate_metrics(
        ["A", "B", "C"],
        ["A", "B"],
        3,
    )

    second_rank = calculate_metrics(
        ["B", "A", "C"],
        ["A"],
        3,
    )

    missed = calculate_metrics(
        ["B", "C", "D"],
        ["A"],
        3,
    )

    checks = {
        "Perfect recall":
            np.isclose(perfect["Recall@3"], 1.0),

        "Correct precision":
            np.isclose(perfect["Precision@3"], 2 / 3),

        "Perfect nDCG":
            np.isclose(perfect["nDCG@3"], 1.0),

        "Second-rank reciprocal rank":
            np.isclose(second_rank["RR@3"], 0.5),

        "Missing document metrics":
            all(value == 0 for value in missed.values()),
    }

    print("\nMETRIC VERIFICATION")
    print("=" * 65)

    for name, passed in checks.items():
        status = "PASS" if passed else "FAIL"
        print(f"[{status}] {name}")

    if not all(checks.values()):
        raise ValueError("Metric verification failed.")

    print(f"\nChecks: {sum(checks.values())}/{len(checks)}")


def evaluate_queries(retriever, queries):
    metric_rows = []
    retrieval_rows = []
    query_rows = []

    print("\nKNOWLEDGE RETRIEVAL EVALUATION")
    print("=" * 65)

    # Warm up the embedding model before timing.
    retriever.search(
        "Card payment investigation",
        top_k=5,
        knowledge_type="all",
    )

    for item in queries:
        query_id = item["query_id"]
        group = item["group"]
        query = item["query"]
        relevant_ids = item["relevant_ids"]

        start = perf_counter()

        vector = retriever.encode_query(query)

        embedding_ms = (
            perf_counter() - start
        ) * 1000

        scopes = ["all"]

        if group in ("source_based", "combined"):
            scopes.append("source_based")

        if group in ("project_derived", "combined"):
            scopes.append("project_derived")

        for scope in scopes:
            search_start = perf_counter()

            results = retriever.search_vector(
                vector,
                top_k=5,
                knowledge_type=scope,
            )

            search_ms = (
                perf_counter() - search_start
            ) * 1000

            latency_ms = embedding_ms + search_ms

            retrieved_ids = [
                result["document_id"]
                for result in results
            ]

            scores = [
                float(result["similarity_score"])
                for result in results
            ]

            if len(retrieved_ids) != 5:
                raise ValueError(
                    f"Unexpected result count: {query_id}"
                )

            if len(set(retrieved_ids)) != 5:
                raise ValueError(
                    f"Duplicate results: {query_id}"
                )

            if not all(np.isfinite(scores)):
                raise ValueError(
                    f"Invalid similarity: {query_id}"
                )

            if any(
                scores[i] < scores[i + 1] - 1e-6
                for i in range(len(scores) - 1)
            ):
                raise ValueError(
                    f"Invalid ranking order: {query_id}"
                )

            if scope == "source_based":
                expected = [
                    doc for doc in relevant_ids
                    if doc.startswith("KN-")
                ]

            elif scope == "project_derived":
                expected = [
                    doc for doc in relevant_ids
                    if doc.startswith("PB-")
                ]

            else:
                expected = relevant_ids

            expected_set = set(expected)

            found = [
                doc for doc in retrieved_ids
                if doc in expected_set
            ]

            missing = sorted(
                expected_set - set(retrieved_ids)
            )

            row = {
                "query_id": query_id,
                "group": group,
                "scope": scope,
                "query": query,
                "expected_ids": "|".join(expected),
                "retrieved_ids": "|".join(retrieved_ids),
                "found_ids": "|".join(found),
                "missing_ids": "|".join(missing),
                "top1_document": retrieved_ids[0],
                "top1_similarity": scores[0],
                "top5_mean_similarity": float(
                    np.mean(scores)
                ),
                "embedding_ms": embedding_ms,
                "search_ms": search_ms,
                "latency_ms": latency_ms,
            }

            if expected:
                for k in K_VALUES:
                    row.update(
                        calculate_metrics(
                            retrieved_ids,
                            expected,
                            k,
                        )
                    )

                metric_rows.append(row.copy())

            query_rows.append(row)

            for rank, result in enumerate(
                results, start=1
            ):
                retrieval_rows.append({
                    "query_id": query_id,
                    "group": group,
                    "scope": scope,
                    "rank": rank,
                    "document_id": result["document_id"],
                    "title": result["title"],
                    "similarity_score":
                        result["similarity_score"],
                    "is_relevant":
                        result["document_id"]
                        in expected_set,
                })

            if scope == "all":
                if expected:
                    print(
                        f"{query_id} | {group:<16} | "
                        f"Hit@1: {row['Hit@1']:.0f} | "
                        f"Recall@5: {row['Recall@5']:.3f} | "
                        f"RR@5: {row['RR@5']:.3f} | "
                        f"Top-1: {scores[0]:.4f} | "
                        f"{latency_ms:.2f} ms"
                    )
                else:
                    print(
                        f"{query_id} | {group:<16} | "
                        f"Top-1: {scores[0]:.4f} | "
                        f"{latency_ms:.2f} ms"
                    )

    return (
        pd.DataFrame(metric_rows),
        pd.DataFrame(retrieval_rows),
        pd.DataFrame(query_rows),
    )


def summarize_metrics(metrics):
    metric_columns = [
        f"{metric}@{k}"
        for k in K_VALUES
        for metric in (
            "Hit", "Precision", "Recall", "RR", "nDCG"
        )
    ]

    rows = []

    def add_summary(name, frame):
        if frame.empty:
            return

        row = {
            "evaluation_group": name,
            "queries": len(frame),
        }

        for column in metric_columns:
            output_name = (
                column.replace("RR@", "MRR@")
                if column.startswith("RR@")
                else column
            )

            row[output_name] = frame[column].mean()

        row["mean_latency_ms"] = (
            frame["latency_ms"].mean()
        )

        row["median_latency_ms"] = (
            frame["latency_ms"].median()
        )

        row["p95_latency_ms"] = (
            frame["latency_ms"].quantile(0.95)
        )

        rows.append(row)

    all_results = metrics[
        metrics["scope"] == "all"
    ]

    add_summary("Overall - unfiltered", all_results)

    for group in (
        "source_based",
        "project_derived",
        "combined",
    ):
        add_summary(
            f"{group} - unfiltered",
            all_results[all_results["group"] == group],
        )

    for scope in (
        "source_based",
        "project_derived",
    ):
        filtered = metrics[
            metrics["scope"] == scope
        ]

        add_summary(
            f"{scope} - filtered",
            filtered,
        )

    return pd.DataFrame(rows)


def summarize_similarity(query_results):
    unfiltered = query_results[
        query_results["scope"] == "all"
    ].copy()

    unfiltered["domain"] = np.where(
        unfiltered["group"] == "out_of_domain",
        "out_of_domain",
        "in_domain",
    )

    return (
        unfiltered.groupby("domain")["top1_similarity"]
        .agg(
            queries="count",
            minimum="min",
            mean="mean",
            median="median",
            maximum="max",
        )
        .reset_index()
    )


def main():
    total_start = perf_counter()

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    queries = load_evaluation()

    validate_metrics()

    retriever = KnowledgeRetriever()

    print("\nRETRIEVER STATUS")
    print("=" * 65)

    print(
        "Database checks:",
        sum(retriever.validation_checks.values()),
        "/",
        len(retriever.validation_checks),
    )

    print(
        f"Model loading time: "
        f"{retriever.load_time:.3f} s"
    )

    metrics, retrievals, query_results = (
        evaluate_queries(retriever, queries)
    )

    summary = summarize_metrics(metrics)

    similarity_summary = summarize_similarity(
        query_results
    )

    unfiltered = metrics[
        metrics["scope"] == "all"
    ]

    errors = metrics[
        metrics["Recall@5"] < 1.0
    ].copy()

    ood_results = query_results[
        query_results["group"] == "out_of_domain"
    ].copy()

    checks = {
        "All queries evaluated":
            query_results["query_id"].nunique() == 36,

        "Unfiltered query count":
            (query_results["scope"] == "all").sum() == 36,

        "In-domain evaluation count":
            len(unfiltered) == 33,

        "Source-filtered count":
            (metrics["scope"] == "source_based").sum()
            == 21,

        "Playbook-filtered count":
            (metrics["scope"] == "project_derived").sum()
            == 15,

        "Out-of-domain count":
            len(ood_results) == 3,

        "Ranking evaluation count":
            len(metrics) == 69,

        "Total retrieval runs":
            len(query_results) == 72,

        "Retrieved document count":
            len(retrievals) == 360,

        "Valid metric ranges":
            all(
                metrics[column].between(0, 1).all()
                for column in metrics.columns
                if "@" in column
            ),

        "Monotonic recall":
            (
                (metrics["Recall@1"] <= metrics["Recall@3"])
                & (metrics["Recall@3"] <= metrics["Recall@5"])
            ).all(),

        "Positive retrieval latency":
            (query_results["latency_ms"] > 0).all(),
    }

    verification = pd.DataFrame([
        {
            "check": name,
            "status": "PASS" if passed else "FAIL",
        }
        for name, passed in checks.items()
    ])

    print("\nEVALUATION VERIFICATION")
    print("=" * 65)

    print(verification.to_string(index=False))

    if not all(checks.values()):
        raise ValueError("Evaluation verification failed.")

    print("\nRETRIEVAL QUALITY SUMMARY")
    print("=" * 65)

    display_columns = [
        "evaluation_group",
        "queries",
        "Hit@1",
        "Hit@3",
        "Hit@5",
        "Precision@5",
        "Recall@5",
        "MRR@5",
        "nDCG@5",
        "mean_latency_ms",
        "p95_latency_ms",
    ]

    print(
        summary[display_columns].to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}",
        )
    )

    print("\nSIMILARITY ANALYSIS")
    print("=" * 65)

    print(
        similarity_summary.to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}",
        )
    )

    print("\nINCOMPLETE RETRIEVALS")
    print("=" * 65)

    if errors.empty:
        print("All labeled relevant documents retrieved.")

    else:
        print(
            errors[[
                "query_id",
                "scope",
                "expected_ids",
                "retrieved_ids",
                "missing_ids",
                "Recall@5",
            ]].to_string(index=False)
        )

    print("\nOUT-OF-DOMAIN RESULTS")
    print("=" * 65)

    print(
        ood_results[[
            "query_id",
            "top1_document",
            "top1_similarity",
            "latency_ms",
        ]].to_string(index=False)
    )

    outputs = {
        "knowledge_evaluation_metrics.csv": metrics,
        "knowledge_evaluation_summary.csv": summary,
        "knowledge_evaluation_retrievals.csv": retrievals,
        "knowledge_evaluation_queries.csv": query_results,
        "knowledge_evaluation_errors.csv": errors,
        "knowledge_ood_results.csv": ood_results,
        "knowledge_similarity_summary.csv":
            similarity_summary,
        "knowledge_evaluation_verification.csv":
            verification,
    }

    print("\nSAVED RESULTS")
    print("=" * 65)

    for filename, frame in outputs.items():
        path = RESULTS_DIR / filename

        frame.to_csv(
            path,
            index=False,
            encoding="utf-8-sig",
        )

        print(f"[SAVED] {filename}")

    print("\nFINAL EVALUATION STATUS")
    print("=" * 65)

    print(
        f"Verification: "
        f"{sum(checks.values())}/{len(checks)}"
    )

    print(f"Queries evaluated: {len(queries)}")
    print(f"Retrieval runs: {len(query_results)}")
    print(f"Ranking evaluations: {len(metrics)}")
    print(f"Retrieved documents: {len(retrievals)}")
    print(f"Output files: {len(outputs)}")

    print(
        f"Total execution time: "
        f"{perf_counter() - total_start:.3f} s"
    )

    print("Model retraining: No")
    print("Index modification: No")
    print("Similarity threshold tuning: No")

    print(
        "Evaluation limitation: "
        "Project-authored relevance judgments."
    )

    print("\n[PASS] Knowledge retrieval evaluation completed.")


if __name__ == "__main__":
    main()
