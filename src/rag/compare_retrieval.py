
from pathlib import Path
from time import perf_counter
import hashlib
import math

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]

RESULTS_DIR = ROOT / "results" / "rag"
BASELINE_DIR = RESULTS_DIR / "baseline"
OUTPUT_DIR = RESULTS_DIR / "comparison"

METRICS_FILE = "knowledge_evaluation_metrics.csv"
OOD_FILE = "knowledge_ood_results.csv"

KEYS = ["query_id", "scope"]

METRICS = [
    f"{metric}@{k}"
    for k in (1, 3, 5)
    for metric in (
        "Hit",
        "Precision",
        "Recall",
        "RR",
        "nDCG"
    )
]

PRIMARY_METRICS = [
    "Hit@1",
    "Hit@3",
    "Hit@5",
    "Precision@5",
    "Recall@5",
    "RR@5",
    "nDCG@5"
]

NUMERIC_FIELDS = METRICS + [
    "top1_similarity",
    "top5_mean_similarity",
    "embedding_ms",
    "search_ms",
    "latency_ms"
]

REQUIRED_COLUMNS = set(
    KEYS
    + [
        "group",
        "query",
        "expected_ids",
        "retrieved_ids",
        "found_ids",
        "missing_ids",
        "top1_document"
    ]
    + NUMERIC_FIELDS
)

TOLERANCE = 1e-8


def file_hash(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def load_csv(path):

    if not path.is_file():
        raise FileNotFoundError(path)

    return pd.read_csv(
        path,
        keep_default_na=False,
        encoding="utf-8-sig"
    )


def split_ids(value):

    return [
        item.strip()
        for item in str(value).split("|")
        if item.strip()
    ]


def document_rank(document_id, retrieved_ids):

    if document_id in retrieved_ids:
        return retrieved_ids.index(document_id) + 1

    return None


def change_status(delta):

    if delta > TOLERANCE:
        return "improved"

    if delta < -TOLERANCE:
        return "degraded"

    return "unchanged"


def ranking_status(deltas):

    improved = any(
        value > TOLERANCE
        for value in deltas
    )

    degraded = any(
        value < -TOLERANCE
        for value in deltas
    )

    if improved and degraded:
        return "mixed"

    if improved:
        return "improved"

    if degraded:
        return "degraded"

    return "unchanged"


def rank_status(old_rank, new_rank):

    if old_rank is None and new_rank is None:
        return "missing_in_both"

    if old_rank is None:
        return "newly_retrieved"

    if new_rank is None:
        return "lost"

    if new_rank < old_rank:
        return "improved"

    if new_rank > old_rank:
        return "degraded"

    return "unchanged"


def valid_rankings(frame):

    for _, row in frame.iterrows():

        expected = split_ids(row["expected_ids"])
        retrieved = split_ids(row["retrieved_ids"])

        if not expected:
            return False

        if len(expected) != len(set(expected)):
            return False

        if len(retrieved) != 5:
            return False

        if len(set(retrieved)) != 5:
            return False

        if retrieved[0] != row["top1_document"]:
            return False

        found = set(expected) & set(retrieved)
        missing = set(expected) - set(retrieved)

        if found != set(split_ids(row["found_ids"])):
            return False

        if missing != set(split_ids(row["missing_ids"])):
            return False

    return True


def valid_metric_values(frame):

    values = frame[METRICS].to_numpy(
        dtype=float
    )

    return bool(
        np.isfinite(values).all()
        and (values >= 0).all()
        and (values <= 1 + TOLERANCE).all()
    )


def verify_metrics(frame):

    for _, row in frame.iterrows():

        expected = set(
            split_ids(row["expected_ids"])
        )

        retrieved = split_ids(
            row["retrieved_ids"]
        )

        for k in (1, 3, 5):

            relevance = [
                int(doc_id in expected)
                for doc_id in retrieved[:k]
            ]

            hits = sum(relevance)

            first_rank = next(
                (
                    rank
                    for rank, relevant
                    in enumerate(relevance, start=1)
                    if relevant
                ),
                None
            )

            dcg = sum(
                relevant / math.log2(rank + 1)
                for rank, relevant
                in enumerate(relevance, start=1)
            )

            ideal_dcg = sum(
                1 / math.log2(rank + 1)
                for rank in range(
                    1,
                    min(k, len(expected)) + 1
                )
            )

            calculated = {
                f"Hit@{k}": float(hits > 0),
                f"Precision@{k}": hits / k,
                f"Recall@{k}": hits / len(expected),
                f"RR@{k}": (
                    1 / first_rank
                    if first_rank is not None
                    else 0.0
                ),
                f"nDCG@{k}": (
                    dcg / ideal_dcg
                    if ideal_dcg > 0
                    else 0.0
                )
            }

            for metric, value in calculated.items():

                if not math.isclose(
                    float(row[metric]),
                    value,
                    rel_tol=0,
                    abs_tol=TOLERANCE
                ):
                    return False

    return True


def build_query_comparison(merged):

    rows = []

    for _, row in merged.iterrows():

        expected = split_ids(
            row["expected_ids_baseline"]
        )

        baseline_ids = split_ids(
            row["retrieved_ids_baseline"]
        )

        cleaned_ids = split_ids(
            row["retrieved_ids_cleaned"]
        )

        baseline_missing = set(expected) - set(
            baseline_ids
        )

        cleaned_missing = set(expected) - set(
            cleaned_ids
        )

        baseline_first_rank = next(
            (
                rank
                for rank, doc_id
                in enumerate(baseline_ids, start=1)
                if doc_id in expected
            ),
            None
        )

        cleaned_first_rank = next(
            (
                rank
                for rank, doc_id
                in enumerate(cleaned_ids, start=1)
                if doc_id in expected
            ),
            None
        )

        result = {
            "query_id": row["query_id"],
            "group": row["group_baseline"],
            "scope": row["scope"],
            "query": row["query_baseline"],
            "expected_ids": "|".join(expected),

            "baseline_retrieved_ids": "|".join(
                baseline_ids
            ),

            "cleaned_retrieved_ids": "|".join(
                cleaned_ids
            ),

            "baseline_top1": baseline_ids[0],
            "cleaned_top1": cleaned_ids[0],

            "top1_changed": (
                baseline_ids[0] != cleaned_ids[0]
            ),

            "baseline_first_relevant_rank": (
                baseline_first_rank
            ),

            "cleaned_first_relevant_rank": (
                cleaned_first_rank
            ),

            "first_relevant_rank_status": rank_status(
                baseline_first_rank,
                cleaned_first_rank
            ),

            "baseline_missing_ids": "|".join(
                sorted(baseline_missing)
            ),

            "cleaned_missing_ids": "|".join(
                sorted(cleaned_missing)
            ),

            "newly_found_ids": "|".join(
                sorted(
                    baseline_missing - cleaned_missing
                )
            ),

            "newly_missing_ids": "|".join(
                sorted(
                    cleaned_missing - baseline_missing
                )
            ),

            "added_top5_ids": "|".join(
                doc_id
                for doc_id in cleaned_ids
                if doc_id not in baseline_ids
            ),

            "removed_top5_ids": "|".join(
                doc_id
                for doc_id in baseline_ids
                if doc_id not in cleaned_ids
            ),

            "top5_overlap_count": len(
                set(baseline_ids) & set(cleaned_ids)
            ),

            "ranking_changed": (
                baseline_ids != cleaned_ids
            )
        }

        for metric in NUMERIC_FIELDS:

            baseline_value = float(
                row[f"{metric}_baseline"]
            )

            cleaned_value = float(
                row[f"{metric}_cleaned"]
            )

            delta = cleaned_value - baseline_value

            result[f"baseline_{metric}"] = (
                baseline_value
            )

            result[f"cleaned_{metric}"] = (
                cleaned_value
            )

            result[f"delta_{metric}"] = delta

            if metric in METRICS:

                result[f"status_{metric}"] = (
                    change_status(delta)
                )

        result["ranking_quality_status"] = (
            ranking_status([
                result[f"delta_{metric}"]
                for metric in PRIMARY_METRICS
            ])
        )

        rows.append(result)

    return pd.DataFrame(rows)


def build_document_comparison(merged):

    rows = []

    for _, row in merged.iterrows():

        expected = split_ids(
            row["expected_ids_baseline"]
        )

        baseline_ids = split_ids(
            row["retrieved_ids_baseline"]
        )

        cleaned_ids = split_ids(
            row["retrieved_ids_cleaned"]
        )

        for document_id in expected:

            old_rank = document_rank(
                document_id,
                baseline_ids
            )

            new_rank = document_rank(
                document_id,
                cleaned_ids
            )

            rows.append({
                "query_id": row["query_id"],
                "group": row["group_baseline"],
                "scope": row["scope"],
                "document_id": document_id,
                "baseline_rank": old_rank,
                "cleaned_rank": new_rank,
                "rank_status": rank_status(
                    old_rank,
                    new_rank
                ),
                "baseline_retrieved": (
                    old_rank is not None
                ),
                "cleaned_retrieved": (
                    new_rank is not None
                )
            })

    return pd.DataFrame(rows)


def evaluation_groups(frame):

    unfiltered = frame[
        frame["scope"] == "all"
    ]

    return {
        "Overall - unfiltered": unfiltered,

        "source_based - unfiltered": unfiltered[
            unfiltered["group"] == "source_based"
        ],

        "project_derived - unfiltered": unfiltered[
            unfiltered["group"] == "project_derived"
        ],

        "combined - unfiltered": unfiltered[
            unfiltered["group"] == "combined"
        ],

        "source_based - filtered": frame[
            frame["scope"] == "source_based"
        ],

        "project_derived - filtered": frame[
            frame["scope"] == "project_derived"
        ]
    }


def build_summary(comparison):

    rows = []

    summary_metrics = PRIMARY_METRICS + [
        "top1_similarity",
        "top5_mean_similarity",
        "embedding_ms",
        "search_ms",
        "latency_ms"
    ]

    for group, subset in evaluation_groups(
        comparison
    ).items():

        for metric in summary_metrics:

            baseline_mean = subset[
                f"baseline_{metric}"
            ].mean()

            cleaned_mean = subset[
                f"cleaned_{metric}"
            ].mean()

            delta = cleaned_mean - baseline_mean

            rows.append({
                "evaluation_group": group,
                "queries": len(subset),
                "metric": metric,
                "baseline": baseline_mean,
                "cleaned": cleaned_mean,
                "delta": delta,

                "delta_percentage_points": (
                    delta * 100
                    if metric in METRICS
                    else None
                ),

                "relative_change_pct": (
                    delta / baseline_mean * 100
                    if abs(baseline_mean) > TOLERANCE
                    else None
                )
            })

        baseline_p95 = subset[
            "baseline_latency_ms"
        ].quantile(0.95)

        cleaned_p95 = subset[
            "cleaned_latency_ms"
        ].quantile(0.95)

        delta = cleaned_p95 - baseline_p95

        rows.append({
            "evaluation_group": group,
            "queries": len(subset),
            "metric": "p95_latency_ms",
            "baseline": baseline_p95,
            "cleaned": cleaned_p95,
            "delta": delta,
            "delta_percentage_points": None,
            "relative_change_pct": (
                delta / baseline_p95 * 100
                if baseline_p95 > TOLERANCE
                else None
            )
        })

    return pd.DataFrame(rows)


def build_metric_changes(comparison):

    rows = []

    for group, subset in evaluation_groups(
        comparison
    ).items():

        for metric in METRICS:

            counts = subset[
                f"status_{metric}"
            ].value_counts()

            rows.append({
                "evaluation_group": group,
                "metric": metric,
                "queries": len(subset),
                "improved": int(
                    counts.get("improved", 0)
                ),
                "degraded": int(
                    counts.get("degraded", 0)
                ),
                "unchanged": int(
                    counts.get("unchanged", 0)
                )
            })

    return pd.DataFrame(rows)


def build_ood_comparison(baseline, cleaned):

    required = {
        "query_id",
        "top1_document",
        "top1_similarity"
    }

    if not required.issubset(baseline.columns):
        raise ValueError(
            "Invalid baseline OOD columns."
        )

    if not required.issubset(cleaned.columns):
        raise ValueError(
            "Invalid cleaned OOD columns."
        )

    baseline = baseline.copy()
    cleaned = cleaned.copy()

    for frame in (baseline, cleaned):

        frame["top1_similarity"] = pd.to_numeric(
            frame["top1_similarity"],
            errors="raise"
        )

        scores = frame["top1_similarity"]

        if not (
            np.isfinite(scores).all()
            and scores.between(
                -1 - TOLERANCE,
                1 + TOLERANCE
            ).all()
        ):
            raise ValueError(
                "Invalid OOD similarity scores."
            )

    if set(baseline["query_id"]) != set(
        cleaned["query_id"]
    ):
        raise ValueError(
            "OOD query IDs do not match."
        )

    merged = baseline.merge(
        cleaned,
        on="query_id",
        suffixes=("_baseline", "_cleaned"),
        validate="one_to_one"
    )

    if {
        "query_baseline",
        "query_cleaned"
    }.issubset(merged.columns):

        if not (
            merged["query_baseline"]
            == merged["query_cleaned"]
        ).all():
            raise ValueError(
                "OOD query texts changed."
            )

    result = pd.DataFrame({
        "query_id": merged["query_id"],

        "baseline_top1": (
            merged["top1_document_baseline"]
        ),

        "cleaned_top1": (
            merged["top1_document_cleaned"]
        ),

        "baseline_similarity": (
            merged["top1_similarity_baseline"]
        ),

        "cleaned_similarity": (
            merged["top1_similarity_cleaned"]
        )
    })

    result["delta_similarity"] = (
        result["cleaned_similarity"]
        - result["baseline_similarity"]
    )

    result["top1_changed"] = (
        result["baseline_top1"]
        != result["cleaned_top1"]
    )

    return result


def build_similarity_summary(comparison, ood):

    unfiltered = comparison[
        comparison["scope"] == "all"
    ]

    rows = []

    for version in ("baseline", "cleaned"):

        in_scores = unfiltered[
            f"{version}_top1_similarity"
        ]

        out_scores = ood[
            f"{version}_similarity"
        ]

        for domain, scores in (
            ("in_domain", in_scores),
            ("out_of_domain", out_scores)
        ):

            rows.append({
                "version": version,
                "domain": domain,
                "queries": len(scores),
                "minimum": scores.min(),
                "mean": scores.mean(),
                "median": scores.median(),
                "maximum": scores.max()
            })

        rows.append({
            "version": version,
            "domain": "mean_similarity_gap",
            "queries": None,
            "minimum": None,
            "mean": (
                in_scores.mean()
                - out_scores.mean()
            ),
            "median": None,
            "maximum": None
        })

        rows.append({
            "version": version,
            "domain": "observed_separation_gap",
            "queries": None,
            "minimum": None,
            "mean": (
                in_scores.min()
                - out_scores.max()
            ),
            "median": None,
            "maximum": None
        })

    return pd.DataFrame(rows)


def main():

    start = perf_counter()

    input_paths = [
        BASELINE_DIR / METRICS_FILE,
        RESULTS_DIR / METRICS_FILE,
        BASELINE_DIR / OOD_FILE,
        RESULTS_DIR / OOD_FILE
    ]

    initial_hashes = {
        path: file_hash(path)
        for path in input_paths
    }

    baseline = load_csv(input_paths[0])
    cleaned = load_csv(input_paths[1])

    baseline_ood = load_csv(input_paths[2])
    cleaned_ood = load_csv(input_paths[3])

    checks = []

    def check(name, condition):

        passed = bool(condition)

        checks.append({
            "check": name,
            "passed": passed
        })

        status = "PASS" if passed else "FAIL"

        print(f"[{status}] {name}")

        if not passed:
            raise RuntimeError(
                f"Verification failed: {name}"
            )

    print("=" * 70)
    print("RETRIEVAL COMPARISON")
    print("=" * 70)

    print("\nINPUT VALIDATION")

    check(
        "Baseline required columns",
        REQUIRED_COLUMNS.issubset(
            baseline.columns
        )
    )

    check(
        "Cleaned required columns",
        REQUIRED_COLUMNS.issubset(
            cleaned.columns
        )
    )

    for frame in (baseline, cleaned):

        for field in NUMERIC_FIELDS:

            frame[field] = pd.to_numeric(
                frame[field],
                errors="raise"
            )

    check(
        "Expected baseline ranking evaluations",
        len(baseline) == 69
    )

    check(
        "Expected cleaned ranking evaluations",
        len(cleaned) == 69
    )

    check(
        "Unique baseline evaluation keys",
        not baseline.duplicated(KEYS).any()
    )

    check(
        "Unique cleaned evaluation keys",
        not cleaned.duplicated(KEYS).any()
    )

    baseline_keys = set(
        baseline[KEYS].itertuples(
            index=False,
            name=None
        )
    )

    cleaned_keys = set(
        cleaned[KEYS].itertuples(
            index=False,
            name=None
        )
    )

    check(
        "Identical evaluation keys",
        baseline_keys == cleaned_keys
    )

    check(
        "Expected in-domain query count",
        baseline["query_id"].nunique() == 33
        and cleaned["query_id"].nunique() == 33
    )

    check(
        "Valid baseline rankings",
        valid_rankings(baseline)
    )

    check(
        "Valid cleaned rankings",
        valid_rankings(cleaned)
    )

    check(
        "Valid baseline metric ranges",
        valid_metric_values(baseline)
    )

    check(
        "Valid cleaned metric ranges",
        valid_metric_values(cleaned)
    )

    check(
        "Finite numeric values",
        all(
            np.isfinite(
                frame[NUMERIC_FIELDS].to_numpy(
                    dtype=float
                )
            ).all()
            for frame in (baseline, cleaned)
        )
    )

    check(
        "Valid similarity ranges",
        all(
            frame[
                [
                    "top1_similarity",
                    "top5_mean_similarity"
                ]
            ].apply(
                lambda col: col.between(
                    -1 - TOLERANCE,
                    1 + TOLERANCE
                )
            ).all().all()
            for frame in (baseline, cleaned)
        )
    )

    check(
        "Valid retrieval latency",
        all(
            (frame["latency_ms"] > 0).all()
            and (frame["embedding_ms"] >= 0).all()
            and (frame["search_ms"] >= 0).all()
            for frame in (baseline, cleaned)
        )
    )

    check(
        "Baseline metric recalculation",
        verify_metrics(baseline)
    )

    check(
        "Cleaned metric recalculation",
        verify_metrics(cleaned)
    )

    merged = baseline.merge(
        cleaned,
        on=KEYS,
        suffixes=("_baseline", "_cleaned"),
        validate="one_to_one"
    )

    check(
        "Complete evaluation alignment",
        len(merged) == 69
    )

    check(
        "Unchanged query texts",
        (
            merged["query_baseline"]
            == merged["query_cleaned"]
        ).all()
    )

    check(
        "Unchanged query groups",
        (
            merged["group_baseline"]
            == merged["group_cleaned"]
        ).all()
    )

    check(
        "Unchanged relevance judgments",
        all(
            set(split_ids(old))
            == set(split_ids(new))
            for old, new in zip(
                merged["expected_ids_baseline"],
                merged["expected_ids_cleaned"]
            )
        )
    )

    comparison = build_query_comparison(
        merged
    )

    document_comparison = (
        build_document_comparison(merged)
    )

    summary = build_summary(comparison)

    metric_changes = build_metric_changes(
        comparison
    )

    ood_comparison = build_ood_comparison(
        baseline_ood,
        cleaned_ood
    )

    similarity_summary = (
        build_similarity_summary(
            comparison,
            ood_comparison
        )
    )

    unfiltered = comparison[
        comparison["scope"] == "all"
    ].copy()

    print("\nCOMPARISON VERIFICATION")

    check(
        "Complete query comparison",
        len(comparison) == 69
    )

    check(
        "Expected unfiltered evaluations",
        len(unfiltered) == 33
    )

    expected_group_counts = {
        "Overall - unfiltered": 33,
        "source_based - unfiltered": 18,
        "project_derived - unfiltered": 12,
        "combined - unfiltered": 3,
        "source_based - filtered": 21,
        "project_derived - filtered": 15
    }

    check(
        "Expected evaluation group sizes",
        {
            name: len(frame)
            for name, frame
            in evaluation_groups(comparison).items()
        } == expected_group_counts
    )

    check(
        "Complete relevant document comparison",
        len(document_comparison) == sum(
            len(split_ids(value))
            for value
            in merged["expected_ids_baseline"]
        )
    )

    check(
        "Expected OOD query count",
        len(ood_comparison) == 3
    )

    check(
        "Metric change count consistency",
        (
            metric_changes["improved"]
            + metric_changes["degraded"]
            + metric_changes["unchanged"]
            == metric_changes["queries"]
        ).all()
    )

    check(
        "Valid top-five overlap counts",
        comparison[
            "top5_overlap_count"
        ].between(0, 5).all()
    )

    check(
        "Valid ranking quality classifications",
        comparison[
            "ranking_quality_status"
        ].isin([
            "improved",
            "degraded",
            "mixed",
            "unchanged"
        ]).all()
    )

    check(
        "Input files unchanged",
        all(
            file_hash(path) == initial_hashes[path]
            for path in input_paths
        )
    )

    print("\n" + "=" * 70)
    print("OVERALL RETRIEVAL COMPARISON")
    print("=" * 70)

    overall = summary[
        summary["evaluation_group"]
        == "Overall - unfiltered"
    ]

    print(
        overall[
            [
                "metric",
                "baseline",
                "cleaned",
                "delta",
                "relative_change_pct"
            ]
        ].to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}"
        )
    )

    print("\n" + "=" * 70)
    print("QUERY QUALITY CHANGES")
    print("=" * 70)

    for group, subset in evaluation_groups(
        comparison
    ).items():

        counts = subset[
            "ranking_quality_status"
        ].value_counts()

        print(f"\n{group}")

        for status in (
            "improved",
            "degraded",
            "mixed",
            "unchanged"
        ):

            print(
                f"{status.capitalize():<12}: "
                f"{counts.get(status, 0)}"
            )

    print("\n" + "=" * 70)
    print("METRIC-LEVEL CHANGES")
    print("=" * 70)

    overall_changes = metric_changes[
        (
            metric_changes["evaluation_group"]
            == "Overall - unfiltered"
        )
        & metric_changes["metric"].isin(
            PRIMARY_METRICS
        )
    ]

    print(
        overall_changes[
            [
                "metric",
                "improved",
                "degraded",
                "unchanged"
            ]
        ].to_string(index=False)
    )

    print("\n" + "=" * 70)
    print("CHANGED QUERY RANKINGS")
    print("=" * 70)

    changed = unfiltered[
        unfiltered["ranking_quality_status"]
        != "unchanged"
    ]

    columns = [
        "query_id",
        "baseline_first_relevant_rank",
        "cleaned_first_relevant_rank",
        "delta_Recall@5",
        "delta_RR@5",
        "delta_nDCG@5",
        "ranking_quality_status"
    ]

    if changed.empty:

        print("No ranking quality changes.")

    else:

        print(
            changed[columns].to_string(
                index=False,
                float_format=lambda x: f"{x:.4f}"
            )
        )

    print("\n" + "=" * 70)
    print("RELEVANT DOCUMENT RANK CHANGES")
    print("=" * 70)

    document_changes = document_comparison[
        (
            document_comparison["scope"] == "all"
        )
        & (
            document_comparison["rank_status"]
            != "unchanged"
        )
    ]

    print(
        document_changes[
            [
                "query_id",
                "document_id",
                "baseline_rank",
                "cleaned_rank",
                "rank_status"
            ]
        ].to_string(index=False)
    )

    print("\n" + "=" * 70)
    print("REMAINING INCOMPLETE RETRIEVALS")
    print("=" * 70)

    incomplete = unfiltered[
        unfiltered["cleaned_missing_ids"] != ""
    ]

    print(
        incomplete[
            [
                "query_id",
                "baseline_missing_ids",
                "cleaned_missing_ids",
                "newly_found_ids",
                "newly_missing_ids",
                "cleaned_Recall@5"
            ]
        ].to_string(index=False)
    )

    print("\n" + "=" * 70)
    print("OUT-OF-DOMAIN COMPARISON")
    print("=" * 70)

    print(
        ood_comparison.to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}"
        )
    )

    print("\n" + "=" * 70)
    print("SIMILARITY COMPARISON")
    print("=" * 70)

    print(
        similarity_summary.to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}"
        )
    )

    print("\n" + "=" * 70)
    print("TOP-FIVE RESULT STABILITY")
    print("=" * 70)

    print(
        f"Changed top-one documents: "
        f"{unfiltered['top1_changed'].sum()}/33"
    )

    print(
        f"Changed top-five rankings: "
        f"{unfiltered['ranking_changed'].sum()}/33"
    )

    print(
        f"Mean top-five document overlap: "
        f"{unfiltered['top5_overlap_count'].mean():.4f}/5"
    )

    print(
        f"Mean top-five overlap percentage: "
        f"{unfiltered['top5_overlap_count'].mean() / 5 * 100:.2f}%"
    )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    outputs = {
        "query_comparison.csv": comparison,
        "document_rank_comparison.csv": (
            document_comparison
        ),
        "retrieval_comparison_summary.csv": summary,
        "metric_change_counts.csv": metric_changes,
        "ood_comparison.csv": ood_comparison,
        "similarity_comparison.csv": (
            similarity_summary
        ),
        "incomplete_retrievals.csv": incomplete,
        "comparison_verification.csv": (
            pd.DataFrame(checks)
        )
    }

    print("\n" + "=" * 70)
    print("SAVED RESULTS")
    print("=" * 70)

    for filename, frame in outputs.items():

        output_path = OUTPUT_DIR / filename

        frame.to_csv(
            output_path,
            index=False,
            encoding="utf-8"
        )

        print(
            f"[SAVED] "
            f"{output_path.relative_to(ROOT)}"
        )

    print("\n" + "=" * 70)
    print("FINAL COMPARISON STATUS")
    print("=" * 70)

    passed = sum(
        item["passed"]
        for item in checks
    )

    print(
        f"Verification: "
        f"{passed}/{len(checks)}"
    )

    print(
        f"Ranking evaluations compared: "
        f"{len(comparison)}"
    )

    print(
        f"In-domain queries: "
        f"{len(unfiltered)}"
    )

    print(
        f"Out-of-domain queries: "
        f"{len(ood_comparison)}"
    )

    print(
        f"Relevant document comparisons: "
        f"{len(document_comparison)}"
    )

    print(
        f"Output files: "
        f"{len(outputs)}"
    )

    print("Baseline results modified: No")
    print("Cleaned results modified: No")
    print("Knowledge base modified: No")
    print("Embedding model loaded: No")
    print("Index modification: No")
    print("ML model retraining: No")
    print("Similarity threshold tuning: No")

    print(
        "\nEvaluation limitations:"
    )

    print(
        "- Project-authored relevance judgments."
    )

    print(
        "- Small out-of-domain evaluation sample."
    )

    print(
        "- Document ranks outside top five "
        "are unknown."
    )

    print(
        "- Latency comparison uses separate runs."
    )

    print(
        "- Baseline per-document similarity "
        "scores are unavailable."
    )

    print(
        f"\nExecution time: "
        f"{perf_counter() - start:.4f}s"
    )

    print(
        "[PASS] Retrieval comparison completed."
    )


if __name__ == "__main__":
    main()
