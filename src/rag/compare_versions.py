
import hashlib
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]

RESULTS_DIR = ROOT / "results" / "rag"
OUTPUT_DIR = RESULTS_DIR / "version_comparison"

VERSIONS = ("baseline", "cleaned", "semantic")

COMPARISONS = (
    ("baseline", "cleaned"),
    ("cleaned", "semantic"),
    ("baseline", "semantic"),
)

FILES = {
    "metrics": "knowledge_evaluation_metrics.csv",
    "summary": "knowledge_evaluation_summary.csv",
    "ood": "knowledge_ood_results.csv",
    "similarity": "knowledge_similarity_summary.csv",
}

CUTOFFS = (1, 3, 5)
TOLERANCE = 1e-8

METRICS = [
    f"{metric}@{k}"
    for k in CUTOFFS
    for metric in ("Hit", "Precision", "Recall", "RR", "nDCG")
]

SUMMARY_METRICS = [
    metric.replace("RR@", "MRR@")
    for metric in METRICS
]

TIMING_COLUMNS = [
    "embedding_ms",
    "search_ms",
    "latency_ms",
]

KEY_COLUMNS = ["query_id", "scope"]

IDENTITY_COLUMNS = [
    "query_id",
    "scope",
    "group",
    "query",
    "expected_ids",
]

CHECKS = []


def heading(title):
    print()
    print("=" * 78)
    print(title)
    print("=" * 78)


def check(name, condition):
    passed = bool(condition)

    CHECKS.append({
        "check": name,
        "status": "PASS" if passed else "FAIL",
    })

    print(f"[{'PASS' if passed else 'FAIL'}] {name}")

    if not passed:
        raise RuntimeError(f"Validation failed: {name}")


def sha256_file(path):
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for block in iter(lambda: file.read(65536), b""):
            digest.update(block)

    return digest.hexdigest()


def split_ids(value):
    if pd.isna(value):
        return []

    value = str(value).strip()

    if not value:
        return []

    return [
        item.strip()
        for item in value.split("|")
        if item.strip()
    ]


def close(a, b):
    return math.isclose(
        float(a),
        float(b),
        rel_tol=TOLERANCE,
        abs_tol=TOLERANCE,
    )


def load_data():
    datasets = {}
    hashes = {}

    for version in VERSIONS:
        datasets[version] = {}

        for name, filename in FILES.items():
            path = RESULTS_DIR / version / filename

            if not path.is_file():
                raise FileNotFoundError(path)

            hashes[path] = sha256_file(path)

            datasets[version][name] = pd.read_csv(
                path,
                keep_default_na=False,
            )

        print(f"Loaded {version}: {len(FILES)} files")

    return datasets, hashes


def calculate_metrics(expected_ids, retrieved_ids, k):
    expected = set(expected_ids)
    retrieved = retrieved_ids[:k]

    if not expected:
        raise ValueError(
            "Ranking metrics require relevance labels."
        )

    relevance = [
        int(document_id in expected)
        for document_id in retrieved
    ]

    relevant_count = sum(relevance)

    hit = float(relevant_count > 0)
    precision = relevant_count / k
    recall = relevant_count / len(expected)

    reciprocal_rank = next(
        (
            1.0 / rank
            for rank, relevant in enumerate(relevance, 1)
            if relevant
        ),
        0.0,
    )

    dcg = sum(
        relevant / math.log2(rank + 1)
        for rank, relevant in enumerate(relevance, 1)
    )

    ideal_count = min(len(expected), k)

    idcg = sum(
        1.0 / math.log2(rank + 1)
        for rank in range(1, ideal_count + 1)
    )

    ndcg = dcg / idcg if idcg else 0.0

    return {
        f"Hit@{k}": hit,
        f"Precision@{k}": precision,
        f"Recall@{k}": recall,
        f"RR@{k}": reciprocal_rank,
        f"nDCG@{k}": ndcg,
    }


def validate_ranking_rows(frame):
    for _, row in frame.iterrows():
        expected = split_ids(row["expected_ids"])
        retrieved = split_ids(row["retrieved_ids"])

        if not expected:
            return False

        if len(expected) != len(set(expected)):
            return False

        if len(retrieved) != 5:
            return False

        if len(retrieved) != len(set(retrieved)):
            return False

        if row["top1_document"] != retrieved[0]:
            return False

        found = set(expected) & set(retrieved)
        missing = set(expected) - set(retrieved)

        if found != set(split_ids(row["found_ids"])):
            return False

        if missing != set(split_ids(row["missing_ids"])):
            return False

        for k in CUTOFFS:
            calculated = calculate_metrics(
                expected,
                retrieved,
                k,
            )

            for metric, value in calculated.items():
                if not close(row[metric], value):
                    return False

    return True


def get_evaluation_groups(frame):
    return {
        "Overall - unfiltered":
            frame[frame["scope"] == "all"],

        "source_based - unfiltered":
            frame[
                (frame["scope"] == "all")
                & (frame["group"] == "source_based")
            ],

        "project_derived - unfiltered":
            frame[
                (frame["scope"] == "all")
                & (frame["group"] == "project_derived")
            ],

        "combined - unfiltered":
            frame[
                (frame["scope"] == "all")
                & (frame["group"] == "combined")
            ],

        "source_based - filtered":
            frame[frame["scope"] == "source_based"],

        "project_derived - filtered":
            frame[frame["scope"] == "project_derived"],
    }


def validate_summary(metrics, summary):
    groups = get_evaluation_groups(metrics)

    for _, row in summary.iterrows():
        name = row["evaluation_group"]

        if name not in groups:
            return False

        frame = groups[name]

        if len(frame) != int(row["queries"]):
            return False

        for metric in METRICS:
            summary_name = metric.replace("RR@", "MRR@")

            calculated = frame[metric].astype(float).mean()

            if not close(row[summary_name], calculated):
                return False

        latency = frame["latency_ms"].astype(float)

        timing = {
            "mean_latency_ms": latency.mean(),
            "median_latency_ms": latency.median(),
            "p95_latency_ms": latency.quantile(0.95),
        }

        for column, value in timing.items():
            if not close(row[column], value):
                return False

    return True


def validate_similarity(metrics, ood, summary):
    groups = {
        "in_domain": metrics[
            metrics["scope"] == "all"
        ],
        "out_of_domain": ood,
    }

    for _, row in summary.iterrows():
        domain = row["domain"]

        if domain not in groups:
            return False

        values = groups[domain][
            "top1_similarity"
        ].astype(float)

        calculated = {
            "queries": len(values),
            "minimum": values.min(),
            "mean": values.mean(),
            "median": values.median(),
            "maximum": values.max(),
        }

        for column, value in calculated.items():
            if not close(row[column], value):
                return False

    return True


def validate_inputs(datasets):
    heading("INPUT VALIDATION")

    expected_counts = {
        "metrics": 69,
        "summary": 6,
        "ood": 3,
        "similarity": 2,
    }

    expected_group_counts = {
        "Overall - unfiltered": 33,
        "source_based - unfiltered": 18,
        "project_derived - unfiltered": 12,
        "combined - unfiltered": 3,
        "source_based - filtered": 21,
        "project_derived - filtered": 15,
    }

    baseline = datasets["baseline"]

    for version in VERSIONS:
        data = datasets[version]

        check(
            f"{version}: expected row counts",
            all(
                len(data[name]) == count
                for name, count in expected_counts.items()
            ),
        )

        check(
            f"{version}: consistent CSV schemas",
            all(
                list(data[name].columns)
                == list(baseline[name].columns)
                for name in FILES
            ),
        )

        metrics = data["metrics"]
        ood = data["ood"]

        check(
            f"{version}: unique ranking keys",
            not metrics.duplicated(KEY_COLUMNS).any(),
        )

        check(
            f"{version}: unique OOD keys",
            not ood.duplicated(KEY_COLUMNS).any(),
        )

        groups = get_evaluation_groups(metrics)

        check(
            f"{version}: evaluation group counts",
            all(
                len(groups[name]) == count
                for name, count in expected_group_counts.items()
            ),
        )

        check(
            f"{version}: unique summary groups",
            set(data["summary"]["evaluation_group"])
            == set(expected_group_counts)
            and not data["summary"][
                "evaluation_group"
            ].duplicated().any(),
        )

        check(
            f"{version}: similarity domains",
            set(data["similarity"]["domain"])
            == {"in_domain", "out_of_domain"},
        )

        check(
            f"{version}: valid metric ranges",
            all(
                metrics[column].astype(float)
                .between(0, 1).all()
                for column in METRICS
            ),
        )

        check(
            f"{version}: finite positive latency",
            all(
                np.isfinite(
                    frame[TIMING_COLUMNS].astype(float)
                ).all().all()
                and (
                    frame[TIMING_COLUMNS].astype(float) >= 0
                ).all().all()
                and (
                    frame["latency_ms"].astype(float) > 0
                ).all()
                for frame in (metrics, ood)
            ),
        )

        check(
            f"{version}: valid similarity ranges",
            all(
                frame["top1_similarity"].astype(float)
                .between(-1, 1).all()
                for frame in (metrics, ood)
            ),
        )

        check(
            f"{version}: ranking metrics recomputed",
            validate_ranking_rows(metrics),
        )

        check(
            f"{version}: summary metrics recomputed",
            validate_summary(
                metrics,
                data["summary"],
            ),
        )

        check(
            f"{version}: similarity summary recomputed",
            validate_similarity(
                metrics,
                ood,
                data["similarity"],
            ),
        )

        check(
            f"{version}: OOD labels remain empty",
            all(
                not split_ids(value)
                for value in ood["expected_ids"]
            )
            and (ood[METRICS] == "").all().all()
            and (ood["group"] == "out_of_domain").all()
            and (ood["scope"] == "all").all(),
        )

    for version in ("cleaned", "semantic"):
        for name in ("metrics", "ood"):
            original = (
                baseline[name][IDENTITY_COLUMNS]
                .sort_values(KEY_COLUMNS)
                .reset_index(drop=True)
            )

            current = (
                datasets[version][name][IDENTITY_COLUMNS]
                .sort_values(KEY_COLUMNS)
                .reset_index(drop=True)
            )

            check(
                f"{version}: unchanged {name} benchmark",
                original.equals(current),
            )


def align_rows(datasets, name):
    frames = {
        version: datasets[version][name].set_index(
            KEY_COLUMNS
        )
        for version in VERSIONS
    }

    keys = sorted(frames["baseline"].index)

    for key in keys:
        yield key, {
            version: frames[version].loc[key]
            for version in VERSIONS
        }


def change_status(delta):
    if delta > TOLERANCE:
        return "improved"

    if delta < -TOLERANCE:
        return "degraded"

    return "unchanged"


def quality_status(before, after):
    deltas = [
        float(after[metric]) - float(before[metric])
        for metric in (
            "Hit@1",
            "Recall@5",
            "RR@5",
            "nDCG@5",
        )
    ]

    improved = any(
        delta > TOLERANCE
        for delta in deltas
    )

    degraded = any(
        delta < -TOLERANCE
        for delta in deltas
    )

    if improved and degraded:
        return "mixed"

    if improved:
        return "improved"

    if degraded:
        return "degraded"

    return "unchanged"


def build_metric_comparison(datasets):
    records = []

    columns = SUMMARY_METRICS + [
        "mean_latency_ms",
        "median_latency_ms",
        "p95_latency_ms",
    ]

    summaries = {
        version: datasets[version]["summary"].set_index(
            "evaluation_group"
        )
        for version in VERSIONS
    }

    for group in summaries["baseline"].index:
        for metric in columns:
            record = {
                "evaluation_group": group,
                "metric": metric,
                "queries": int(
                    summaries["baseline"].loc[group, "queries"]
                ),
            }

            for version in VERSIONS:
                record[version] = float(
                    summaries[version].loc[group, metric]
                )

            for before, after in COMPARISONS:
                prefix = f"{before}_to_{after}"

                delta = record[after] - record[before]

                record[f"{prefix}_delta"] = delta

                record[f"{prefix}_relative_pct"] = (
                    100 * delta / record[before]
                    if abs(record[before]) > TOLERANCE
                    else np.nan
                )

            records.append(record)

    return pd.DataFrame(records)


def build_query_comparison(datasets):
    records = []

    for key, rows in align_rows(datasets, "metrics"):
        query_id, scope = key

        baseline = rows["baseline"]

        record = {
            "query_id": query_id,
            "scope": scope,
            "group": baseline["group"],
            "query": baseline["query"],
            "expected_ids": baseline["expected_ids"],
        }

        for version, row in rows.items():
            for column in (
                "retrieved_ids",
                "found_ids",
                "missing_ids",
                "top1_document",
                "top1_similarity",
                "top5_mean_similarity",
                *TIMING_COLUMNS,
                *METRICS,
            ):
                record[f"{version}_{column}"] = row[column]

        for before, after in COMPARISONS:
            prefix = f"{before}_to_{after}"

            for metric in METRICS:
                record[f"{prefix}_{metric}_delta"] = (
                    float(rows[after][metric])
                    - float(rows[before][metric])
                )

            record[f"{prefix}_quality_status"] = (
                quality_status(
                    rows[before],
                    rows[after],
                )
            )

        records.append(record)

    return pd.DataFrame(records)


def build_rank_comparison(datasets):
    records = []

    for key, rows in align_rows(datasets, "metrics"):
        query_id, scope = key

        expected = split_ids(
            rows["baseline"]["expected_ids"]
        )

        rankings = {
            version: split_ids(
                rows[version]["retrieved_ids"]
            )
            for version in VERSIONS
        }

        for document_id in expected:
            record = {
                "query_id": query_id,
                "scope": scope,
                "group": rows["baseline"]["group"],
                "document_id": document_id,
            }

            ranks = {}

            for version, retrieved in rankings.items():
                rank = (
                    retrieved.index(document_id) + 1
                    if document_id in retrieved
                    else None
                )

                ranks[version] = rank

                record[f"{version}_rank"] = rank

                record[f"{version}_found"] = (
                    rank is not None
                )

            for before, after in COMPARISONS:
                prefix = f"{before}_to_{after}"

                old_rank = ranks[before]
                new_rank = ranks[after]

                if old_rank is None and new_rank is None:
                    status = "still_missing"

                elif old_rank is None:
                    status = "newly_found"

                elif new_rank is None:
                    status = "newly_missing"

                elif new_rank < old_rank:
                    status = "rank_improved"

                elif new_rank > old_rank:
                    status = "rank_degraded"

                else:
                    status = "unchanged"

                record[f"{prefix}_status"] = status

                record[f"{prefix}_rank_gain"] = (
                    old_rank - new_rank
                    if old_rank is not None
                    and new_rank is not None
                    else np.nan
                )

            records.append(record)

    return pd.DataFrame(records)


def build_overlap_comparison(datasets):
    records = []

    for key, rows in align_rows(datasets, "metrics"):
        query_id, scope = key

        for before, after in COMPARISONS:
            old_ids = split_ids(
                rows[before]["retrieved_ids"]
            )

            new_ids = split_ids(
                rows[after]["retrieved_ids"]
            )

            old_set = set(old_ids)
            new_set = set(new_ids)

            shared = old_set & new_set
            union = old_set | new_set

            records.append({
                "query_id": query_id,
                "scope": scope,
                "group": rows["baseline"]["group"],
                "comparison": f"{before}_to_{after}",
                "top1_changed": old_ids[0] != new_ids[0],
                "ranking_changed": old_ids != new_ids,
                "shared_documents": len(shared),
                "overlap_ratio": len(shared) / 5,
                "jaccard_similarity": len(shared) / len(union),
                "added_ids": "|".join(
                    item for item in new_ids
                    if item not in old_set
                ),
                "removed_ids": "|".join(
                    item for item in old_ids
                    if item not in new_set
                ),
            })

    return pd.DataFrame(records)


def build_change_counts(query_comparison):
    records = []

    groups = get_evaluation_groups(query_comparison)

    for group_name, frame in groups.items():
        for before, after in COMPARISONS:
            prefix = f"{before}_to_{after}"

            status_column = f"{prefix}_quality_status"

            counts = frame[status_column].value_counts()

            records.append({
                "evaluation_group": group_name,
                "comparison": prefix,
                "queries": len(frame),
                "improved": int(counts.get("improved", 0)),
                "degraded": int(counts.get("degraded", 0)),
                "mixed": int(counts.get("mixed", 0)),
                "unchanged": int(counts.get("unchanged", 0)),
            })

    return pd.DataFrame(records)


def build_metric_change_counts(query_comparison):
    records = []

    groups = get_evaluation_groups(query_comparison)

    for group_name, frame in groups.items():
        for before, after in COMPARISONS:
            prefix = f"{before}_to_{after}"

            for metric in METRICS:
                column = f"{prefix}_{metric}_delta"

                statuses = frame[column].map(
                    change_status
                )

                counts = statuses.value_counts()

                records.append({
                    "evaluation_group": group_name,
                    "comparison": prefix,
                    "metric": metric,
                    "queries": len(frame),
                    "improved": int(
                        counts.get("improved", 0)
                    ),
                    "degraded": int(
                        counts.get("degraded", 0)
                    ),
                    "unchanged": int(
                        counts.get("unchanged", 0)
                    ),
                })

    return pd.DataFrame(records)


def build_ood_comparison(datasets):
    records = []

    for key, rows in align_rows(datasets, "ood"):
        query_id, scope = key

        record = {
            "query_id": query_id,
            "scope": scope,
            "query": rows["baseline"]["query"],
        }

        for version, row in rows.items():
            record[f"{version}_top1_document"] = (
                row["top1_document"]
            )

            record[f"{version}_top1_similarity"] = float(
                row["top1_similarity"]
            )

            record[f"{version}_latency_ms"] = float(
                row["latency_ms"]
            )

        for before, after in COMPARISONS:
            prefix = f"{before}_to_{after}"

            record[f"{prefix}_similarity_delta"] = (
                float(rows[after]["top1_similarity"])
                - float(rows[before]["top1_similarity"])
            )

        records.append(record)

    return pd.DataFrame(records)


def build_similarity_comparison(datasets):
    records = []

    for version in VERSIONS:
        frame = datasets[version]["similarity"].set_index(
            "domain"
        )

        in_domain = frame.loc["in_domain"]
        out_of_domain = frame.loc["out_of_domain"]

        records.append({
            "version": version,
            "in_domain_queries": int(
                in_domain["queries"]
            ),
            "ood_queries": int(
                out_of_domain["queries"]
            ),
            "in_domain_min": float(
                in_domain["minimum"]
            ),
            "in_domain_mean": float(
                in_domain["mean"]
            ),
            "in_domain_median": float(
                in_domain["median"]
            ),
            "in_domain_max": float(
                in_domain["maximum"]
            ),
            "ood_min": float(
                out_of_domain["minimum"]
            ),
            "ood_mean": float(
                out_of_domain["mean"]
            ),
            "ood_median": float(
                out_of_domain["median"]
            ),
            "ood_max": float(
                out_of_domain["maximum"]
            ),
            "mean_similarity_gap": (
                float(in_domain["mean"])
                - float(out_of_domain["mean"])
            ),
            "observed_separation_gap": (
                float(in_domain["minimum"])
                - float(out_of_domain["maximum"])
            ),
        })

    return pd.DataFrame(records)


def build_error_comparison(datasets):
    records = []

    for key, rows in align_rows(datasets, "metrics"):
        query_id, scope = key

        missing = {
            version: set(
                split_ids(row["missing_ids"])
            )
            for version, row in rows.items()
        }

        if not any(missing.values()):
            continue

        record = {
            "query_id": query_id,
            "scope": scope,
            "group": rows["baseline"]["group"],
            "expected_ids": rows["baseline"]["expected_ids"],
        }

        for version in VERSIONS:
            record[f"{version}_missing_ids"] = "|".join(
                sorted(missing[version])
            )

            record[f"{version}_missing_count"] = len(
                missing[version]
            )

            record[f"{version}_recall_at_5"] = float(
                rows[version]["Recall@5"]
            )

        for before, after in COMPARISONS:
            prefix = f"{before}_to_{after}"

            resolved = missing[before] - missing[after]
            introduced = missing[after] - missing[before]

            record[f"{prefix}_resolved_ids"] = "|".join(
                sorted(resolved)
            )

            record[f"{prefix}_new_missing_ids"] = "|".join(
                sorted(introduced)
            )

        records.append(record)

    return pd.DataFrame(records)


def build_latency_comparison(datasets):
    records = []

    for version in VERSIONS:
        groups = get_evaluation_groups(
            datasets[version]["metrics"]
        )

        for group_name, frame in groups.items():
            latency = frame["latency_ms"].astype(float)

            records.append({
                "version": version,
                "evaluation_group": group_name,
                "queries": len(frame),
                "mean_embedding_ms": frame[
                    "embedding_ms"
                ].astype(float).mean(),
                "mean_search_ms": frame[
                    "search_ms"
                ].astype(float).mean(),
                "mean_latency_ms": latency.mean(),
                "median_latency_ms": latency.median(),
                "p95_latency_ms": latency.quantile(0.95),
                "max_latency_ms": latency.max(),
            })

    return pd.DataFrame(records)


def validate_outputs(reports, datasets, hashes):
    heading("COMPARISON VERIFICATION")

    query_frame = reports["query_comparison.csv"]
    rank_frame = reports["document_rank_comparison.csv"]
    overlap = reports["retrieval_overlap.csv"]
    changes = reports["quality_change_counts.csv"]
    metric_changes = reports["metric_change_counts.csv"]

    expected_rank_rows = sum(
        len(split_ids(value))
        for value in datasets["baseline"][
            "metrics"
        ]["expected_ids"]
    )

    check(
        "All ranking evaluations compared",
        len(query_frame) == 69,
    )

    check(
        "All relevant document ranks compared",
        len(rank_frame) == expected_rank_rows,
    )

    check(
        "All pairwise overlap comparisons present",
        len(overlap) == 69 * len(COMPARISONS),
    )

    check(
        "Valid overlap ratios",
        overlap["overlap_ratio"].between(0, 1).all()
        and overlap["jaccard_similarity"]
        .between(0, 1).all(),
    )

    check(
        "Quality status counts consistent",
        (
            changes[
                [
                    "improved",
                    "degraded",
                    "mixed",
                    "unchanged",
                ]
            ].sum(axis=1)
            == changes["queries"]
        ).all(),
    )

    check(
        "Metric change counts consistent",
        (
            metric_changes[
                ["improved", "degraded", "unchanged"]
            ].sum(axis=1)
            == metric_changes["queries"]
        ).all(),
    )

    check(
        "All OOD queries compared",
        len(reports["ood_comparison.csv"]) == 3,
    )

    check(
        "All similarity versions compared",
        len(reports["similarity_comparison.csv"]) == 3,
    )

    check(
        "All latency groups compared",
        len(reports["latency_comparison.csv"]) == 18,
    )

    check(
        "All aggregate metrics compared",
        len(reports["metric_comparison.csv"])
        == 6 * (len(SUMMARY_METRICS) + 3),
    )

    check(
        "Original input files unchanged",
        all(
            sha256_file(path) == digest
            for path, digest in hashes.items()
        ),
    )


def save_reports(reports):
    heading("SAVE COMPARISON REPORTS")

    if OUTPUT_DIR.exists():
        raise FileExistsError(
            f"Output directory already exists: {OUTPUT_DIR}"
        )

    OUTPUT_DIR.mkdir(parents=True)

    for filename, frame in reports.items():
        path = OUTPUT_DIR / filename

        frame.to_csv(
            path,
            index=False,
            encoding="utf-8-sig",
        )

        restored = pd.read_csv(
            path,
            keep_default_na=False,
        )

        if (
            len(restored) != len(frame)
            or list(restored.columns) != list(frame.columns)
        ):
            raise RuntimeError(
                f"CSV verification failed: {filename}"
            )

        print(f"[SAVED] {filename} | Rows: {len(frame)}")


def print_summary(reports):
    heading("OVERALL RETRIEVAL QUALITY")

    metrics = reports["metric_comparison.csv"]

    selected_metrics = [
        "Hit@1",
        "Hit@3",
        "Hit@5",
        "Precision@3",
        "Recall@3",
        "Precision@5",
        "Recall@5",
        "MRR@5",
        "nDCG@5",
        "mean_latency_ms",
        "p95_latency_ms",
    ]

    overall = metrics[
        (metrics["evaluation_group"] == "Overall - unfiltered")
        & metrics["metric"].isin(selected_metrics)
    ].set_index("metric")

    overall = overall.loc[selected_metrics]

    print(
        overall[
            [
                "baseline",
                "cleaned",
                "semantic",
                "cleaned_to_semantic_delta",
            ]
        ].to_string(float_format=lambda value: f"{value:.6f}")
    )

    heading("QUERY QUALITY CHANGES")

    changes = reports["quality_change_counts.csv"]

    print(
        changes[
            changes["evaluation_group"] == "Overall - unfiltered"
        ][
            [
                "comparison",
                "queries",
                "improved",
                "degraded",
                "mixed",
                "unchanged",
            ]
        ].to_string(index=False)
    )

    heading("CLEANED TO SEMANTIC QUERY ANALYSIS")

    query_frame = reports["query_comparison.csv"]

    selected = query_frame[
        (query_frame["scope"] == "all")
        & (
            query_frame[
                "cleaned_to_semantic_quality_status"
            ] != "unchanged"
        )
    ]

    columns = [
        "query_id",
        "cleaned_to_semantic_quality_status",
        "cleaned_to_semantic_Hit@1_delta",
        "cleaned_to_semantic_Recall@5_delta",
        "cleaned_to_semantic_RR@5_delta",
        "cleaned_to_semantic_nDCG@5_delta",
    ]

    print(
        selected[columns].to_string(
            index=False,
            float_format=lambda value: f"{value:.6f}",
        )
    )

    heading("RELEVANT DOCUMENT RANK CHANGES")

    ranks = reports["document_rank_comparison.csv"]

    ranks = ranks[ranks["scope"] == "all"]

    for before, after in COMPARISONS:
        column = f"{before}_to_{after}_status"

        print()
        print(f"{before} -> {after}")
        print(ranks[column].value_counts().to_string())

    heading("RETRIEVAL OVERLAP")

    overlap = reports["retrieval_overlap.csv"]

    overlap = overlap[overlap["scope"] == "all"]

    overlap_summary = overlap.groupby(
        "comparison",
        sort=False,
    ).agg(
        queries=("query_id", "count"),
        top1_changes=("top1_changed", "sum"),
        ranking_changes=("ranking_changed", "sum"),
        mean_shared_documents=("shared_documents", "mean"),
        mean_overlap=("overlap_ratio", "mean"),
        mean_jaccard=("jaccard_similarity", "mean"),
    )

    print(
        overlap_summary.to_string(
            float_format=lambda value: f"{value:.6f}"
        )
    )

    heading("OUT-OF-DOMAIN SIMILARITY")

    print(
        reports["similarity_comparison.csv"][
            [
                "version",
                "in_domain_mean",
                "ood_mean",
                "mean_similarity_gap",
                "observed_separation_gap",
            ]
        ].to_string(
            index=False,
            float_format=lambda value: f"{value:.6f}",
        )
    )

    heading("INCOMPLETE RETRIEVALS")

    errors = reports["error_comparison.csv"]

    if not errors.empty:
        errors = errors[errors["scope"] == "all"]

        print(
            errors[
                [
                    "query_id",
                    "baseline_missing_ids",
                    "cleaned_missing_ids",
                    "semantic_missing_ids",
                ]
            ].to_string(index=False)
        )

        for version in VERSIONS:
            count = int(
                (errors[f"{version}_missing_count"] > 0).sum()
            )

            print(f"{version}: {count} incomplete queries")

    else:
        print("No incomplete retrievals.")


def main():
    started = time.perf_counter()

    CHECKS.clear()

    heading("KNOWLEDGE RETRIEVAL VERSION COMPARISON")

    if OUTPUT_DIR.exists():
        raise FileExistsError(
            f"Output directory already exists: {OUTPUT_DIR}"
        )

    datasets, hashes = load_data()

    validate_inputs(datasets)

    heading("BUILD COMPARISON REPORTS")

    query_comparison = build_query_comparison(datasets)

    reports = {
        "metric_comparison.csv":
            build_metric_comparison(datasets),

        "query_comparison.csv":
            query_comparison,

        "document_rank_comparison.csv":
            build_rank_comparison(datasets),

        "retrieval_overlap.csv":
            build_overlap_comparison(datasets),

        "quality_change_counts.csv":
            build_change_counts(query_comparison),

        "metric_change_counts.csv":
            build_metric_change_counts(query_comparison),

        "ood_comparison.csv":
            build_ood_comparison(datasets),

        "similarity_comparison.csv":
            build_similarity_comparison(datasets),

        "error_comparison.csv":
            build_error_comparison(datasets),

        "latency_comparison.csv":
            build_latency_comparison(datasets),
    }

    validate_outputs(
        reports,
        datasets,
        hashes,
    )

    print_summary(reports)

    reports["comparison_verification.csv"] = (
        pd.DataFrame(CHECKS)
    )

    reports["input_file_hashes.csv"] = pd.DataFrame([
        {
            "file": path.relative_to(ROOT).as_posix(),
            "sha256": digest,
        }
        for path, digest in hashes.items()
    ])

    save_reports(reports)

    elapsed = time.perf_counter() - started

    passed = sum(
        item["status"] == "PASS"
        for item in CHECKS
    )

    heading("FINAL COMPARISON STATUS")

    print(f"Versions compared: {len(VERSIONS)}")
    print(f"Input files: {len(hashes)}")
    print("Ranking evaluations per version: 69")
    print("In-domain queries: 33")
    print("Out-of-domain queries: 3")
    print(
        "Relevant document rank comparisons:",
        len(reports["document_rank_comparison.csv"]),
    )
    print(f"Pairwise comparisons: {len(COMPARISONS)}")
    print(f"Validation: {passed}/{len(CHECKS)} PASS")
    print(f"Output files: {len(reports)}")
    print(f"Output directory: {OUTPUT_DIR.relative_to(ROOT)}")
    print(f"Execution time: {elapsed:.4f}s")

    print()
    print("SYSTEM STATUS")
    print("Original evaluation files modified: No")
    print("Knowledge base modified: No")
    print("FAISS index modified: No")
    print("ML model modified: No")
    print("Embedding model loaded: No")
    print("Evaluation benchmark modified: No")
    print("Similarity threshold tuned: No")

    print()
    print("LIMITATIONS")
    print("Project-authored relevance judgments.")
    print("Only three out-of-domain queries.")
    print("Latency measured in separate execution runs.")
    print("Semantic source review remains pending.")
    print("No independent statistical significance test.")

    print()
    print("[PASS] Three-version comparison completed.")


if __name__ == "__main__":
    main()
