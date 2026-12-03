import hashlib
import json
import time
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]

DATASET_DIR = (
    ROOT / "knowledge_base"
    / "evaluation" / "frozen_split"
)

KNOWLEDGE_PATH = (
    ROOT / "knowledge_base"
    / "processed" / "knowledge_documents.json"
)

REVISED_PATH = (
    ROOT / "results" / "rag"
    / "evaluation_audit" / "query_revision"
    / "revised_queries.json"
)

ORIGINAL_PATH = (
    ROOT / "knowledge_base"
    / "evaluation" / "knowledge_evaluation.json"
)

OUTPUT_DIR = (
    ROOT / "results" / "rag"
    / "evaluation_validation"
)

OUTPUT_PATH = OUTPUT_DIR / "validation_summary.json"

EXPECTED_KNOWLEDGE_HASH = (
    "E7E69AA6567B77A00866BB519ADED38EE0"
    "CEDE393DC720ADFBEA1ECD10D81217"
)

GROUP_TARGETS = {
    "development": {
        "source_based": 39,
        "project_derived": 25,
        "combined": 12,
        "out_of_domain": 8,
    },
    "holdout": {
        "source_based": 15,
        "project_derived": 11,
        "combined": 6,
        "out_of_domain": 4,
    },
}

checks = []


def heading(title):

    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


def require(condition, message):

    checks.append(bool(condition))

    if not condition:

        print(f"[FAIL] {message}")

        raise RuntimeError(message)

    print(f"[PASS] {message}")


def load_json(path):

    return json.loads(
        path.read_text(encoding="utf-8-sig")
    )


def digest(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def normalize(text):

    return " ".join(
        text.casefold().split()
    )


def document_coverage(queries):

    return {
        doc_id
        for query in queries
        for doc_id in query["relevant_ids"]
    }


def validate_query(query, valid_docs):

    query_id = query["query_id"]

    grades = query["relevance_grades"]

    require(
        isinstance(query["query"], str)
        and bool(query["query"].strip()),
        f"{query_id}: valid query text",
    )

    require(
        query["group"] in GROUP_TARGETS["development"],
        f"{query_id}: valid group",
    )

    require(
        query["difficulty"] in {
            "easy", "medium", "hard"
        },
        f"{query_id}: valid difficulty",
    )

    require(
        query["origin"] in {"original", "new"},
        f"{query_id}: valid origin",
    )

    require(
        bool(query["query_family"])
        and bool(query["split_block"]),
        f"{query_id}: family and block available",
    )

    require(
        set(grades).issubset(valid_docs),
        f"{query_id}: valid document references",
    )

    require(
        all(
            type(grade) is int
            and grade in (0, 1, 2, 3)
            for grade in grades.values()
        ),
        f"{query_id}: valid relevance grades",
    )

    positives = {
        doc_id
        for doc_id, grade in grades.items()
        if grade >= 2
    }

    require(
        set(query["relevant_ids"]) == positives
        and len(query["relevant_ids"]) == len(positives),
        f"{query_id}: binary relevance consistency",
    )

    require(
        all(
            doc_id in grades
            and grades[doc_id] <= 1
            for doc_id in query["hard_negative_ids"]
        ),
        f"{query_id}: valid hard negatives",
    )

    is_ood = query["group"] == "out_of_domain"

    require(
        bool(positives) == (not is_ood),
        f"{query_id}: relevance behavior",
    )

    require(
        query["expected_behavior"]
        == ("abstain" if is_ood else "retrieve"),
        f"{query_id}: expected behavior",
    )

    require(
        query["label_status"] == "proposed"
        and query["label_completeness"] == "partial",
        f"{query_id}: label limitations preserved",
    )


def summarize_dataset(
    name,
    queries,
    valid_docs,
):

    grades = Counter(
        grade
        for query in queries
        for grade in query[
            "relevance_grades"
        ].values()
    )

    total_pairs = (
        len(queries) * len(valid_docs)
    )

    assessed_pairs = sum(grades.values())

    unassessed_pairs = (
        total_pairs - assessed_pairs
    )

    positive_pairs = (
        grades[2] + grades[3]
    )

    covered_docs = document_coverage(queries)

    uncovered_docs = sorted(
        valid_docs - covered_docs
    )

    summary = {
        "queries": len(queries),

        "in_domain_queries": sum(
            q["group"] != "out_of_domain"
            for q in queries
        ),

        "out_of_domain_queries": sum(
            q["group"] == "out_of_domain"
            for q in queries
        ),

        "query_families": len({
            q["query_family"]
            for q in queries
        }),

        "split_blocks": len({
            q["split_block"]
            for q in queries
        }),

        "group_counts": dict(
            Counter(q["group"] for q in queries)
        ),

        "difficulty_counts": dict(
            Counter(q["difficulty"] for q in queries)
        ),

        "total_query_document_pairs": total_pairs,

        "assessed_pairs": assessed_pairs,

        "unassessed_pairs": unassessed_pairs,

        "assessment_coverage_percent": round(
            assessed_pairs / total_pairs * 100,
            4,
        ),

        "grade_distribution": {
            str(grade): grades[grade]
            for grade in range(4)
        },

        "positive_pairs": positive_pairs,

        "covered_documents": len(covered_docs),

        "uncovered_documents": uncovered_docs,

        "document_coverage_percent": round(
            len(covered_docs) / len(valid_docs) * 100,
            4,
        ),

        "queries_with_hard_negatives": sum(
            bool(q["hard_negative_ids"])
            for q in queries
        ),
    }

    heading(name)

    print(f"Queries: {len(queries)}")

    print(
        f"In-domain queries: "
        f"{summary['in_domain_queries']}"
    )

    print(
        f"Out-of-domain queries: "
        f"{summary['out_of_domain_queries']}"
    )

    print(
        f"Query families: "
        f"{summary['query_families']}"
    )

    print(
        f"Split blocks: "
        f"{summary['split_blocks']}"
    )

    print("\nRelevance assessment:")

    print(f"Total pairs:      {total_pairs}")

    print(f"Assessed pairs:   {assessed_pairs}")

    print(f"Unassessed pairs: {unassessed_pairs}")

    print(
        f"Assessment coverage: "
        f"{summary['assessment_coverage_percent']:.2f}%"
    )

    print("\nGrade distribution:")

    for grade in range(4):

        print(
            f"Grade {grade}: "
            f"{grades[grade]}"
        )

    print(f"\nPositive pairs: {positive_pairs}")

    print(
        f"Document coverage: "
        f"{len(covered_docs)}/{len(valid_docs)}"
    )

    print(
        "Uncovered documents: "
        + (
            ", ".join(uncovered_docs)
            or "None"
        )
    )

    print(
        "Queries with hard negatives: "
        f"{summary['queries_with_hard_negatives']}"
    )

    return summary


def main():

    start = time.perf_counter()

    checks.clear()

    heading("Evaluation Dataset Validation")

    manifest_path = (
        DATASET_DIR / "split_manifest.json"
    )

    dataset_paths = {
        "development_queries.json":
            DATASET_DIR / "development_queries.json",

        "holdout_queries.json":
            DATASET_DIR / "holdout_queries.json",

        "evaluation_queries.json":
            DATASET_DIR / "evaluation_queries.json",
    }

    protected_paths = [
        *dataset_paths.values(),
        manifest_path,
        KNOWLEDGE_PATH,
        REVISED_PATH,
        ORIGINAL_PATH,
    ]

    for path in protected_paths:

        require(
            path.is_file(),
            f"Required file exists: {path.name}",
        )

    require(
        not OUTPUT_PATH.exists(),
        "Validation output does not already exist",
    )

    protected_hashes = {
        path: digest(path)
        for path in protected_paths
    }

    heading("File Integrity Verification")

    manifest = load_json(manifest_path)

    for filename, path in dataset_paths.items():

        require(
            digest(path)
            == manifest["output_sha256"][filename],
            f"{filename}: SHA-256 verified",
        )

    require(
        digest(REVISED_PATH)
        == manifest["input_sha256"],
        "Revised input hash verified",
    )

    require(
        digest(KNOWLEDGE_PATH).upper()
        == EXPECTED_KNOWLEDGE_HASH,
        "Knowledge base checkpoint verified",
    )

    development = load_json(
        dataset_paths["development_queries.json"]
    )

    holdout = load_json(
        dataset_paths["holdout_queries.json"]
    )

    all_queries = load_json(
        dataset_paths["evaluation_queries.json"]
    )

    revised = load_json(REVISED_PATH)

    original = load_json(ORIGINAL_PATH)

    documents = load_json(KNOWLEDGE_PATH)

    valid_docs = {
        doc["document_id"]
        for doc in documents
    }

    heading("Dataset Structure Validation")

    require(
        len(documents) == len(valid_docs) == 44,
        "44 unique knowledge documents",
    )

    require(
        len(all_queries) == 120,
        "120 evaluation queries",
    )

    require(
        len(development) == 84,
        "84 development queries",
    )

    require(
        len(holdout) == 36,
        "36 holdout queries",
    )

    require(
        len(revised) == 120,
        "120 revised input queries",
    )

    require(
        len(original) == 36,
        "36 original queries",
    )

    expected_ids = {
        f"Q-{number:03d}"
        for number in range(1, 121)
    }

    require(
        {
            q["query_id"]
            for q in all_queries
        } == expected_ids,
        "Complete evaluation query IDs",
    )

    require(
        len({
            normalize(q["query"])
            for q in all_queries
        }) == 120,
        "No exact normalized duplicates",
    )

    sort_key = lambda q: q["query_id"]

    require(
        sorted(
            development + holdout,
            key=sort_key,
        )
        == sorted(all_queries, key=sort_key),
        "Split files match full evaluation dataset",
    )

    heading("Original Query Preservation")

    original_map = {
        q["query_id"]: q
        for q in original
    }

    revised_map = {
        q["query_id"]: q
        for q in revised
    }

    development_ids = {
        q["query_id"]
        for q in development
    }

    require(
        set(original_map).issubset(development_ids),
        "All original queries remain in development",
    )

    for query in all_queries:

        query_id = query["query_id"]

        current = {
            key: value
            for key, value in query.items()
            if key not in {"split", "split_block"}
        }

        previous = {
            key: value
            for key, value in revised_map[
                query_id
            ].items()
            if key not in {"split", "split_block"}
        }

        require(
            current == previous,
            f"{query_id}: revised metadata preserved",
        )

        if query_id in original_map:

            require(
                query["query"]
                == original_map[query_id]["query"],
                f"{query_id}: original text preserved",
            )

            require(
                query["original_relevant_ids"]
                == original_map[
                    query_id
                ]["relevant_ids"],
                f"{query_id}: original labels preserved",
            )

    heading("Split Leakage Validation")

    for field in (
        "query_id",
        "query_family",
        "split_block",
    ):

        dev_values = {
            q[field] for q in development
        }

        hold_values = {
            q[field] for q in holdout
        }

        require(
            not dev_values.intersection(hold_values),
            f"No cross-split {field} overlap",
        )

    require(
        all(
            q["origin"] == "new"
            for q in holdout
        ),
        "Holdout contains only new queries",
    )

    for name, queries in (
        ("development", development),
        ("holdout", holdout),
    ):

        require(
            all(
                q["split"] == name
                for q in queries
            ),
            f"{name}: split assignments verified",
        )

        require(
            Counter(
                q["group"]
                for q in queries
            ) == GROUP_TARGETS[name],
            f"{name}: group targets verified",
        )

    heading("Relevance Metadata Validation")

    for query in all_queries:

        validate_query(
            query,
            valid_docs,
        )

    require(
        document_coverage(all_queries) == valid_docs,
        "Full evaluation document coverage",
    )

    heading("Manifest Validation")

    for name, queries in (
        ("development", development),
        ("holdout", holdout),
    ):

        require(
            dict(
                Counter(q["group"] for q in queries)
            ) == manifest["group_counts"][name],
            f"{name}: manifest group counts verified",
        )

        require(
            dict(
                Counter(
                    q["difficulty"]
                    for q in queries
                )
            ) == manifest["difficulty_counts"][name],
            f"{name}: manifest difficulty counts verified",
        )

    require(
        sorted({
            q["split_block"]
            for q in holdout
        }) == manifest["holdout_blocks"],
        "Manifest holdout blocks verified",
    )

    require(
        manifest["label_status"] == "proposed"
        and manifest["label_completeness"] == "partial",
        "Manifest label limitations preserved",
    )

    require(
        manifest["holdout_type"]
        == "internal_model_assisted",
        "Internal holdout status preserved",
    )

    summary = {
        "full_dataset": summarize_dataset(
            "Full Dataset Statistics",
            all_queries,
            valid_docs,
        ),

        "development": summarize_dataset(
            "Development Dataset Statistics",
            development,
            valid_docs,
        ),

        "holdout": summarize_dataset(
            "Holdout Dataset Statistics",
            holdout,
            valid_docs,
        ),

        "label_status": "proposed",

        "label_completeness": "partial",

        "holdout_type": "internal_model_assisted",

        "binary_relevance_threshold": 2,

        "limitations": [
            "Unassessed pairs are not confirmed negatives.",
            "Relevance labels are not independently approved.",
            "Family separation does not prove complete semantic independence.",
            "Holdout must not be used for parameter selection.",
            "Document coverage is not retrieval performance.",
        ],
    }

    heading("Protected Input Verification")

    for path, expected_hash in protected_hashes.items():

        require(
            digest(path) == expected_hash,
            f"Unchanged input: {path.name}",
        )

    summary["input_sha256"] = {
        str(path.relative_to(ROOT)): expected_hash
        for path, expected_hash
        in protected_hashes.items()
    }

    summary["validation"] = {
        "status": "passed",
        "total_checks": len(checks),
        "passed_checks": sum(checks),
        "failed_checks": len(checks) - sum(checks),
    }

    heading("Saving Validation Results")

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    with OUTPUT_PATH.open(
        "x",
        encoding="utf-8",
    ) as file:

        json.dump(
            summary,
            file,
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        )

    if load_json(OUTPUT_PATH) != summary:

        raise RuntimeError(
            "Validation summary round-trip failed"
        )

    print(
        "[PASS] Validation summary round-trip verified"
    )

    heading("Final Validation Status")

    print(f"Total checks: {len(checks)}")

    print(f"Passed checks: {sum(checks)}")

    print(
        f"Failed checks: "
        f"{len(checks) - sum(checks)}"
    )

    print(
        f"Execution time: "
        f"{time.perf_counter() - start:.4f} s"
    )

    print("\nDataset integrity: VERIFIED")

    print("Defined family overlap: NONE")

    print("Label status: PROPOSED")

    print("Label completeness: PARTIAL")

    print("Independent label approval: NO")

    print("Holdout retrieval evaluation performed: NO")

    print("Frozen dataset modified: NO")

    print("Knowledge base modified: NO")

    print(f"\n[SAVED] {OUTPUT_PATH}")

    print(
        "\nEvaluation dataset validation "
        "completed successfully."
    )


if __name__ == "__main__":
    main()