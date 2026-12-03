
import hashlib
import json
import time
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]

EVALUATION_PATH = (
    ROOT / "knowledge_base" / "evaluation"
    / "knowledge_evaluation.json"
)

KNOWLEDGE_PATH = (
    ROOT / "knowledge_base" / "processed"
    / "knowledge_documents.json"
)

OUTPUT_DIR = ROOT / "results" / "rag" / "evaluation_audit"

EXPECTED_HASHES = {
    EVALUATION_PATH:
        "96AA7B777CE84AD78FCED7B44592329506FEE0CE200C31BC2785E26B3E797974",
    KNOWLEDGE_PATH:
        "E7E69AA6567B77A00866BB519ADED38EE0CEDE393DC720ADFBEA1ECD10D81217",
}

EXPECTED_GROUPS = {
    "source_based": 18,
    "project_derived": 12,
    "combined": 3,
    "out_of_domain": 3,
}

REQUIRED_QUERY_FIELDS = {
    "query_id",
    "group",
    "query",
    "relevant_ids",
}

REQUIRED_DOCUMENT_FIELDS = {
    "document_id",
    "knowledge_type",
    "topic",
    "title",
    "content",
}

checks = []


def heading(title):
    print(f"\n{title}")
    print("=" * 70)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest().upper()


def load_json(path):
    with path.open("r", encoding="utf-8-sig") as file:
        return json.load(file)


def normalize(text):
    return " ".join(text.lower().split())


def check(name, condition, details=""):
    passed = bool(condition)

    checks.append({
        "check": name,
        "status": "PASS" if passed else "FAIL",
        "details": details,
    })

    status = "PASS" if passed else "FAIL"
    print(f"[{status}] {name}")

    if not passed:
        raise RuntimeError(f"{name}: {details}")


def main():
    start = time.perf_counter()

    heading("EVALUATION COVERAGE ANALYSIS")

    for path in EXPECTED_HASHES:
        check(
            f"File exists: {path.name}",
            path.is_file(),
        )

        check(
            f"Baseline hash verified: {path.name}",
            sha256(path) == EXPECTED_HASHES[path],
        )

    queries = load_json(EVALUATION_PATH)
    documents = load_json(KNOWLEDGE_PATH)

    heading("DATASET STRUCTURE VALIDATION")

    check("Evaluation root is an array", isinstance(queries, list))
    check("Knowledge root is an array", isinstance(documents, list))

    check("Expected query count", len(queries) == 36)
    check("Expected document count", len(documents) == 44)

    check(
        "Required query fields",
        all(
            isinstance(q, dict)
            and REQUIRED_QUERY_FIELDS.issubset(q)
            for q in queries
        ),
    )

    check(
        "Required document fields",
        all(
            isinstance(d, dict)
            and REQUIRED_DOCUMENT_FIELDS.issubset(d)
            for d in documents
        ),
    )

    check(
        "Valid query field types",
        all(
            isinstance(q["query_id"], str)
            and isinstance(q["group"], str)
            and isinstance(q["query"], str)
            and isinstance(q["relevant_ids"], list)
            and all(
                isinstance(doc_id, str)
                for doc_id in q["relevant_ids"]
            )
            for q in queries
        ),
    )

    check(
        "Valid document field types",
        all(
            all(
                isinstance(d[field], str)
                and d[field].strip()
                for field in REQUIRED_DOCUMENT_FIELDS
            )
            for d in documents
        ),
    )

    query_ids = [q["query_id"] for q in queries]

    document_ids = [d["document_id"] for d in documents]

    document_map = {
        d["document_id"]: d
        for d in documents
    }

    check(
        "Unique query IDs",
        len(query_ids) == len(set(query_ids)),
    )

    check(
        "Unique document IDs",
        len(document_ids) == len(set(document_ids)),
    )

    check(
        "Expected query ID sequence",
        set(query_ids) == {
            f"Q-{i:03d}" for i in range(1, 37)
        },
    )

    check(
        "Expected document IDs",
        set(document_ids) == (
            {f"KN-{i:03d}" for i in range(1, 33)}
            | {f"PB-{i:03d}" for i in range(1, 13)}
        ),
    )

    check(
        "Nonempty query texts",
        all(q["query"].strip() for q in queries),
    )

    normalized_queries = [
        normalize(q["query"]) for q in queries
    ]

    check(
        "No exact normalized query duplicates",
        len(normalized_queries)
        == len(set(normalized_queries)),
    )

    group_counts = Counter(
        q["group"] for q in queries
    )

    check(
        "Expected query group distribution",
        dict(group_counts) == EXPECTED_GROUPS,
    )

    document_types = Counter(
        d["knowledge_type"] for d in documents
    )

    check(
        "Expected document type distribution",
        dict(document_types) == {
            "source_based": 32,
            "project_derived": 12,
        },
    )

    check(
        "No duplicate relevance labels",
        all(
            len(q["relevant_ids"])
            == len(set(q["relevant_ids"]))
            for q in queries
        ),
    )

    unknown_ids = {
        doc_id
        for q in queries
        for doc_id in q["relevant_ids"]
        if doc_id not in document_map
    }

    check(
        "All relevance labels reference existing documents",
        not unknown_ids,
        str(sorted(unknown_ids)),
    )

    check(
        "All in-domain queries have relevance labels",
        all(
            q["relevant_ids"]
            for q in queries
            if q["group"] != "out_of_domain"
        ),
    )

    check(
        "All OOD queries have empty relevance labels",
        all(
            not q["relevant_ids"]
            for q in queries
            if q["group"] == "out_of_domain"
        ),
    )

    check(
        "Source query labels match document type",
        all(
            document_map[doc_id]["knowledge_type"]
            == "source_based"
            for q in queries
            if q["group"] == "source_based"
            for doc_id in q["relevant_ids"]
        ),
    )

    check(
        "Playbook query labels match document type",
        all(
            document_map[doc_id]["knowledge_type"]
            == "project_derived"
            for q in queries
            if q["group"] == "project_derived"
            for doc_id in q["relevant_ids"]
        ),
    )

    check(
        "Combined queries reference both document types",
        all(
            {
                document_map[doc_id]["knowledge_type"]
                for doc_id in q["relevant_ids"]
            } == {"source_based", "project_derived"}
            for q in queries
            if q["group"] == "combined"
        ),
    )

    heading("DOCUMENT COVERAGE ANALYSIS")

    references = defaultdict(list)
    reference_groups = defaultdict(list)

    query_rows = []
    label_rows = []

    for query in queries:
        relevant_ids = query["relevant_ids"]

        query_rows.append({
            "query_id": query["query_id"],
            "group": query["group"],
            "query": query["query"],
            "word_count": len(query["query"].split()),
            "character_count": len(query["query"]),
            "relevant_count": len(relevant_ids),
            "relevant_ids": " | ".join(relevant_ids),
            "source_count": sum(
                document_map[doc_id]["knowledge_type"]
                == "source_based"
                for doc_id in relevant_ids
            ),
            "playbook_count": sum(
                document_map[doc_id]["knowledge_type"]
                == "project_derived"
                for doc_id in relevant_ids
            ),
        })

        for doc_id in relevant_ids:
            references[doc_id].append(query["query_id"])
            reference_groups[doc_id].append(query["group"])

            document = document_map[doc_id]

            label_rows.append({
                "query_id": query["query_id"],
                "group": query["group"],
                "query": query["query"],
                "document_id": doc_id,
                "knowledge_type": document["knowledge_type"],
                "topic": document["topic"],
                "title": document["title"],
                "document_content": document["content"],
                "semantic_review_status": "PENDING",
            })

    coverage_rows = []

    for document in documents:
        doc_id = document["document_id"]
        count = len(references[doc_id])

        if count == 0:
            status = "UNCOVERED"
        elif count == 1:
            status = "SINGLE_REFERENCE"
        else:
            status = "MULTIPLE_REFERENCES"

        coverage_rows.append({
            "document_id": doc_id,
            "knowledge_type": document["knowledge_type"],
            "topic": document["topic"],
            "title": document["title"],
            "reference_count": count,
            "query_ids": " | ".join(references[doc_id]),
            "query_groups": " | ".join(
                sorted(set(reference_groups[doc_id]))
            ),
            "coverage_status": status,
        })

    coverage_df = pd.DataFrame(coverage_rows)
    query_df = pd.DataFrame(query_rows)
    labels_df = pd.DataFrame(label_rows)

    coverage_df = coverage_df.sort_values(
        ["reference_count", "document_id"],
        ascending=[False, True],
    )

    print(
        coverage_df[
            [
                "document_id",
                "topic",
                "reference_count",
                "coverage_status",
            ]
        ].to_string(index=False)
    )

    heading("COVERAGE SUMMARY BY DOCUMENT TYPE")

    summary_rows = []

    for name in ["overall", "source_based", "project_derived"]:

        subset = (
            coverage_df
            if name == "overall"
            else coverage_df[
                coverage_df["knowledge_type"] == name
            ]
        )

        total = len(subset)
        covered = int((subset["reference_count"] > 0).sum())
        uncovered = total - covered

        summary_rows.append({
            "knowledge_type": name,
            "total_documents": total,
            "covered_documents": covered,
            "uncovered_documents": uncovered,
            "coverage_pct": round(covered / total * 100, 4),
            "single_reference_documents": int(
                (subset["reference_count"] == 1).sum()
            ),
            "multiple_reference_documents": int(
                (subset["reference_count"] > 1).sum()
            ),
            "total_references": int(
                subset["reference_count"].sum()
            ),
        })

    summary_df = pd.DataFrame(summary_rows)

    print(summary_df.to_string(index=False))

    heading("UNCOVERED KNOWLEDGE DOCUMENTS")

    uncovered_df = coverage_df[
        coverage_df["reference_count"] == 0
    ].copy()

    print(
        uncovered_df[
            ["document_id", "topic", "title"]
        ].to_string(index=False)
    )

    for doc_id in uncovered_df["document_id"]:
        document = document_map[doc_id]

        print(f"\n{doc_id}: {document['title']}")
        print(f"Content: {document['content']}")

        for limitation in document.get("limitations", []):
            print(f"  - {limitation}")

    heading("QUERY GROUP STATISTICS")

    group_rows = []

    for group, subset in query_df.groupby("group"):
        group_rows.append({
            "group": group,
            "query_count": len(subset),
            "mean_word_count": round(
                subset["word_count"].mean(), 4
            ),
            "min_relevant_count": int(
                subset["relevant_count"].min()
            ),
            "max_relevant_count": int(
                subset["relevant_count"].max()
            ),
            "mean_relevant_count": round(
                subset["relevant_count"].mean(), 4
            ),
            "total_references": int(
                subset["relevant_count"].sum()
            ),
        })

    group_df = pd.DataFrame(group_rows)

    print(group_df.to_string(index=False))

    heading("RELEVANCE LABEL DISTRIBUTION")

    in_domain = query_df[
        query_df["group"] != "out_of_domain"
    ]

    distribution = (
        in_domain["relevant_count"]
        .value_counts()
        .sort_index()
    )

    for label_count, query_count in distribution.items():
        print(
            f"{label_count} relevant documents: "
            f"{query_count} queries"
        )

    heading("TOPIC COVERAGE")

    topic_df = (
        coverage_df
        .assign(
            covered=lambda df: df["reference_count"] > 0
        )
        .groupby("topic", as_index=False)
        .agg(
            document_count=("document_id", "count"),
            covered_documents=("covered", "sum"),
            total_references=("reference_count", "sum"),
        )
    )

    topic_df["coverage_pct"] = (
        topic_df["covered_documents"]
        / topic_df["document_count"] * 100
    ).round(4)

    print(topic_df.to_string(index=False))

    heading("ANALYSIS VERIFICATION")

    covered_count = int(
        (coverage_df["reference_count"] > 0).sum()
    )

    total_references = sum(
        len(q["relevant_ids"]) for q in queries
    )

    check(
        "Coverage includes every document",
        len(coverage_df) == len(documents),
    )

    check(
        "Query analysis includes every query",
        len(query_df) == len(queries),
    )

    check(
        "Reference totals are consistent",
        int(coverage_df["reference_count"].sum())
        == total_references
        == len(labels_df),
    )

    check(
        "Covered and uncovered totals are consistent",
        covered_count + len(uncovered_df)
        == len(documents),
    )

    check(
        "Expected baseline coverage reproduced",
        covered_count == 41,
    )

    check(
        "Expected uncovered documents reproduced",
        set(uncovered_df["document_id"])
        == {"KN-007", "KN-009", "KN-027"},
    )

    for path, expected_hash in EXPECTED_HASHES.items():
        check(
            f"Input unchanged: {path.name}",
            sha256(path) == expected_hash,
        )

    heading("SAVING ANALYSIS RESULTS")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    outputs = {
        "document_coverage.csv": coverage_df,
        "coverage_summary.csv": summary_df,
        "uncovered_documents.csv": uncovered_df,
        "query_analysis.csv": query_df,
        "query_group_statistics.csv": group_df,
        "topic_coverage.csv": topic_df,
        "relevance_label_audit.csv": labels_df,
    }

    for filename, dataframe in outputs.items():
        path = OUTPUT_DIR / filename

        dataframe.to_csv(
            path,
            index=False,
            encoding="utf-8-sig",
        )

        print(f"[SAVED] {filename}")

    check(
        "Analysis output files created",
        all(
            (OUTPUT_DIR / filename).is_file()
            and (OUTPUT_DIR / filename).stat().st_size > 0
            for filename in outputs
        ),
    )

    verification_path = (
        OUTPUT_DIR / "coverage_verification.csv"
    )

    pd.DataFrame(checks).to_csv(
        verification_path,
        index=False,
        encoding="utf-8-sig",
    )

    print("[SAVED] coverage_verification.csv")

    passed = sum(
        item["status"] == "PASS"
        for item in checks
    )

    elapsed = time.perf_counter() - start

    heading("FINAL COVERAGE STATUS")

    print(f"Total queries: {len(queries)}")
    print(f"In-domain queries: {len(in_domain)}")
    print(f"Out-of-domain queries: {group_counts['out_of_domain']}")
    print(f"Total documents: {len(documents)}")
    print(f"Covered documents: {covered_count}")
    print(f"Uncovered documents: {len(uncovered_df)}")
    print(f"Coverage: {covered_count / len(documents):.2%}")
    print(f"Total relevance references: {total_references}")
    print(f"Mean labels per in-domain query: "
          f"{total_references / len(in_domain):.4f}")

    print(f"Total checks: {len(checks)}")
    print(f"Passed checks: {passed}")
    print(f"Failed checks: {len(checks) - passed}")
    print(f"Output files: {len(outputs) + 1}")
    print(f"Execution time: {elapsed:.4f} s")

    print("Evaluation dataset modified: No")
    print("Knowledge base modified: No")
    print("Model modified: No")
    print("Index modified: No")
    print("Semantic relevance review completed: No")

    print(
        "\n[PASS] Knowledge coverage analysis "
        "completed successfully."
    )


if __name__ == "__main__":
    main()
