
import hashlib
import json
import time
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

OUTPUT_DIR = (
    ROOT / "results" / "rag" / "evaluation_audit"
)

OUTPUT_PATH = OUTPUT_DIR / "relevance_matrix.csv"

EXPECTED_HASHES = {
    EVALUATION_PATH:
        "96AA7B777CE84AD78FCED7B44592329506FEE0CE200C31BC2785E26B3E797974",
    KNOWLEDGE_PATH:
        "E7E69AA6567B77A00866BB519ADED38EE0CEDE393DC720ADFBEA1ECD10D81217",
}


PROPOSED_GRADES = {
    "Q-003": {
        "KN-003": (3, "Direct SCA fraud-rate evidence"),
        "KN-018": (2, "E-commerce authentication context"),
        "KN-004": (2, "Authentication exemption conditions"),
        "KN-020": (2, "Potential exemption-related fraud"),
    },

    "Q-006": {
        "KN-006": (3, "Direct dispute and fraud distinction"),
        "KN-007": (2, "Claim-specific evidence requirements"),
        "KN-015": (1, "Dispute outcome uncertainty"),
    },

    "Q-008": {
        "KN-010": (3, "Authorization is not proof"),
        "KN-011": (2, "Authorized counterfeit payment context"),
        "KN-017": (2, "Additional verification evidence"),
        "KN-015": (1, "Indirect dispute outcome uncertainty"),
    },

    "Q-015": {
        "KN-024": (3, "Account takeover definition"),
        "KN-030": (3, "Account control versus instrument misuse"),
        "KN-032": (2, "Credential compromise mechanisms"),
        "KN-031": (2, "Digital instrument misuse context"),
    },

    "Q-026": {
        "PB-008": (3, "Limited historical observations"),
        "PB-001": (2, "Validity of historical spending statistics"),
        "PB-007": (2, "Historical observation sufficiency"),
    },

    "Q-031": {
        "KN-004": (3, "Authentication exemption conditions"),
        "KN-020": (2, "Small payment fraud hypothesis"),
        "PB-002": (3, "Suspicious low-value payment review"),
        "PB-003": (3, "Concentrated transaction activity"),
    },

    "Q-032": {
        "KN-005": (3, "Verification code protection"),
        "KN-025": (3, "Card number masking"),
        "PB-012": (3, "Mandatory sensitive data protection"),
    },

    "Q-033": {
        "KN-002": (3, "Historical evidence eligibility and linkage"),
        "KN-010": (2, "Authorization evidence limitations"),
        "PB-010": (3, "Historical similarity limitations"),
    },
}


def heading(title):
    print(f"\n{title}")
    print("=" * 70)


def sha256(path):
    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest().upper()


def load_json(path):
    with path.open(
        "r", encoding="utf-8-sig"
    ) as file:
        return json.load(file)


def require(condition, message):
    if not condition:
        raise RuntimeError(message)

    print(f"[PASS] {message}")


def main():
    start = time.perf_counter()

    heading("RELEVANCE AUDIT INITIALIZATION")

    for path, expected_hash in EXPECTED_HASHES.items():

        require(
            path.is_file(),
            f"Input exists: {path.name}",
        )

        require(
            sha256(path) == expected_hash,
            f"Input hash verified: {path.name}",
        )

    queries = load_json(EVALUATION_PATH)
    documents = load_json(KNOWLEDGE_PATH)

    require(
        isinstance(queries, list) and len(queries) == 36,
        "Expected evaluation structure",
    )

    require(
        isinstance(documents, list) and len(documents) == 44,
        "Expected knowledge structure",
    )

    query_ids = {
        query["query_id"] for query in queries
    }

    document_ids = {
        document["document_id"] for document in documents
    }

    require(
        len(query_ids) == 36,
        "Unique query IDs",
    )

    require(
        len(document_ids) == 44,
        "Unique document IDs",
    )

    require(
        set(PROPOSED_GRADES).issubset(query_ids),
        "Proposed query IDs are valid",
    )

    require(
        all(
            doc_id in document_ids
            for assignments in PROPOSED_GRADES.values()
            for doc_id in assignments
        ),
        "Proposed document IDs are valid",
    )

    require(
        all(
            isinstance(grade, int)
            and 0 <= grade <= 3
            and bool(reason.strip())
            for assignments in PROPOSED_GRADES.values()
            for grade, reason in assignments.values()
        ),
        "Proposed relevance grades are valid",
    )

    heading("BUILDING RELEVANCE MATRIX")

    rows = []

    for query in queries:

        query_id = query["query_id"]

        original_ids = set(
            query["relevant_ids"]
        )

        assignments = PROPOSED_GRADES.get(
            query_id, {}
        )

        for document in documents:

            doc_id = document["document_id"]

            original_relevant = int(
                doc_id in original_ids
            )

            proposed_grade = None
            proposed_binary = None
            rationale = ""
            review_status = "PENDING"
            change_type = "UNASSESSED"

            if doc_id in assignments:

                proposed_grade, rationale = (
                    assignments[doc_id]
                )

                proposed_binary = int(
                    proposed_grade >= 2
                )

                review_status = "PROPOSED"

                if original_relevant == proposed_binary:

                    change_type = (
                        "KEEP_RELEVANT"
                        if original_relevant
                        else "KEEP_NONRELEVANT"
                    )

                elif proposed_binary == 1:

                    change_type = "ADD_RELEVANT"

                else:

                    change_type = "DOWNGRADE_RELEVANCE"

            rows.append({
                "query_id": query_id,
                "query_group": query["group"],
                "query": query["query"],
                "document_id": doc_id,
                "knowledge_type": document["knowledge_type"],
                "topic": document["topic"],
                "title": document["title"],
                "document_content": document["content"],
                "limitations": " | ".join(
                    document.get("limitations", [])
                ),
                "original_relevant": original_relevant,
                "proposed_grade": proposed_grade,
                "proposed_binary_relevance": proposed_binary,
                "review_status": review_status,
                "change_type": change_type,
                "rationale": rationale,
                "final_grade": None,
            })

    matrix = pd.DataFrame(rows)

    for column in [
        "proposed_grade",
        "proposed_binary_relevance",
        "final_grade",
    ]:
        matrix[column] = matrix[column].astype("Int64")

    proposed = matrix[
        matrix["review_status"] == "PROPOSED"
    ]

    pending = matrix[
        matrix["review_status"] == "PENDING"
    ]

    heading("MATRIX VERIFICATION")

    require(
        len(matrix) == 36 * 44,
        "All query-document pairs included",
    )

    require(
        not matrix.duplicated(
            ["query_id", "document_id"]
        ).any(),
        "No duplicate query-document pairs",
    )

    require(
        matrix.groupby("query_id").size().eq(44).all(),
        "Every query includes all documents",
    )

    require(
        matrix.groupby("document_id").size().eq(36).all(),
        "Every document includes all queries",
    )

    require(
        int(matrix["original_relevant"].sum()) == 52,
        "Original relevance labels preserved",
    )

    require(
        len(proposed) == 28,
        "Expected proposed assessment count",
    )

    require(
        len(proposed) + len(pending) == len(matrix),
        "Review status totals are consistent",
    )

    require(
        pending["proposed_grade"].isna().all(),
        "Unreviewed pairs remain ungraded",
    )

    require(
        matrix["final_grade"].isna().all(),
        "No unapproved final grades assigned",
    )

    heading("PROPOSED RELEVANCE ASSESSMENTS")

    print(
        proposed[
            [
                "query_id",
                "document_id",
                "original_relevant",
                "proposed_grade",
                "change_type",
            ]
        ].to_string(index=False)
    )

    heading("PROPOSED CHANGE SUMMARY")

    print(
        proposed["change_type"]
        .value_counts()
        .to_string()
    )

    heading("SAVING AUDIT MATRIX")

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    if OUTPUT_PATH.exists():
        raise FileExistsError(
            f"Audit already exists: {OUTPUT_PATH}. "
            "Existing review work will not be overwritten."
        )

    temporary_path = OUTPUT_PATH.with_suffix(".tmp")

    matrix.to_csv(
        temporary_path,
        index=False,
        encoding="utf-8-sig",
    )

    saved = pd.read_csv(temporary_path)

    require(
        len(saved) == len(matrix),
        "Saved matrix row count verified",
    )

    require(
        int(saved["original_relevant"].sum()) == 52,
        "Saved original labels verified",
    )

    require(
        int(saved["proposed_grade"].notna().sum()) == 28,
        "Saved proposed grades verified",
    )

    require(
        saved["final_grade"].isna().all(),
        "Saved final grades remain unassigned",
    )

    for path, expected_hash in EXPECTED_HASHES.items():

        require(
            sha256(path) == expected_hash,
            f"Input unchanged: {path.name}",
        )

    temporary_path.replace(OUTPUT_PATH)

    print(f"[SAVED] {OUTPUT_PATH}")

    elapsed = time.perf_counter() - start

    heading("FINAL RELEVANCE AUDIT STATUS")

    print(f"Total queries: {len(queries)}")
    print(f"Total documents: {len(documents)}")
    print(f"Total query-document pairs: {len(matrix)}")
    print(f"Original positive labels: 52")
    print(f"Proposed assessments: {len(proposed)}")
    print(f"Pending assessments: {len(pending)}")
    print(f"Final approved assessments: 0")

    print(
        f"Proposed assessment coverage: "
        f"{len(proposed) / len(matrix):.2%}"
    )

    print(f"Execution time: {elapsed:.4f} s")

    print("Original evaluation modified: No")
    print("Knowledge base modified: No")
    print("Model modified: No")
    print("Index modified: No")
    print("Semantic relevance audit completed: No")

    print(
        "\n[PASS] Relevance audit matrix "
        "created successfully."
    )


if __name__ == "__main__":
    main()
