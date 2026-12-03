
import hashlib
import time
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]

AUDIT_DIR = ROOT / "results" / "rag" / "evaluation_audit"

INPUT_PATH = AUDIT_DIR / "relevance_matrix.csv"
OUTPUT_PATH = AUDIT_DIR / "relevance_matrix_expanded.csv"

SUMMARY_PATH = AUDIT_DIR / "relevance_expansion_summary.csv"

EVALUATION_PATH = (
    ROOT / "knowledge_base" / "evaluation"
    / "knowledge_evaluation.json"
)

KNOWLEDGE_PATH = (
    ROOT / "knowledge_base" / "processed"
    / "knowledge_documents.json"
)

EXPECTED_HASHES = {
    EVALUATION_PATH:
        "96AA7B777CE84AD78FCED7B44592329506FEE0CE200C31BC2785E26B3E797974",
    KNOWLEDGE_PATH:
        "E7E69AA6567B77A00866BB519ADED38EE0CEDE393DC720ADFBEA1ECD10D81217",
}


ORIGINAL_LABEL_ASSESSMENTS = [
    ("Q-001", "KN-001", 3, "Remote payment credential misuse"),
    ("Q-001", "KN-021", 3, "Remote payment fraud risk"),
    ("Q-002", "KN-002", 3, "Cardholder-linked historical evidence"),
    ("Q-004", "KN-004", 3, "Authentication exemption conditions"),
    ("Q-004", "KN-020", 3, "Low-value fraud hypothesis"),
    ("Q-005", "KN-005", 3, "CVV retention prohibition"),
    ("Q-007", "KN-008", 3, "Refund documentation"),
    ("Q-009", "KN-011", 3, "Counterfeit chip card context"),
    ("Q-009", "KN-012", 3, "Genuine chip card misuse"),
    ("Q-010", "KN-013", 3, "Physical delivery evidence"),
    ("Q-010", "KN-014", 3, "Digital service fulfillment"),
    ("Q-010", "KN-026", 2, "Supporting merchant evidence"),
    ("Q-011", "KN-017", 3, "AVS and verification results"),
    ("Q-012", "KN-016", 3, "Merchant fraud monitoring"),
    ("Q-012", "KN-019", 3, "Channel monitoring"),
    ("Q-013", "KN-022", 3, "Cross-border fraud context"),
    ("Q-014", "KN-023", 3, "Fraud as operational risk"),
    ("Q-016", "KN-025", 3, "PAN masking"),
    ("Q-017", "KN-028", 3, "Manipulated authorized payer"),
    ("Q-017", "KN-029", 3, "Fraudulent authorized payer"),
    ("Q-018", "KN-031", 3, "Digital versus physical instrument misuse"),
    ("Q-019", "PB-001", 3, "Unusual transaction amount"),
    ("Q-020", "PB-002", 3, "Suspicious low-value payment"),
    ("Q-021", "PB-003", 3, "High transaction velocity"),
    ("Q-022", "PB-004", 3, "Unusual transaction time"),
    ("Q-023", "PB-005", 3, "Geographical reference distance"),
    ("Q-024", "PB-006", 3, "Unusual merchant category"),
    ("Q-025", "PB-007", 3, "Previously unseen merchant"),
    ("Q-027", "PB-009", 3, "Competing SHAP contributions"),
    ("Q-028", "PB-010", 3, "Historical similarity assessment"),
    ("Q-029", "PB-011", 3, "Suspicious activity below threshold"),
    ("Q-030", "PB-012", 3, "Sensitive data protection"),
]


ADDITIONAL_ASSESSMENTS = [
    ("Q-002", "KN-007", 2, "Evidence linkage requirements"),
    ("Q-007", "KN-009", 2, "Dispute stage and eligibility"),
    ("Q-009", "KN-027", 2, "PIN verification context"),
    ("Q-009", "KN-031", 2, "Counterfeit instrument distinction"),
    ("Q-010", "KN-007", 2, "Claim-specific fulfillment evidence"),
    ("Q-016", "PB-012", 2, "Exclusion of payment credentials"),
    ("Q-019", "PB-008", 2, "Reliability of historical statistics"),
    ("Q-020", "PB-003", 3, "Repeated transaction activity"),
    ("Q-023", "KN-022", 1, "Distance is not cross-border status"),
    ("Q-024", "PB-001", 2, "Category spending comparison"),
    ("Q-025", "PB-008", 2, "Historical observation sufficiency"),
    ("Q-027", "PB-011", 1, "Below-threshold review context"),
    ("Q-029", "PB-009", 2, "Model attribution versus independent evidence"),
    ("Q-030", "KN-005", 3, "Verification code protection"),
    ("Q-030", "KN-025", 3, "Payment card number protection"),
]


checks = []


def heading(title):
    print(f"\n{title}")
    print("=" * 70)


def sha256(path):
    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest().upper()


def require(condition, message):
    passed = bool(condition)

    checks.append({
        "check": message,
        "status": "PASS" if passed else "FAIL",
    })

    if not passed:
        raise RuntimeError(message)

    print(f"[PASS] {message}")


def main():
    start = time.perf_counter()

    heading("RELEVANCE AUDIT EXPANSION")

    require(
        INPUT_PATH.is_file(),
        "Original relevance matrix exists",
    )

    require(
        not OUTPUT_PATH.exists()
        and not SUMMARY_PATH.exists(),
        "Expansion outputs do not already exist",
    )

    for path, expected_hash in EXPECTED_HASHES.items():
        require(
            sha256(path) == expected_hash,
            f"Protected input verified: {path.name}",
        )

    original_hash = sha256(INPUT_PATH)

    matrix = pd.read_csv(
        INPUT_PATH,
        encoding="utf-8-sig",
    )

    original_matrix = matrix.copy(deep=True)

    for column in [
        "proposed_grade",
        "proposed_binary_relevance",
        "final_grade",
    ]:
        matrix[column] = matrix[column].astype("Int64")

    matrix["rationale"] = (
        matrix["rationale"].fillna("").astype("string")
    )

    require(
        len(matrix) == 1584,
        "Expected matrix size",
    )

    require(
        not matrix.duplicated(
            ["query_id", "document_id"]
        ).any(),
        "Unique query-document pairs",
    )

    require(
        int(matrix["original_relevant"].sum()) == 52,
        "Original positive labels verified",
    )

    require(
        matrix["proposed_grade"].notna().sum() == 28,
        "Existing proposed assessments verified",
    )

    require(
        matrix["final_grade"].isna().all(),
        "No existing final grades",
    )

    require(
        len(ORIGINAL_LABEL_ASSESSMENTS) == 32,
        "Remaining original label assessments verified",
    )

    require(
        len(ADDITIONAL_ASSESSMENTS) == 15,
        "Additional assessments verified",
    )

    assessments = (
        ORIGINAL_LABEL_ASSESSMENTS
        + ADDITIONAL_ASSESSMENTS
    )

    require(
        len({
            (query_id, document_id)
            for query_id, document_id, _, _ in assessments
        }) == len(assessments),
        "New assessment pairs are unique",
    )

    heading("APPLYING PROPOSED ASSESSMENTS")

    applied = 0

    for query_id, document_id, grade, rationale in assessments:

        mask = (
            matrix["query_id"].eq(query_id)
            & matrix["document_id"].eq(document_id)
        )

        if int(mask.sum()) != 1:
            raise RuntimeError(
                f"Invalid pair: {query_id}, {document_id}"
            )

        index = matrix.index[mask][0]

        if matrix.at[index, "review_status"] != "PENDING":
            raise RuntimeError(
                f"Pair already assessed: "
                f"{query_id}, {document_id}"
            )

        if grade not in {0, 1, 2, 3}:
            raise RuntimeError("Invalid relevance grade")

        original_relevant = int(
            matrix.at[index, "original_relevant"]
        )

        expected_original = int(
            (query_id, document_id, grade, rationale)
            in ORIGINAL_LABEL_ASSESSMENTS
        )

        if original_relevant != expected_original:
            raise RuntimeError(
                f"Unexpected original label: "
                f"{query_id}, {document_id}"
            )

        proposed_binary = int(grade >= 2)

        if original_relevant and proposed_binary:
            change_type = "KEEP_RELEVANT"

        elif not original_relevant and proposed_binary:
            change_type = "ADD_RELEVANT"

        elif original_relevant and not proposed_binary:
            change_type = "DOWNGRADE_RELEVANCE"

        else:
            change_type = "KEEP_NONRELEVANT"

        matrix.at[index, "proposed_grade"] = grade

        matrix.at[
            index, "proposed_binary_relevance"
        ] = proposed_binary

        matrix.at[index, "review_status"] = "PROPOSED"
        matrix.at[index, "change_type"] = change_type
        matrix.at[index, "rationale"] = rationale

        applied += 1

        print(
            f"[ASSESSED] {query_id} | "
            f"{document_id} | Grade {grade} | "
            f"{change_type}"
        )

    heading("EXPANSION VERIFICATION")

    require(
        applied == 47,
        "All new assessments applied",
    )

    require(
        len(matrix) == len(original_matrix),
        "Matrix size preserved",
    )

    require(
        matrix["original_relevant"].equals(
            original_matrix["original_relevant"]
        ),
        "Original relevance labels unchanged",
    )

    require(
        matrix["query_id"].equals(
            original_matrix["query_id"]
        )
        and matrix["document_id"].equals(
            original_matrix["document_id"]
        ),
        "Original pair identities unchanged",
    )

    previous_mask = (
        original_matrix["proposed_grade"].notna()
    )

    require(
        matrix.loc[
            previous_mask, "proposed_grade"
        ].astype(float).equals(
            original_matrix.loc[
                previous_mask, "proposed_grade"
            ].astype(float)
        ),
        "Previous proposed grades preserved",
    )

    proposed = matrix[
        matrix["review_status"] == "PROPOSED"
    ]

    pending = matrix[
        matrix["review_status"] == "PENDING"
    ]

    original_positive = matrix[
        matrix["original_relevant"] == 1
    ]

    require(
        len(proposed) == 75,
        "Expected total proposed assessments",
    )

    require(
        len(pending) == 1509,
        "Expected pending assessment count",
    )

    require(
        original_positive["proposed_grade"].notna().all(),
        "All original positive labels assessed",
    )

    require(
        pending["proposed_grade"].isna().all(),
        "Unreviewed pairs remain ungraded",
    )

    require(
        matrix["final_grade"].isna().all(),
        "Final grades remain unapproved",
    )

    require(
        sha256(INPUT_PATH) == original_hash,
        "Original audit matrix unchanged",
    )

    for path, expected_hash in EXPECTED_HASHES.items():
        require(
            sha256(path) == expected_hash,
            f"Protected input unchanged: {path.name}",
        )

    heading("RELEVANCE GRADE DISTRIBUTION")

    print(
        proposed["proposed_grade"]
        .value_counts()
        .sort_index()
        .to_string()
    )

    heading("PROPOSED CHANGE DISTRIBUTION")

    changes = proposed["change_type"].value_counts()

    print(changes.to_string())

    positive = proposed[
        proposed["proposed_binary_relevance"] == 1
    ]

    covered_ids = set(positive["document_id"])

    all_document_ids = set(matrix["document_id"])

    uncovered_ids = all_document_ids - covered_ids

    require(
        len(positive) == 71,
        "Expected proposed positive label count",
    )

    require(
        len(covered_ids) == 43,
        "Expected proposed document coverage",
    )

    heading("PROPOSED KNOWLEDGE COVERAGE")

    print(f"Covered documents: {len(covered_ids)}")
    print(f"Uncovered documents: {len(uncovered_ids)}")
    print(
        f"Uncovered IDs: "
        f"{', '.join(sorted(uncovered_ids))}"
    )

    coverage = len(covered_ids) / len(all_document_ids)

    print(f"Proposed coverage: {coverage:.2%}")

    summary = pd.DataFrame([
        {
            "metric": "total_pairs",
            "value": len(matrix),
        },
        {
            "metric": "original_positive_labels",
            "value": 52,
        },
        {
            "metric": "proposed_assessments",
            "value": len(proposed),
        },
        {
            "metric": "pending_assessments",
            "value": len(pending),
        },
        {
            "metric": "proposed_positive_labels",
            "value": len(positive),
        },
        {
            "metric": "covered_documents",
            "value": len(covered_ids),
        },
        {
            "metric": "coverage_pct",
            "value": round(coverage * 100, 4),
        },
        {
            "metric": "final_approved_assessments",
            "value": 0,
        },
    ])

    heading("SAVING EXPANDED AUDIT")

    temp_path = OUTPUT_PATH.with_suffix(".tmp")

    matrix.to_csv(
        temp_path,
        index=False,
        encoding="utf-8-sig",
    )

    saved = pd.read_csv(temp_path)

    require(
        len(saved) == 1584,
        "Saved matrix size verified",
    )

    require(
        saved["proposed_grade"].notna().sum() == 75,
        "Saved assessment count verified",
    )

    require(
        int(saved["original_relevant"].sum()) == 52,
        "Saved original labels verified",
    )

    temp_path.replace(OUTPUT_PATH)

    summary.to_csv(
        SUMMARY_PATH,
        index=False,
        encoding="utf-8-sig",
    )

    print(f"[SAVED] {OUTPUT_PATH.name}")
    print(f"[SAVED] {SUMMARY_PATH.name}")

    heading("FINAL EXPANSION STATUS")

    print(f"Total pairs: {len(matrix)}")
    print("Previous assessments: 28")
    print(f"New assessments: {applied}")
    print(f"Total proposed assessments: {len(proposed)}")
    print(f"Pending assessments: {len(pending)}")
    print("Original positive labels assessed: 52/52")
    print(f"Proposed positive labels: {len(positive)}")
    print(f"Proposed document coverage: {coverage:.2%}")
    print("Final approved assessments: 0")

    print(f"Total checks: {len(checks)}")
    print(
        f"Passed checks: "
        f"{sum(c['status'] == 'PASS' for c in checks)}"
    )

    print("Failed checks: 0")
    print(
        f"Execution time: "
        f"{time.perf_counter() - start:.4f} s"
    )

    print("Original audit modified: No")
    print("Original evaluation modified: No")
    print("Knowledge base modified: No")
    print("Model modified: No")
    print("Index modified: No")
    print("Exhaustive semantic review completed: No")

    print(
        "\n[PASS] Relevance audit expansion "
        "completed successfully."
    )


if __name__ == "__main__":
    main()
