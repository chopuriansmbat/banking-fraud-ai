
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from sentence_transformers import SentenceTransformer

from src.rag.generate_source_queries import (
    heading,
    require,
    sha256,
    load_json,
    normalize,
    checks,
)


ROOT = Path(__file__).resolve().parents[2]

EVALUATION_DIR = ROOT / "knowledge_base" / "evaluation"

KNOWLEDGE_PATH = (
    ROOT / "knowledge_base"
    / "processed"
    / "knowledge_documents.json"
)

AUDIT_DIR = (
    ROOT / "results" / "rag"
    / "evaluation_audit"
)

REVIEW_DIR = AUDIT_DIR / "query_family_review"

AUDIT_PATH = REVIEW_DIR / "split_feasibility_audit.csv"

GRADE_PATH = AUDIT_DIR / "relevance_matrix_expanded.csv"

INPUT_PATHS = [
    EVALUATION_DIR / "knowledge_evaluation.json",
    EVALUATION_DIR / "source_queries.json",
    EVALUATION_DIR / "project_queries.json",
    EVALUATION_DIR / "combined_queries.json",
    EVALUATION_DIR / "ood_queries.json",
]

OUTPUT_DIR = AUDIT_DIR / "query_revision"

MODEL_NAME = "BAAI/bge-base-en-v1.5"

EXPECTED_KNOWLEDGE_HASH = (
    "E7E69AA6567B77A00866BB519ADED38EE0"
    "CEDE393DC720ADFBEA1ECD10D81217"
)


def revision(
    query,
    topic,
    family,
    difficulty,
    query_type,
    grades,
    rationale,
):
    return {
        "query": query,
        "topic": topic,
        "query_family": family,
        "difficulty": difficulty,
        "query_type": query_type,
        "relevance_grades": grades,
        "relevant_ids": sorted(
            doc_id
            for doc_id, grade in grades.items()
            if grade >= 2
        ),
        "hard_negative_ids": [],
        "label_rationale": rationale,
        "label_status": "proposed",
        "label_completeness": "partial",
        "expected_behavior": "retrieve",
        "split": None,
    }


def build_revisions():

    return {

        "Q-047": revision(
            query=(
                "Under Visa Compelling Evidence 3.0, "
                "which type of earlier transaction is "
                "subject to an exception to the general "
                "requirement that historical transactions "
                "be more than 120 days old?"
            ),
            topic="historical_evidence",
            family="ce3_timing_exception",
            difficulty="medium",
            query_type="conceptual",
            grades={"KN-002": 3},
            rationale=(
                "KN-002 explicitly identifies original "
                "credit transactions as an exception "
                "to the general historical timing rule."
            ),
        ),

        "Q-053": revision(
            query=(
                "A payment occurred several years before "
                "the publication of the merchant dispute "
                "guidance being consulted. Can the "
                "publication be treated as verified "
                "evidence of the rules applicable on "
                "the original transaction date?"
            ),
            topic="dispute",
            family="retrospective_rule_applicability",
            difficulty="hard",
            query_type="boundary_case",
            grades={
                "KN-009": 3,
                "KN-026": 2,
            },
            rationale=(
                "The selected documents explicitly "
                "describe retrospective guidance "
                "limitations. Other documents sharing "
                "this limitation remain unassessed."
            ),
        ),

        "Q-062": revision(
            query=(
                "A merchant displays only the last four "
                "digits of a card number in dispute "
                "documentation. Is this practice sufficient "
                "to establish compliance with all payment "
                "data security requirements?"
            ),
            topic="data_security",
            family="masking_vs_security_compliance",
            difficulty="medium",
            query_type="boundary_case",
            grades={
                "KN-025": 3,
                "KN-005": 2,
            },
            rationale=(
                "KN-025 states that masking guidance "
                "is not a complete security standard. "
                "KN-005 describes a separate security "
                "requirement concerning verification codes."
            ),
        ),

        "Q-067": revision(
            query=(
                "Can a fraud category assigned under "
                "the Federal Reserve's voluntary payment "
                "fraud taxonomy independently determine "
                "which party is legally liable for "
                "the financial loss?"
            ),
            topic="fraud_taxonomy",
            family="taxonomy_vs_legal_liability",
            difficulty="medium",
            query_type="boundary_case",
            grades={
                "KN-028": 3,
                "KN-029": 3,
                "KN-030": 3,
                "KN-031": 3,
                "KN-032": 3,
            },
            rationale=(
                "All five taxonomy documents explicitly "
                "state that the voluntary taxonomy is "
                "not a legal classification or liability "
                "determination."
            ),
        ),

        "Q-073": revision(
            query=(
                "A customer has an extensive transaction "
                "history, but all previous purchase "
                "amounts are identical. Can a standardized "
                "spending deviation be interpreted "
                "normally when the historical standard "
                "deviation is zero?"
            ),
            topic="transaction_amount",
            family="zero_variance_reference",
            difficulty="hard",
            query_type="boundary_case",
            grades={
                "PB-001": 3,
                "PB-008": 2,
            },
            rationale=(
                "PB-001 requires valid reference "
                "statistics for standardized deviations. "
                "PB-008 distinguishes genuine zero values "
                "from undefined reference statistics."
            ),
        ),

        "Q-077": revision(
            query=(
                "Several nearly identical payments appear "
                "in chronological transaction records. "
                "Should they automatically be treated "
                "as unauthorized activity, or should "
                "duplicate records and legitimate recurring "
                "purchases first be examined?"
            ),
            topic="transaction_velocity",
            family="duplicate_recurring_activity",
            difficulty="medium",
            query_type="scenario_based",
            grades={"PB-003": 3},
            rationale=(
                "PB-003 explicitly requires reviewing "
                "duplicate or recurring legitimate purchases "
                "and chronological transaction records."
            ),
        ),

        "Q-079": revision(
            query=(
                "A SHAP contribution is reported as "
                "positive 0.8 on the model's raw output "
                "scale. Can it be interpreted as an "
                "80-percentage-point increase in the "
                "probability of fraud?"
            ),
            topic="conflicting_indicators",
            family="shap_log_odds_interpretation",
            difficulty="hard",
            query_type="boundary_case",
            grades={"PB-009": 3},
            rationale=(
                "PB-009 explicitly identifies SHAP "
                "contributions as non-causal model "
                "attributions on the raw log-odds scale."
            ),
        ),

        "Q-081": revision(
            query=(
                "The knowledge retriever returns no "
                "privacy-related documents for an "
                "investigation. Should the context "
                "builder still enforce its data allowlist "
                "and validate sensitive information before "
                "sending the context to the language model?"
            ),
            topic="data_security",
            family="retrieval_independent_privacy",
            difficulty="medium",
            query_type="boundary_case",
            grades={"PB-012": 3},
            rationale=(
                "PB-012 requires privacy controls "
                "independently of retrieval results, "
                "including allowlists and context validation."
            ),
        ),

        "Q-091": revision(
            query=(
                "A historical transaction occurred before "
                "the investigated payment, but the time "
                "at which its fraud label became available "
                "is unknown. Can the assistant assume "
                "that this label was available at the "
                "time of the investigation?"
            ),
            topic="historical_similarity",
            family="historical_label_availability",
            difficulty="hard",
            query_type="boundary_case",
            grades={"PB-010": 3},
            rationale=(
                "PB-010 explicitly states that historical "
                "label availability at the investigation "
                "date is unverified."
            ),
        ),
    }


def load_original_grades():

    df = pd.read_csv(GRADE_PATH)

    require(
        len(df) == 1584,
        "Original relevance audit row count verified",
    )

    assessed = df[df["proposed_grade"].notna()]

    require(
        len(assessed) == 75,
        "Original proposed grades verified",
    )

    result = {}

    for row in assessed.itertuples(index=False):

        result.setdefault(
            row.query_id, {}
        )[row.document_id] = int(row.proposed_grade)

    return result


def load_queries(audit):

    original_grades = load_original_grades()

    inventory = audit.set_index("query_id")

    queries = []

    for path in INPUT_PATHS:

        for item in load_json(path):

            q = dict(item)

            query_id = q["query_id"]

            metadata = inventory.loc[query_id]

            is_original = (
                metadata["origin"] == "original"
            )

            q["origin"] = metadata["origin"]

            if is_original:

                q["original_relevant_ids"] = list(
                    q["relevant_ids"]
                )

                q["relevance_grades"] = (
                    original_grades.get(query_id, {})
                )

                q["relevant_ids"] = sorted(
                    doc_id
                    for doc_id, grade
                    in q["relevance_grades"].items()
                    if grade >= 2
                )

                q["hard_negative_ids"] = sorted(
                    doc_id
                    for doc_id, grade
                    in q["relevance_grades"].items()
                    if grade <= 1
                )

                q["label_status"] = "proposed"

                q["label_completeness"] = "partial"

                q["expected_behavior"] = (
                    "abstain"
                    if q["group"] == "out_of_domain"
                    else "retrieve"
                )

            q["query_family"] = metadata[
                "proposed_family"
            ]

            q["difficulty"] = metadata["difficulty"]

            for field in ["topic", "query_type"]:

                if field in metadata.index:

                    value = metadata[field]

                    if pd.notna(value):
                        q[field] = value

            q["previous_split_block"] = metadata[
                "audit_block"
            ]

            q["split"] = None

            q["revision_status"] = "unchanged"

            queries.append(q)

    return sorted(
        queries,
        key=lambda q: q["query_id"],
    )


def apply_revisions(queries, revisions):

    revised_queries = []

    revision_log = []

    for original in queries:

        q = dict(original)

        query_id = q["query_id"]

        if query_id in revisions:

            require(
                q["origin"] == "new",
                f"{query_id}: only new query revised",
            )

            old_query = q["query"]

            old_family = q["query_family"]

            old_labels = q["relevant_ids"]

            q.update(revisions[query_id])

            q["revision_status"] = "revised"

            q["previous_query"] = old_query

            q["previous_query_family"] = old_family

            revision_log.append({
                "query_id": query_id,
                "group": q["group"],
                "previous_query": old_query,
                "revised_query": q["query"],
                "previous_family": old_family,
                "revised_family": q["query_family"],
                "previous_positive_labels": ", ".join(
                    old_labels
                ),
                "revised_positive_labels": ", ".join(
                    q["relevant_ids"]
                ),
                "review_status": "PROPOSED",
            })

        revised_queries.append(q)

    return revised_queries, pd.DataFrame(revision_log)


def validate_dataset(before, after, documents):

    heading("REVISED DATASET VALIDATION")

    require(
        len(after) == 120,
        "Total query count preserved",
    )

    require(
        len({q["query_id"] for q in after}) == 120,
        "Unique query IDs verified",
    )

    require(
        len({normalize(q["query"]) for q in after}) == 120,
        "No exact normalized query duplicates",
    )

    require(
        sum(q["revision_status"] == "revised"
            for q in after) == 9,
        "Expected revision count verified",
    )

    require(
        all(
            a == b
            for a, b in zip(before, after)
            if a["origin"] == "original"
        ),
        "All original query records preserved",
    )

    require(
        all(q["split"] is None for q in after),
        "No development or holdout assignments",
    )

    valid_ids = {
        doc["document_id"] for doc in documents
    }

    require(
        len(valid_ids) == 44,
        "Knowledge document IDs verified",
    )

    for q in after:

        grades = q["relevance_grades"]

        require(
            set(grades).issubset(valid_ids),
            f"{q['query_id']}: valid document IDs",
        )

        require(
            all(g in (0, 1, 2, 3)
                for g in grades.values()),
            f"{q['query_id']}: valid relevance grades",
        )

        require(
            set(q["relevant_ids"]) == {
                doc_id
                for doc_id, grade in grades.items()
                if grade >= 2
            },
            f"{q['query_id']}: binary relevance verified",
        )

        if q["group"] == "out_of_domain":

            require(
                not q["relevant_ids"],
                f"{q['query_id']}: OOD has no positives",
            )

        else:

            require(
                bool(q["relevant_ids"]),
                f"{q['query_id']}: positive labels exist",
            )

    expected_groups = {
        "source_based": 54,
        "project_derived": 36,
        "combined": 18,
        "out_of_domain": 12,
    }

    actual_groups = (
        pd.DataFrame(after)["group"]
        .value_counts()
        .to_dict()
    )

    require(
        actual_groups == expected_groups,
        "Query group distribution preserved",
    )

    covered_ids = {
        doc_id
        for q in after
        for doc_id in q["relevant_ids"]
    }

    print(
        f"\nPositive document coverage: "
        f"{len(covered_ids)}/{len(valid_ids)}"
    )

    print(
        "Uncovered documents: "
        + (
            ", ".join(sorted(valid_ids - covered_ids))
            or "None"
        )
    )


def evaluate_similarity(queries):

    heading("REVISED QUERY EMBEDDINGS")

    model = SentenceTransformer(
        MODEL_NAME,
        device="cpu",
        local_files_only=True,
    )

    texts = [q["query"] for q in queries]

    token_lengths = [
        len(model.tokenizer(
            text,
            truncation=False,
        )["input_ids"])
        for text in texts
    ]

    require(
        max(token_lengths) <= model.max_seq_length,
        "No query embedding truncation",
    )

    embeddings = model.encode(
        texts,
        batch_size=8,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=True,
    ).astype(np.float32)

    require(
        embeddings.shape == (120, 768),
        "Embedding dimensions verified",
    )

    require(
        np.isfinite(embeddings).all(),
        "All embeddings are finite",
    )

    similarity = np.clip(
        embeddings @ embeddings.T,
        -1.0,
        1.0,
    )

    require(
        np.allclose(similarity, similarity.T, atol=1e-6),
        "Similarity matrix is symmetric",
    )

    require(
        np.allclose(
            np.diag(similarity), 1.0, atol=1e-5
        ),
        "Self-similarity verified",
    )

    records = []

    for i, q in enumerate(queries):

        if q["revision_status"] != "revised":
            continue

        for j, other in enumerate(queries):

            if i == j:
                continue

            score = float(similarity[i, j])

            shared = (
                set(q["relevant_ids"])
                & set(other["relevant_ids"])
            )

            identical = (
                bool(q["relevant_ids"])
                and set(q["relevant_ids"])
                == set(other["relevant_ids"])
            )

            if score >= 0.85 or (
                score >= 0.75 and identical
            ):
                priority = "HIGH"

            elif score >= 0.75 or identical:
                priority = "MEDIUM"

            else:
                priority = "LOW"

            records.append({
                "revised_query_id": q["query_id"],
                "revised_query": q["query"],
                "other_query_id": other["query_id"],
                "other_query": other["query"],
                "other_origin": other["origin"],
                "other_revision_status": other[
                    "revision_status"
                ],
                "other_previous_block": other[
                    "previous_split_block"
                ],
                "cosine_similarity": score,
                "shared_positive_labels": ", ".join(
                    sorted(shared)
                ),
                "shared_label_count": len(shared),
                "identical_positive_labels": identical,
                "review_priority": priority,
                "review_decision": "PENDING",
            })

    pairs = pd.DataFrame(records)

    pairs = pairs.sort_values(
        ["revised_query_id", "cosine_similarity"],
        ascending=[True, False],
    )

    require(
        len(pairs) == 9 * 119,
        "All revised query comparisons verified",
    )

    return pairs


def summarize_similarity(pairs, audit):

    heading("REVISED QUERY SIMILARITY REVIEW")

    development_ids = set(
        audit.loc[
            audit["audit_development_required"]
            .astype(str)
            .str.lower()
            .eq("true"),
            "query_id",
        ]
    )

    rows = []

    for query_id, group in pairs.groupby(
        "revised_query_id"
    ):

        original_pairs = group[
            group["other_origin"] == "original"
        ]

        nearest_original = original_pairs.iloc[0]

        nearest_any = group.iloc[0]

        dev_pairs = group[
            group["other_query_id"].isin(
                development_ids
            )
            & (
                group["other_revision_status"]
                == "unchanged"
            )
        ]

        nearest_dev = dev_pairs.iloc[0]

        high_count = int(
            (group["review_priority"] == "HIGH").sum()
        )

        rows.append({
            "query_id": query_id,
            "nearest_original": nearest_original[
                "other_query_id"
            ],
            "original_similarity": nearest_original[
                "cosine_similarity"
            ],
            "nearest_query": nearest_any[
                "other_query_id"
            ],
            "maximum_similarity": nearest_any[
                "cosine_similarity"
            ],
            "nearest_existing_development": nearest_dev[
                "other_query_id"
            ],
            "development_similarity": nearest_dev[
                "cosine_similarity"
            ],
            "high_priority_comparisons": high_count,
            "holdout_eligibility": "PENDING_REVIEW",
        })

    summary = pd.DataFrame(rows)

    print(summary.to_string(index=False))

    return summary


def main():

    start = time.perf_counter()

    checks.clear()

    heading("EVALUATION QUERY REVISION")

    protected_paths = (
        INPUT_PATHS
        + [
            KNOWLEDGE_PATH,
            AUDIT_PATH,
            GRADE_PATH,
            EVALUATION_DIR / "evaluation_design.json",
        ]
    )

    for path in protected_paths:

        require(
            path.is_file(),
            f"Required input exists: {path.name}",
        )

    require(
        not OUTPUT_DIR.exists(),
        "Revision output directory does not exist",
    )

    original_hashes = {
        path: sha256(path)
        for path in protected_paths
    }

    require(
        sha256(KNOWLEDGE_PATH).upper()
        == EXPECTED_KNOWLEDGE_HASH,
        "Knowledge base checkpoint hash verified",
    )

    documents = load_json(KNOWLEDGE_PATH)

    audit = pd.read_csv(AUDIT_PATH)

    require(
        len(audit) == 120,
        "Split feasibility audit verified",
    )

    queries = load_queries(audit)

    revisions = build_revisions()

    require(
        len(revisions) == 9,
        "Nine proposed replacements prepared",
    )

    candidates = set(
        audit.loc[
            audit["replacement_review_candidate"]
            .astype(str)
            .str.lower()
            .eq("true"),
            "query_id",
        ]
    )

    require(
        set(revisions).issubset(candidates),
        "All replacements are audited candidates",
    )

    revised, revision_log = apply_revisions(
        queries,
        revisions,
    )

    validate_dataset(
        queries,
        revised,
        documents,
    )

    heading("REVISION DISTRIBUTION")

    print(
        revision_log["group"]
        .value_counts()
        .to_string()
    )

    heading("DIFFICULTY DISTRIBUTION")

    print(
        pd.DataFrame(revised)["difficulty"]
        .value_counts()
        .to_string()
    )

    pairs = evaluate_similarity(revised)

    summary = summarize_similarity(
        pairs,
        audit,
    )

    candidates = pairs[
        pairs["review_priority"].isin(
            ["HIGH", "MEDIUM"]
        )
    ]

    heading("SEMANTIC REVIEW CANDIDATES")

    print(
        candidates["review_priority"]
        .value_counts()
        .to_string()
    )

    print(
        candidates.sort_values(
            "cosine_similarity",
            ascending=False,
        )[
            [
                "revised_query_id",
                "other_query_id",
                "cosine_similarity",
                "shared_label_count",
                "review_priority",
            ]
        ].head(30).to_string(index=False)
    )

    heading("SAVING REVISION RESULTS")

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=False,
    )

    dataset_path = (
        OUTPUT_DIR / "revised_queries.json"
    )

    with dataset_path.open(
        "w", encoding="utf-8"
    ) as f:

        json.dump(
            revised,
            f,
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        )

    outputs = {
        "query_revision_log.csv": revision_log,
        "revised_query_pairs.csv": pairs,
        "revised_semantic_candidates.csv": candidates,
        "revised_similarity_summary.csv": summary,
    }

    for filename, df in outputs.items():

        path = OUTPUT_DIR / filename

        df.to_csv(
            path,
            index=False,
            encoding="utf-8-sig",
        )

        require(
            len(pd.read_csv(path)) == len(df),
            f"{filename}: output row count verified",
        )

        print(f"[SAVED] {path}")

    require(
        load_json(dataset_path) == revised,
        "Revised JSON round-trip verified",
    )

    for path, expected_hash in original_hashes.items():

        require(
            sha256(path) == expected_hash,
            f"Protected input unchanged: {path.name}",
        )

    heading("FINAL REVISION STATUS")

    print(f"Total checks: {len(checks)}")
    print(f"Passed checks: {sum(checks)}")
    print(f"Failed checks: {len(checks) - sum(checks)}")

    print(
        f"Execution time: "
        f"{time.perf_counter() - start:.4f} s"
    )

    print("Total queries: 120")
    print("Original queries preserved: 36")
    print("Revised queries: 9")
    print("Unchanged queries: 111")
    print("Holdout eligibility verified: No")
    print("Family reassignment completed: No")
    print("Development/holdout split assigned: No")
    print("Knowledge base modified: No")
    print("Relevance labels independently approved: No")

    print(
        "\n[PASS] Query revision and semantic "
        "comparison completed successfully."
    )


if __name__ == "__main__":
    main()
