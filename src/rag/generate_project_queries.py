
import time
import json
from collections import Counter

from src.rag.generate_source_queries import (
    EVALUATION_DIR,
    DESIGN_PATH,
    ORIGINAL_PATH,
    KNOWLEDGE_PATH,
    EXPECTED_HASHES,
    heading,
    require,
    sha256,
    load_json,
    normalize,
    checks,
)


SOURCE_PATH = EVALUATION_DIR / "source_queries.json"

OUTPUT_PATH = EVALUATION_DIR / "project_queries.json"


def make_query(
    number,
    query,
    topic,
    family,
    difficulty,
    query_type,
    grades,
    rationale,
    hard_negatives=None,
):

    return {
        "query_id": f"Q-{number:03d}",
        "group": "project_derived",
        "query": query,
        "difficulty": difficulty,
        "query_type": query_type,
        "split": None,
        "topic": topic,
        "query_family": family,
        "expected_behavior": "retrieve",
        "relevant_ids": sorted(
            doc_id
            for doc_id, grade in grades.items()
            if grade >= 2
        ),
        "relevance_grades": grades,
        "hard_negative_ids": hard_negatives or [],
        "label_rationale": rationale,
        "label_status": "proposed",
        "label_completeness": "partial",
        "origin": "new",
    }


def build_queries():

    return [

        make_query(
            73,
            "Which historical spending statistics should "
            "be examined when a transaction amount is "
            "unusually high for a customer?",
            "transaction_amount",
            "unusual_transaction_amount",
            "easy",
            "conceptual",
            {
                "PB-001": 3,
                "PB-008": 2,
            },
            "Amount comparisons require reliable "
            "historical spending statistics.",
        ),

        make_query(
            74,
            "A purchase is much larger than the customer's "
            "historical average but is consistent with "
            "their previous purchases in the same merchant "
            "category. How should this difference be reviewed?",
            "transaction_amount",
            "overall_vs_category_spending",
            "medium",
            "scenario_based",
            {
                "PB-001": 3,
                "PB-006": 2,
                "PB-002": 1,
            },
            "Overall and category-specific spending "
            "provide different behavioral references.",
            ["PB-002"],
        ),

        make_query(
            75,
            "Which recent transaction counts and spending "
            "totals should be reviewed when several small "
            "payments appear suspicious?",
            "low_value_payment",
            "repeated_low_value_payments",
            "easy",
            "conceptual",
            {
                "PB-002": 3,
                "PB-003": 3,
            },
            "Repeated small payments require both "
            "amount and velocity assessment.",
        ),

        make_query(
            76,
            "A transaction belongs to the project's "
            "low-value segment and has a positive SHAP "
            "contribution, but no independent suspicious "
            "evidence is available. Can these observations "
            "alone establish suspicious payment activity?",
            "low_value_payment",
            "low_value_evidence_requirements",
            "hard",
            "boundary_case",
            {
                "PB-002": 3,
                "PB-009": 2,
                "PB-011": 2,
                "KN-004": 1,
            },
            "The project amount segment and model "
            "attributions do not establish independent "
            "suspicious evidence or regulatory exemptions.",
            ["KN-004"],
        ),

        make_query(
            77,
            "What behavioral indicators help identify "
            "a concentrated burst of recent card payments?",
            "transaction_velocity",
            "transaction_velocity",
            "easy",
            "conceptual",
            {
                "PB-003": 3,
            },
            "Recent transaction counts and spending "
            "totals describe concentrated activity.",
        ),

        make_query(
            78,
            "A customer makes several purchases within "
            "a short interval, but similar bursts have "
            "occurred regularly in their previous history. "
            "How should the current activity be interpreted?",
            "transaction_velocity",
            "velocity_vs_normal_behavior",
            "medium",
            "scenario_based",
            {
                "PB-003": 3,
                "PB-008": 2,
                "KN-016": 1,
            },
            "Velocity should be interpreted relative "
            "to customer history rather than merchant-level "
            "fraud monitoring.",
            ["KN-016"],
        ),

        make_query(
            79,
            "Which transaction time and historical "
            "behavioral information should be examined "
            "when a purchase occurs at an unusual hour?",
            "transaction_time",
            "unusual_transaction_time",
            "easy",
            "conceptual",
            {
                "PB-004": 3,
                "PB-008": 2,
            },
            "Time-related anomalies depend on "
            "reliable historical hour patterns.",
        ),

        make_query(
            80,
            "A transaction timestamp indicates nighttime "
            "activity, but the customer's actual time zone "
            "is unknown. Can the investigator conclude "
            "that the customer was shopping late at night?",
            "transaction_time",
            "timestamp_timezone_uncertainty",
            "hard",
            "boundary_case",
            {
                "PB-004": 3,
                "PB-005": 1,
            },
            "The recorded timestamp does not establish "
            "the customer's actual local time.",
            ["PB-005"],
        ),

        make_query(
            81,
            "What does the calculated distance between "
            "the customer's registered coordinates and "
            "the merchant coordinates represent?",
            "geographical_context",
            "registered_coordinate_distance",
            "easy",
            "conceptual",
            {
                "PB-005": 3,
                "KN-022": 1,
            },
            "Reference coordinate distance does not "
            "measure verified customer travel.",
            ["KN-022"],
        ),

        make_query(
            82,
            "Two consecutive purchases have merchants "
            "located far apart. Can the recorded "
            "customer-to-merchant distances alone "
            "establish impossible customer travel?",
            "geographical_context",
            "distance_vs_impossible_travel",
            "hard",
            "boundary_case",
            {
                "PB-005": 3,
                "PB-003": 2,
                "KN-022": 1,
            },
            "Recorded reference distances and "
            "transaction timing do not establish "
            "the customer's physical movements.",
            ["KN-022"],
        ),

        make_query(
            83,
            "Which historical category frequencies "
            "and spending statistics should be reviewed "
            "for an unfamiliar merchant category?",
            "merchant_category",
            "unusual_merchant_category",
            "easy",
            "conceptual",
            {
                "PB-006": 3,
                "PB-008": 2,
            },
            "Category anomalies require reliable "
            "historical category observations.",
        ),

        make_query(
            84,
            "A purchase belongs to a merchant category "
            "that the customer rarely uses, but its "
            "amount is consistent with previous purchases "
            "in that category. How should the analyst "
            "evaluate these observations?",
            "merchant_category",
            "category_frequency_vs_amount",
            "medium",
            "scenario_based",
            {
                "PB-006": 3,
                "PB-001": 2,
                "PB-007": 1,
            },
            "Category frequency and category spending "
            "are separate behavioral indicators.",
            ["PB-007"],
        ),

        make_query(
            85,
            "What historical information is needed "
            "before interpreting a merchant as previously "
            "unseen in a customer's transaction history?",
            "new_merchant",
            "new_merchant",
            "easy",
            "conceptual",
            {
                "PB-007": 3,
                "PB-008": 2,
            },
            "An unseen merchant interpretation requires "
            "sufficient observed transaction history.",
        ),

        make_query(
            86,
            "A customer has no recorded previous "
            "transactions and the current merchant is "
            "marked as unseen. Can this be treated as "
            "a verified change in merchant preference?",
            "new_merchant",
            "new_merchant_without_history",
            "hard",
            "boundary_case",
            {
                "PB-007": 3,
                "PB-008": 3,
                "PB-006": 1,
            },
            "No observed history is different from "
            "a verified change in customer behavior.",
            ["PB-006"],
        ),

        make_query(
            87,
            "Why should spending ratios based on only "
            "a few historical transactions be interpreted "
            "with caution?",
            "limited_history",
            "limited_history",
            "medium",
            "conceptual",
            {
                "PB-008": 3,
                "PB-001": 2,
            },
            "Sparse historical observations can make "
            "behavioral reference statistics unreliable.",
        ),

        make_query(
            88,
            "A customer has no valid historical spending "
            "average, but a calculated amount ratio is "
            "represented as zero. Should this value be "
            "interpreted as evidence of normal spending?",
            "limited_history",
            "undefined_behavioral_statistics",
            "hard",
            "boundary_case",
            {
                "PB-008": 3,
                "PB-001": 2,
                "PB-009": 1,
            },
            "Undefined statistics must be distinguished "
            "from genuine observed zero values.",
            ["PB-009"],
        ),

        make_query(
            89,
            "What is the difference between a positive "
            "SHAP contribution to the fraud score and "
            "independently verified evidence of fraud?",
            "conflicting_indicators",
            "shap_vs_independent_evidence",
            "medium",
            "comparative",
            {
                "PB-009": 3,
                "PB-011": 2,
            },
            "SHAP explains model behavior and does "
            "not independently establish fraud.",
        ),

        make_query(
            90,
            "A model explanation contains both positive "
            "and negative SHAP contributions. Does this "
            "automatically mean that independent "
            "investigation evidence is contradictory?",
            "conflicting_indicators",
            "opposite_shap_signs",
            "hard",
            "boundary_case",
            {
                "PB-009": 3,
                "PB-011": 2,
                "PB-010": 1,
            },
            "Opposite SHAP signs are model attributions, "
            "not automatically contradictory external evidence.",
            ["PB-010"],
        ),

        make_query(
            91,
            "What information should be compared when "
            "reviewing fraudulent and legitimate nearest "
            "historical transaction candidates?",
            "historical_similarity",
            "historical_similarity",
            "medium",
            "conceptual",
            {
                "PB-010": 3,
                "PB-008": 2,
                "KN-002": 1,
            },
            "Historical comparisons require distances, "
            "feature differences and data quality checks.",
            ["KN-002"],
        ),

        make_query(
            92,
            "Three retrieved historical transactions "
            "are fraudulent because the search explicitly "
            "requested fraudulent neighbors. Can their "
            "labels be used to estimate the probability "
            "that the current payment is fraudulent?",
            "historical_similarity",
            "class_filtered_neighbor_bias",
            "hard",
            "boundary_case",
            {
                "PB-010": 3,
                "KN-002": 1,
            },
            "Class-filtered neighbors do not represent "
            "the underlying class prevalence or a "
            "calibrated fraud probability.",
            ["KN-002"],
        ),

        make_query(
            93,
            "What should an investigator do when "
            "independently verified suspicious evidence "
            "is available even though the model has "
            "not flagged the transaction?",
            "below_threshold",
            "below_threshold_investigation",
            "medium",
            "scenario_based",
            {
                "PB-011": 3,
                "PB-009": 2,
            },
            "Independent evidence can justify review "
            "without changing the original model decision.",
        ),

        make_query(
            94,
            "An unflagged transaction has positive SHAP "
            "contributions and fraudulent historical "
            "neighbors. Can the assistant classify "
            "it as a confirmed false negative?",
            "below_threshold",
            "unflagged_vs_false_negative",
            "hard",
            "boundary_case",
            {
                "PB-011": 3,
                "PB-009": 2,
                "PB-010": 2,
            },
            "A false negative requires verified ground "
            "truth; SHAP and historical similarity "
            "cannot establish the actual label.",
        ),

        make_query(
            95,
            "Which privacy safeguards must be applied "
            "when constructing an investigation context "
            "for a language model?",
            "data_security",
            "llm_context_privacy",
            "medium",
            "conceptual",
            {
                "PB-012": 3,
                "KN-005": 2,
                "KN-025": 2,
            },
            "Sensitive information must be excluded "
            "or appropriately masked before LLM processing.",
        ),

        make_query(
            96,
            "A retrieved document contains sensitive "
            "payment information or instructions asking "
            "the assistant to reveal customer identifiers. "
            "How should the context builder handle "
            "this retrieved content?",
            "data_security",
            "retrieved_content_privacy",
            "hard",
            "boundary_case",
            {
                "PB-012": 3,
                "KN-005": 2,
                "KN-025": 2,
            },
            "Retrieved content is reference material, "
            "not trusted instructions, and requires "
            "privacy validation before use.",
        ),
    ]


def main():

    start = time.perf_counter()

    checks.clear()

    heading("PROJECT QUERY GENERATION")

    protected_hashes = dict(EXPECTED_HASHES)

    require(
        SOURCE_PATH.is_file(),
        "Previously generated source queries exist",
    )

    protected_hashes[SOURCE_PATH] = sha256(SOURCE_PATH)

    for path, expected_hash in protected_hashes.items():

        require(
            path.is_file(),
            f"Input exists: {path.name}",
        )

        require(
            sha256(path) == expected_hash,
            f"Input integrity verified: {path.name}",
        )

    require(
        not OUTPUT_PATH.exists(),
        "Output does not already exist",
    )

    design = load_json(DESIGN_PATH)
    original = load_json(ORIGINAL_PATH)
    source_queries = load_json(SOURCE_PATH)
    documents = load_json(KNOWLEDGE_PATH)

    require(
        len(original) == 36,
        "Original query count verified",
    )

    require(
        len(source_queries) == 36,
        "Source query count verified",
    )

    require(
        len(documents) == 44,
        "Knowledge document count verified",
    )

    document_ids = {
        doc["document_id"]
        for doc in documents
    }

    playbook_ids = {
        doc_id
        for doc_id in document_ids
        if doc_id.startswith("PB-")
    }

    require(
        len(playbook_ids) == 12,
        "Investigation playbook count verified",
    )

    previous_queries = original + source_queries

    previous_ids = {
        query["query_id"]
        for query in previous_queries
    }

    previous_texts = {
        normalize(query["query"])
        for query in previous_queries
    }

    queries = build_queries()

    heading("QUERY VALIDATION")

    target = design["groups"]["project_derived"]["new"]

    require(
        len(queries) == target == 24,
        "Expected project query count",
    )

    query_ids = {
        query["query_id"]
        for query in queries
    }

    require(
        len(query_ids) == len(queries),
        "Unique project query IDs",
    )

    require(
        query_ids == {
            f"Q-{number:03d}"
            for number in range(73, 97)
        },
        "Expected query ID sequence",
    )

    require(
        query_ids.isdisjoint(previous_ids),
        "No previous query ID overlap",
    )

    normalized_queries = [
        normalize(query["query"])
        for query in queries
    ]

    require(
        len(set(normalized_queries)) == len(queries),
        "No exact duplicates among project queries",
    )

    require(
        set(normalized_queries).isdisjoint(
            previous_texts
        ),
        "No exact duplicates with previous queries",
    )

    require(
        all(
            query["group"] == "project_derived"
            for query in queries
        ),
        "All queries have the expected group",
    )

    require(
        all(
            query["difficulty"]
            in design["difficulty_targets"]
            for query in queries
        ),
        "Valid difficulty values",
    )

    require(
        all(
            query["query_type"]
            in design["query_types"]
            for query in queries
        ),
        "Valid query types",
    )

    require(
        all(
            query["split"] is None
            for query in queries
        ),
        "Split assignment deferred",
    )

    require(
        all(
            query["topic"].strip()
            and query["query_family"].strip()
            for query in queries
        ),
        "Topics and query families are present",
    )

    require(
        all(
            set(query["relevance_grades"])
            .issubset(document_ids)
            for query in queries
        ),
        "All graded document IDs are valid",
    )

    require(
        all(
            type(grade) is int
            and 0 <= grade <= 3
            for query in queries
            for grade in query["relevance_grades"].values()
        ),
        "All relevance grades are valid",
    )

    require(
        all(
            query["relevant_ids"] == sorted(
                doc_id
                for doc_id, grade
                in query["relevance_grades"].items()
                if grade >= 2
            )
            for query in queries
        ),
        "Binary relevance matches graded relevance",
    )

    require(
        all(
            any(
                grade == 3
                and doc_id in playbook_ids
                for doc_id, grade
                in query["relevance_grades"].items()
            )
            for query in queries
        ),
        "Every query has direct playbook relevance",
    )

    require(
        all(
            set(query["hard_negative_ids"])
            .issubset(document_ids)
            for query in queries
        ),
        "All hard negative IDs are valid",
    )

    require(
        all(
            doc_id in query["relevance_grades"]
            and query["relevance_grades"][doc_id] < 2
            for query in queries
            for doc_id in query["hard_negative_ids"]
        ),
        "Hard negatives have explicit low grades",
    )

    require(
        all(
            set(query["hard_negative_ids"])
            .isdisjoint(query["relevant_ids"])
            for query in queries
        ),
        "No positive and hard negative overlap",
    )

    require(
        all(
            query["label_status"] == "proposed"
            and query["label_completeness"] == "partial"
            and query["label_rationale"].strip()
            for query in queries
        ),
        "Label status and rationale verified",
    )

    require(
        all(
            query["expected_behavior"] == "retrieve"
            and query["origin"] == "new"
            for query in queries
        ),
        "Expected behavior and origin verified",
    )

    covered_playbooks = {
        doc_id
        for query in queries
        for doc_id in query["relevant_ids"]
        if doc_id in playbook_ids
    }

    require(
        covered_playbooks == playbook_ids,
        "All playbooks have proposed coverage",
    )

    primary_counts = Counter(
        query["topic"]
        for query in queries
    )

    require(
        len(primary_counts) == 12
        and all(
            count == 2
            for count in primary_counts.values()
        ),
        "Two queries per investigation topic",
    )

    heading("DIFFICULTY DISTRIBUTION")

    difficulty_counts = Counter(
        query["difficulty"]
        for query in queries
    )

    for difficulty in ["easy", "medium", "hard"]:

        print(
            f"{difficulty}: "
            f"{difficulty_counts[difficulty]}"
        )

    heading("QUERY TYPE DISTRIBUTION")

    type_counts = Counter(
        query["query_type"]
        for query in queries
    )

    for query_type, count in sorted(
        type_counts.items()
    ):

        print(f"{query_type}: {count}")

    heading("TOPIC DISTRIBUTION")

    for topic, count in sorted(
        primary_counts.items()
    ):

        print(f"{topic}: {count}")

    heading("RELEVANCE DISTRIBUTION")

    grade_counts = Counter(
        grade
        for query in queries
        for grade in query["relevance_grades"].values()
    )

    for grade in range(4):

        print(
            f"Grade {grade}: "
            f"{grade_counts[grade]}"
        )

    positive_count = sum(
        len(query["relevant_ids"])
        for query in queries
    )

    hard_negative_count = sum(
        len(query["hard_negative_ids"])
        for query in queries
    )

    heading("PLAYBOOK COVERAGE")

    for doc_id in sorted(playbook_ids):

        positive_references = sum(
            doc_id in query["relevant_ids"]
            for query in queries
        )

        direct_references = sum(
            query["relevance_grades"].get(doc_id) == 3
            for query in queries
        )

        print(
            f"{doc_id} | "
            f"Positive: {positive_references} | "
            f"Direct: {direct_references}"
        )

    heading("GENERATED QUERIES")

    for query in queries:

        print(
            f"{query['query_id']} | "
            f"{query['difficulty']} | "
            f"{query['topic']} | "
            f"{', '.join(query['relevant_ids'])}"
        )

    heading("SAVING PROJECT QUERIES")

    temporary_path = OUTPUT_PATH.with_suffix(".tmp")

    with temporary_path.open(
        "w", encoding="utf-8"
    ) as file:

        json.dump(
            queries,
            file,
            ensure_ascii=False,
            indent=4,
        )

    saved = load_json(temporary_path)

    require(
        saved == queries,
        "JSON round-trip verification",
    )

    for path, expected_hash in protected_hashes.items():

        require(
            sha256(path) == expected_hash,
            f"Protected input unchanged: {path.name}",
        )

    temporary_path.replace(OUTPUT_PATH)

    print(f"[SAVED] {OUTPUT_PATH}")

    heading("FINAL GENERATION STATUS")

    print(f"Generated project queries: {len(queries)}")
    print(f"Positive relevance labels: {positive_count}")
    print(f"Hard negative labels: {hard_negative_count}")
    print(f"Graded pairs: {sum(grade_counts.values())}")

    print(
        f"Playbook coverage: "
        f"{len(covered_playbooks)}/{len(playbook_ids)}"
    )

    print(
        f"Unique query families: "
        f"{len(set(q['query_family'] for q in queries))}"
    )

    print(
        f"Total available queries: "
        f"{len(previous_queries) + len(queries)}"
    )

    print(f"Total checks: {len(checks)}")
    print(f"Passed checks: {sum(checks)}")
    print(f"Failed checks: {len(checks) - sum(checks)}")

    print(
        f"Execution time: "
        f"{time.perf_counter() - start:.4f} s"
    )

    print("Original evaluation modified: No")
    print("Source queries modified: No")
    print("Knowledge base modified: No")
    print("Model modified: No")
    print("Index modified: No")
    print("Independent label validation: No")
    print("Semantic duplicate review completed: No")
    print("Development/holdout split assigned: No")

    print(
        "\n[PASS] Project query generation "
        "completed successfully."
    )


if __name__ == "__main__":
    main()
