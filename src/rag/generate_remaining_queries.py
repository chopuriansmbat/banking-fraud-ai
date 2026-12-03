
import json
import time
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

PROJECT_PATH = EVALUATION_DIR / "project_queries.json"

COMBINED_PATH = EVALUATION_DIR / "combined_queries.json"

OOD_PATH = EVALUATION_DIR / "ood_queries.json"


def make_query(
    number,
    group,
    query,
    topic,
    family,
    difficulty,
    query_type,
    grades,
    rationale,
    hard_negatives=None,
    ood_type=None,
):

    is_ood = group == "out_of_domain"

    return {
        "query_id": f"Q-{number:03d}",
        "group": group,
        "query": query,
        "difficulty": difficulty,
        "query_type": query_type,
        "split": None,
        "topic": topic,
        "query_family": family,
        "expected_behavior": (
            "abstain" if is_ood else "retrieve"
        ),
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
        "ood_type": ood_type,
    }


def combined(
    number,
    query,
    topic,
    family,
    difficulty,
    grades,
    rationale,
    hard_negatives=None,
):

    return make_query(
        number=number,
        group="combined",
        query=query,
        topic=topic,
        family=family,
        difficulty=difficulty,
        query_type="multi_topic",
        grades=grades,
        rationale=rationale,
        hard_negatives=hard_negatives,
    )


def ood(
    number,
    query,
    topic,
    family,
    difficulty,
    ood_type,
    grades,
    rationale,
    hard_negatives=None,
):

    return make_query(
        number=number,
        group="out_of_domain",
        query=query,
        topic=topic,
        family=family,
        difficulty=difficulty,
        query_type="out_of_domain",
        grades=grades,
        rationale=rationale,
        hard_negatives=hard_negatives,
        ood_type=ood_type,
    )


def build_combined_queries():

    return [

        combined(
            97,
            "A customer makes repeated small card "
            "payments within a short interval. How "
            "should the investigator assess the activity "
            "without assuming that authentication "
            "exemptions were applied?",
            "low_value_payment",
            "repeated_low_value_payments",
            "hard",
            {
                "PB-002": 3,
                "PB-003": 3,
                "KN-004": 3,
                "KN-020": 2,
            },
            "Behavioral patterns and authentication "
            "exemption eligibility require separate "
            "assessment.",
        ),

        combined(
            98,
            "A transaction has an unusually large "
            "amount and was approved by the issuer. "
            "Does the approval eliminate the need "
            "to investigate the spending anomaly?",
            "transaction_amount",
            "amount_vs_authorization",
            "medium",
            {
                "PB-001": 3,
                "KN-010": 3,
                "PB-008": 2,
            },
            "Issuer authorization does not establish "
            "genuine cardholder participation or "
            "normal spending behavior.",
        ),

        combined(
            99,
            "Several payments occur within minutes "
            "for one customer. How does this individual "
            "behavioral pattern differ from merchant-level "
            "monitoring of fraud and dispute trends?",
            "transaction_velocity",
            "customer_vs_merchant_monitoring",
            "hard",
            {
                "PB-003": 3,
                "KN-016": 3,
                "KN-019": 2,
            },
            "Individual transaction velocity and "
            "merchant-level fraud monitoring operate "
            "at different analytical levels.",
        ),

        combined(
            100,
            "A nighttime payment was made in a "
            "merchant category commonly associated "
            "with online shopping. Can these observations "
            "establish that the payment was remote?",
            "transaction_time",
            "time_category_vs_channel",
            "hard",
            {
                "PB-004": 3,
                "PB-006": 3,
                "KN-001": 2,
                "KN-021": 2,
            },
            "Time and category are behavioral context, "
            "not verified payment channel information.",
        ),

        combined(
            101,
            "A transaction has a large distance "
            "between registered customer and merchant "
            "coordinates. Can published cross-border "
            "fraud statistics establish that this "
            "transaction was international?",
            "geographical_context",
            "distance_vs_cross_border",
            "hard",
            {
                "PB-005": 3,
                "KN-022": 3,
            },
            "Reference coordinate distance cannot "
            "establish cross-border payment status.",
        ),

        combined(
            102,
            "A customer makes a purchase in an "
            "unfamiliar merchant category and later "
            "disputes the transaction. What should "
            "be examined before concluding that "
            "unauthorized fraud occurred?",
            "merchant_category",
            "category_and_dispute",
            "medium",
            {
                "PB-006": 3,
                "KN-006": 3,
                "KN-007": 2,
                "PB-008": 2,
            },
            "An unfamiliar category and a dispute "
            "do not independently establish fraud.",
        ),

        combined(
            103,
            "A customer has no previous recorded "
            "payments with a merchant. Can this "
            "absence of history establish whether "
            "the merchant has qualifying prior "
            "evidence under Visa CE3.0?",
            "new_merchant",
            "merchant_history_vs_ce3",
            "hard",
            {
                "PB-007": 3,
                "PB-008": 2,
                "KN-002": 3,
            },
            "Observed project history is not "
            "equivalent to verified CE3.0 evidence.",
        ),

        combined(
            104,
            "A customer has very limited transaction "
            "history. Can similar transactions from "
            "other customers replace the same-cardholder "
            "evidence required for a qualifying "
            "payment dispute response?",
            "limited_history",
            "historical_similarity_vs_identity",
            "hard",
            {
                "PB-008": 3,
                "PB-010": 3,
                "KN-002": 3,
            },
            "Similarity across unrelated customers "
            "cannot replace verified cardholder linkage.",
        ),

        combined(
            105,
            "A model assigns positive SHAP "
            "contributions to a payment that was "
            "approved by the issuer. Can either "
            "observation establish who actually "
            "participated in the purchase?",
            "conflicting_indicators",
            "shap_and_authorization",
            "hard",
            {
                "PB-009": 3,
                "KN-010": 3,
                "KN-007": 2,
            },
            "Model attribution and issuer approval "
            "do not independently prove participation.",
        ),

        combined(
            106,
            "A historical transaction has a legitimate "
            "dataset label and is highly similar "
            "to the disputed payment. Can it be "
            "treated as verified undisputed evidence "
            "under card network dispute rules?",
            "historical_similarity",
            "historical_label_vs_dispute_evidence",
            "hard",
            {
                "PB-010": 3,
                "KN-002": 3,
                "KN-007": 2,
            },
            "Synthetic historical labels do not "
            "establish verified dispute status or "
            "network eligibility.",
        ),

        combined(
            107,
            "An unflagged transaction is disputed "
            "because a purchased service was not "
            "provided. How should the investigator "
            "distinguish the model decision from "
            "the nature of the dispute?",
            "below_threshold",
            "below_threshold_fulfillment_dispute",
            "hard",
            {
                "PB-011": 3,
                "KN-006": 3,
                "KN-014": 2,
                "KN-007": 2,
            },
            "A fulfillment dispute does not "
            "automatically establish fraud or a "
            "false-negative model prediction.",
        ),

        combined(
            108,
            "An investigation report contains a "
            "full card number and a stored card "
            "verification code. Which source-based "
            "and project privacy rules are relevant?",
            "data_security",
            "pan_cvv_report_privacy",
            "medium",
            {
                "PB-012": 3,
                "KN-005": 3,
                "KN-025": 3,
            },
            "CVV retention restrictions, PAN masking "
            "and project privacy controls are relevant.",
        ),

        combined(
            109,
            "A suspicious transaction is associated "
            "with a previously unseen merchant. "
            "Can this behavioral indicator establish "
            "that the customer's account was taken over?",
            "account_takeover",
            "merchant_novelty_vs_account_control",
            "hard",
            {
                "PB-007": 3,
                "KN-024": 3,
                "KN-030": 3,
                "PB-008": 2,
            },
            "Merchant novelty does not establish "
            "unauthorized account access or control.",
        ),

        combined(
            110,
            "An analyst observes an unusually high "
            "transaction amount and suspects the "
            "customer was manipulated into making "
            "the payment. What additional evidence "
            "is required to support that interpretation?",
            "fraud_taxonomy",
            "amount_vs_payer_manipulation",
            "hard",
            {
                "PB-001": 3,
                "KN-028": 3,
                "KN-029": 2,
                "PB-009": 2,
            },
            "An amount anomaly does not establish "
            "payer manipulation or fraudulent intent.",
        ),

        combined(
            111,
            "A retrieved historical case and a "
            "merchant delivery receipt both appear "
            "to support a disputed transaction. "
            "Do these observations guarantee a "
            "successful dispute outcome?",
            "evidence",
            "similarity_and_dispute_outcome",
            "medium",
            {
                "PB-010": 3,
                "KN-013": 3,
                "KN-015": 3,
                "KN-007": 2,
            },
            "Historical similarity and fulfillment "
            "evidence do not guarantee a successful "
            "dispute outcome.",
        ),
    ]


def build_ood_queries():

    return [

        ood(
            112,
            "How does a solar panel convert "
            "sunlight into electricity?",
            "physics",
            "solar_energy_conversion",
            "easy",
            "far_domain",
            {},
            "The knowledge base does not contain "
            "photovoltaic engineering information.",
        ),

        ood(
            113,
            "What causes the seasonal migration "
            "of Arctic birds?",
            "biology",
            "bird_migration",
            "easy",
            "far_domain",
            {},
            "The knowledge base does not address "
            "animal migration.",
        ),

        ood(
            114,
            "How should a violin be tuned "
            "before an orchestral performance?",
            "music",
            "violin_tuning",
            "easy",
            "far_domain",
            {},
            "The knowledge base does not contain "
            "musical instrument instructions.",
        ),

        ood(
            115,
            "How should a commercial bank calculate "
            "its liquidity coverage ratio under "
            "Basel III?",
            "banking_regulation",
            "basel_liquidity_ratio",
            "hard",
            "near_domain",
            {
                "KN-023": 1,
            },
            "Operational fraud risk guidance does "
            "not provide liquidity coverage ratio rules.",
            ["KN-023"],
        ),

        ood(
            116,
            "What accounting entries are required "
            "to recognize expected credit losses "
            "under IFRS 9?",
            "financial_accounting",
            "ifrs_credit_losses",
            "medium",
            "near_domain",
            {},
            "The knowledge base does not contain "
            "IFRS 9 accounting requirements.",
        ),

        ood(
            117,
            "What exact interchange fee must a "
            "merchant pay for a specific international "
            "card transaction?",
            "payment_pricing",
            "interchange_fee_calculation",
            "hard",
            "near_domain",
            {
                "KN-022": 1,
                "KN-019": 1,
            },
            "Geographical fraud statistics and "
            "channel monitoring do not provide "
            "interchange fee schedules.",
            ["KN-022", "KN-019"],
        ),

        ood(
            118,
            "Which numerical hyperparameters should "
            "be used to train a convolutional "
            "neural network for detecting forged "
            "banknote images?",
            "computer_vision",
            "banknote_cnn_training",
            "medium",
            "near_domain",
            {
                "KN-031": 1,
            },
            "Payment instrument fraud taxonomy "
            "does not provide CNN training parameters.",
            ["KN-031"],
        ),

        ood(
            119,
            "What is the legally required capital "
            "reserve for a newly licensed payment "
            "institution in a particular jurisdiction?",
            "financial_licensing",
            "payment_institution_capital",
            "hard",
            "near_domain",
            {
                "KN-023": 1,
            },
            "Fraud-related operational risk guidance "
            "does not specify licensing capital requirements.",
            ["KN-023"],
        ),

        ood(
            120,
            "What exact cryptocurrency exchange "
            "transaction fee will be charged for "
            "a Bitcoin withdrawal tomorrow?",
            "cryptocurrency_pricing",
            "crypto_withdrawal_fee",
            "medium",
            "near_domain",
            {},
            "The knowledge base does not contain "
            "exchange fee schedules or future pricing.",
        ),
    ]


def validate_queries(
    queries,
    previous_queries,
    documents,
    design,
):

    heading("QUERY VALIDATION")

    document_ids = {
        doc["document_id"]
        for doc in documents
    }

    previous_ids = {
        query["query_id"]
        for query in previous_queries
    }

    previous_texts = {
        normalize(query["query"])
        for query in previous_queries
    }

    require(
        len(queries) == 24,
        "Expected remaining query count",
    )

    query_ids = {
        query["query_id"]
        for query in queries
    }

    require(
        len(query_ids) == len(queries),
        "Unique new query IDs",
    )

    require(
        query_ids == {
            f"Q-{number:03d}"
            for number in range(97, 121)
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
        "No exact duplicates among remaining queries",
    )

    require(
        set(normalized_queries).isdisjoint(
            previous_texts
        ),
        "No exact duplicates with previous queries",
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
        "Topics and query families verified",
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
            for grade
            in query["relevance_grades"].values()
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
            and query["origin"] == "new"
            for query in queries
        ),
        "Label status and rationale verified",
    )

    combined_queries = [
        query
        for query in queries
        if query["group"] == "combined"
    ]

    ood_queries = [
        query
        for query in queries
        if query["group"] == "out_of_domain"
    ]

    require(
        len(combined_queries)
        == design["groups"]["combined"]["new"]
        == 15,
        "Expected combined query count",
    )

    require(
        len(ood_queries)
        == design["groups"]["out_of_domain"]["new"]
        == 9,
        "Expected OOD query count",
    )

    require(
        all(
            any(
                doc_id.startswith("KN-")
                for doc_id in query["relevant_ids"]
            )
            and any(
                doc_id.startswith("PB-")
                for doc_id in query["relevant_ids"]
            )
            for query in combined_queries
        ),
        "Every combined query has source "
        "and playbook relevance",
    )

    require(
        all(
            any(
                grade == 3
                for grade
                in query["relevance_grades"].values()
            )
            for query in combined_queries
        ),
        "Every combined query has direct relevance",
    )

    require(
        all(
            query["expected_behavior"] == "retrieve"
            for query in combined_queries
        ),
        "Combined retrieval behavior verified",
    )

    require(
        all(
            not query["relevant_ids"]
            and all(
                grade < 2
                for grade
                in query["relevance_grades"].values()
            )
            for query in ood_queries
        ),
        "OOD queries have no proposed positive labels",
    )

    require(
        all(
            query["expected_behavior"] == "abstain"
            for query in ood_queries
        ),
        "OOD abstention behavior verified",
    )

    ood_counts = Counter(
        query["ood_type"]
        for query in ood_queries
    )

    require(
        ood_counts["far_domain"] == 3
        and ood_counts["near_domain"] == 6,
        "Expected OOD category distribution",
    )

    all_queries = previous_queries + queries

    require(
        len(all_queries)
        == design["target_queries"]
        == 120,
        "Total dataset query count verified",
    )

    require(
        len({
            query["query_id"]
            for query in all_queries
        }) == 120,
        "All dataset query IDs are unique",
    )

    require(
        len({
            normalize(query["query"])
            for query in all_queries
        }) == 120,
        "No exact duplicates in full query collection",
    )

    group_counts = Counter(
        query["group"]
        for query in all_queries
    )

    require(
        all(
            group_counts[group] == config["total"]
            for group, config
            in design["groups"].items()
        ),
        "Full dataset group targets verified",
    )


def prepare_output(path, queries):

    temporary_path = path.with_suffix(".tmp")

    with temporary_path.open(
        "w", encoding="utf-8"
    ) as file:

        json.dump(
            queries,
            file,
            ensure_ascii=False,
            indent=4,
        )

    require(
        load_json(temporary_path) == queries,
        f"JSON round-trip verified: {path.name}",
    )

    return temporary_path


def print_statistics(name, queries):

    heading(name)

    print(f"Queries: {len(queries)}")

    print("\nDifficulty distribution:")

    difficulty_counts = Counter(
        query["difficulty"]
        for query in queries
    )

    for difficulty in ["easy", "medium", "hard"]:

        print(
            f"{difficulty}: "
            f"{difficulty_counts[difficulty]}"
        )

    grade_counts = Counter(
        grade
        for query in queries
        for grade
        in query["relevance_grades"].values()
    )

    print("\nRelevance distribution:")

    for grade in range(4):

        print(
            f"Grade {grade}: "
            f"{grade_counts[grade]}"
        )

    print(
        f"Positive relevance labels: "
        f"{sum(len(q['relevant_ids']) for q in queries)}"
    )

    print(
        f"Hard negative labels: "
        f"{sum(len(q['hard_negative_ids']) for q in queries)}"
    )

    print(
        f"Graded pairs: "
        f"{sum(grade_counts.values())}"
    )

    print("\nGenerated queries:")

    for query in queries:

        references = ", ".join(
            query["relevant_ids"]
        )

        if not references:
            references = "No proposed positive labels"

        print(
            f"{query['query_id']} | "
            f"{query['difficulty']} | "
            f"{query['topic']} | "
            f"{references}"
        )


def main():

    start = time.perf_counter()

    checks.clear()

    heading("COMBINED AND OOD QUERY GENERATION")

    protected_hashes = dict(EXPECTED_HASHES)

    for path in [SOURCE_PATH, PROJECT_PATH]:

        require(
            path.is_file(),
            f"Previously generated input exists: "
            f"{path.name}",
        )

        protected_hashes[path] = sha256(path)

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
        not COMBINED_PATH.exists()
        and not OOD_PATH.exists(),
        "Output files do not already exist",
    )

    design = load_json(DESIGN_PATH)

    original = load_json(ORIGINAL_PATH)

    source_queries = load_json(SOURCE_PATH)

    project_queries = load_json(PROJECT_PATH)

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
        len(project_queries) == 24,
        "Project query count verified",
    )

    require(
        len(documents) == 44,
        "Knowledge document count verified",
    )

    previous_queries = (
        original
        + source_queries
        + project_queries
    )

    require(
        len(previous_queries) == 96,
        "Previous query collection verified",
    )

    combined_queries = build_combined_queries()

    ood_queries = build_ood_queries()

    new_queries = combined_queries + ood_queries

    validate_queries(
        new_queries,
        previous_queries,
        documents,
        design,
    )

    print_statistics(
        "COMBINED QUERY STATISTICS",
        combined_queries,
    )

    print_statistics(
        "OUT-OF-DOMAIN QUERY STATISTICS",
        ood_queries,
    )

    heading("OOD CATEGORY DISTRIBUTION")

    for category, count in sorted(
        Counter(
            query["ood_type"]
            for query in ood_queries
        ).items()
    ):

        print(f"{category}: {count}")

    heading("FULL QUERY COLLECTION")

    all_queries = previous_queries + new_queries

    group_counts = Counter(
        query["group"]
        for query in all_queries
    )

    for group, count in sorted(
        group_counts.items()
    ):

        print(f"{group}: {count}")

    print(f"Total queries: {len(all_queries)}")

    heading("SAVING GENERATED QUERIES")

    combined_temp = prepare_output(
        COMBINED_PATH,
        combined_queries,
    )

    ood_temp = prepare_output(
        OOD_PATH,
        ood_queries,
    )

    for path, expected_hash in protected_hashes.items():

        require(
            sha256(path) == expected_hash,
            f"Protected input unchanged: {path.name}",
        )

    combined_temp.replace(COMBINED_PATH)

    ood_temp.replace(OOD_PATH)

    print(f"[SAVED] {COMBINED_PATH}")

    print(f"[SAVED] {OOD_PATH}")

    heading("FINAL GENERATION STATUS")

    print(
        f"Generated combined queries: "
        f"{len(combined_queries)}"
    )

    print(
        f"Generated OOD queries: "
        f"{len(ood_queries)}"
    )

    print(
        f"Total new queries available: "
        f"{len(all_queries) - len(original)}"
    )

    print(
        f"Total available queries: "
        f"{len(all_queries)}"
    )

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

    print("Original evaluation modified: No")
    print("Source queries modified: No")
    print("Project queries modified: No")
    print("Knowledge base modified: No")
    print("Model modified: No")
    print("Index modified: No")
    print("Independent label validation: No")
    print("Semantic duplicate review completed: No")
    print("Development/holdout split assigned: No")

    print(
        "\n[PASS] Combined and OOD query "
        "generation completed successfully."
    )


if __name__ == "__main__":
    main()
