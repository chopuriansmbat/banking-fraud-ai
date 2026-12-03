
import hashlib
import json
import time
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]

EVALUATION_DIR = ROOT / "knowledge_base" / "evaluation"

DESIGN_PATH = EVALUATION_DIR / "evaluation_design.json"

ORIGINAL_PATH = EVALUATION_DIR / "knowledge_evaluation.json"

KNOWLEDGE_PATH = (
    ROOT / "knowledge_base" / "processed"
    / "knowledge_documents.json"
)

OUTPUT_PATH = EVALUATION_DIR / "source_queries.json"

EXPECTED_HASHES = {
    DESIGN_PATH:
        "EE55B99D65AD226C74956911E9F873FB0A14C40EF113886FBFE3E9BFCFD6D021",
    ORIGINAL_PATH:
        "96AA7B777CE84AD78FCED7B44592329506FEE0CE200C31BC2785E26B3E797974",
    KNOWLEDGE_PATH:
        "E7E69AA6567B77A00866BB519ADED38EE0CEDE393DC720ADFBEA1ECD10D81217",
}


checks = []


def heading(title):
    print(f"\n{title}")
    print("=" * 70)


def require(condition, message):

    passed = bool(condition)

    checks.append(passed)

    if not passed:
        raise RuntimeError(message)

    print(f"[PASS] {message}")


def sha256(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest().upper()


def load_json(path):

    with path.open(
        "r", encoding="utf-8-sig"
    ) as file:

        return json.load(file)


def normalize(text):

    return " ".join(
        text.casefold().split()
    )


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

    hard_negatives = hard_negatives or []

    return {
        "query_id": f"Q-{number:03d}",
        "group": "source_based",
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
        "hard_negative_ids": hard_negatives,
        "label_rationale": rationale,
        "label_status": "proposed",
        "label_completeness": "partial",
        "origin": "new",
    }


def build_queries():

    return [

        make_query(
            37,
            "Does submitting relevant supporting evidence "
            "guarantee a successful outcome in a card "
            "payment dispute?",
            "evidence",
            "dispute_outcome",
            "easy",
            "conceptual",
            {"KN-015": 3},
            "Evidence does not guarantee dispute acceptance.",
        ),

        make_query(
            38,
            "What should an investigator consider when "
            "deciding whether documentation addresses "
            "the specific claim raised by a cardholder?",
            "evidence",
            "claim_specific_evidence",
            "medium",
            "conceptual",
            {"KN-007": 3},
            "Evidence must address the specific dispute claim.",
        ),

        make_query(
            39,
            "Why must dispute eligibility, submission timing "
            "and permitted documentation be checked before "
            "proceeding with a dispute response?",
            "dispute",
            "dispute_procedure",
            "easy",
            "conceptual",
            {"KN-009": 3},
            "Review depends on eligibility, timing and stage.",
        ),

        make_query(
            40,
            "How does verification of a PIN by the payment "
            "card chip differ from verification performed "
            "by the card issuer?",
            "authentication",
            "pin_verification",
            "easy",
            "comparative",
            {"KN-027": 3, "KN-012": 1},
            "KN-027 directly distinguishes online and offline PIN.",
            ["KN-012"],
        ),

        make_query(
            41,
            "A remote purchase was made using stolen card "
            "credentials. What authentication and customer "
            "linkage information should be examined?",
            "card_not_present_fraud",
            "remote_payment_risk",
            "medium",
            "scenario_based",
            {"KN-001": 3, "KN-018": 2, "KN-017": 2},
            "Remote fraud review requires authentication "
            "and cardholder linkage evidence.",
        ),

        make_query(
            42,
            "Two earlier purchases resemble a disputed "
            "payment. What additional eligibility and timing "
            "conditions must be satisfied before using them "
            "under Visa Compelling Evidence 3.0?",
            "historical_evidence",
            "ce3_historical_evidence",
            "hard",
            "scenario_based",
            {"KN-002": 3, "KN-009": 2},
            "Historical similarity alone does not establish "
            "CE3.0 eligibility.",
        ),

        make_query(
            43,
            "Can the fraud rates observed for authenticated "
            "and unauthenticated card payments establish "
            "whether a particular payment was fraudulent?",
            "authentication",
            "sca_fraud_risk",
            "hard",
            "boundary_case",
            {"KN-003": 3, "KN-018": 1},
            "Aggregate fraud observations do not establish "
            "individual transaction outcomes.",
            ["KN-018"],
        ),

        make_query(
            44,
            "What conditions beyond the amount of a payment "
            "must be considered when assessing eligibility "
            "for a European authentication exemption?",
            "low_value_fraud",
            "sca_exemption_conditions",
            "medium",
            "conceptual",
            {"KN-004": 3, "KN-020": 1},
            "Exemption eligibility depends on multiple "
            "conditions, not amount alone.",
            ["KN-020"],
        ),

        make_query(
            45,
            "Does encrypting a stored card verification "
            "code make its retention permissible after "
            "payment authorization?",
            "data_security",
            "cvv_retention",
            "medium",
            "boundary_case",
            {"KN-005": 3, "KN-025": 1},
            "Encryption does not remove the CVV retention "
            "prohibition.",
            ["KN-025"],
        ),

        make_query(
            46,
            "A customer recognizes a merchant but disputes "
            "a purchase because the goods were not delivered. "
            "Why should the dispute not automatically be "
            "classified as unauthorized payment fraud?",
            "dispute",
            "dispute_vs_fraud",
            "medium",
            "scenario_based",
            {"KN-006": 3, "KN-007": 2, "KN-013": 2},
            "Fulfillment disputes are not necessarily "
            "unauthorized payment fraud.",
        ),

        make_query(
            47,
            "Which records can establish a connection "
            "between a disputed purchase and a refund "
            "issued by the merchant?",
            "refund",
            "refund_evidence",
            "easy",
            "conceptual",
            {"KN-008": 3, "KN-009": 2},
            "Refund documentation must link the refund "
            "to the original transaction.",
        ),

        make_query(
            48,
            "An issuer approved a card payment, but the "
            "customer denies participating in the purchase. "
            "What evidence is still necessary?",
            "authorization",
            "authorization_vs_participation",
            "medium",
            "scenario_based",
            {
                "KN-010": 3,
                "KN-007": 2,
                "KN-017": 2,
                "KN-026": 2,
            },
            "Authorization alone does not prove "
            "cardholder participation.",
        ),

        make_query(
            49,
            "Why can a counterfeit card-present payment "
            "involving an improperly read chip remain "
            "subject to a fraud dispute despite authorization?",
            "emv",
            "emv_counterfeit",
            "medium",
            "conceptual",
            {"KN-011": 3, "KN-010": 2, "KN-012": 1},
            "Authorization does not remove applicable "
            "counterfeit dispute conditions.",
            ["KN-012"],
        ),

        make_query(
            50,
            "What distinguishes unauthorized use of a "
            "genuine PIN-preferring chip card from a "
            "counterfeit chip card dispute?",
            "emv",
            "emv_fraud_distinction",
            "medium",
            "comparative",
            {"KN-012": 3, "KN-011": 3, "KN-027": 2},
            "Genuine card misuse and counterfeit card "
            "fraud have distinct conditions.",
        ),

        make_query(
            51,
            "A merchant provides a delivery receipt. "
            "Why is delivery to an address insufficient "
            "on its own to establish cardholder authorization?",
            "evidence",
            "delivery_linkage",
            "hard",
            "boundary_case",
            {"KN-013": 3, "KN-007": 2, "KN-026": 2},
            "Delivery records require appropriate linkage "
            "to the purchase and cardholder.",
        ),

        make_query(
            52,
            "What customer profile, service access and "
            "device records may support the review of "
            "a disputed digital subscription purchase?",
            "evidence",
            "digital_fulfillment",
            "medium",
            "scenario_based",
            {"KN-014": 3, "KN-026": 2, "KN-007": 2},
            "Digital fulfillment review can use verified "
            "profile and service access records.",
        ),

        make_query(
            53,
            "Which merchant-level changes in transaction "
            "volume and repeated disputes may indicate "
            "a need for stronger fraud prevention controls?",
            "monitoring",
            "merchant_fraud_monitoring",
            "easy",
            "conceptual",
            {"KN-016": 3, "KN-019": 2},
            "Merchant monitoring identifies recurring "
            "fraud and dispute exposure.",
        ),

        make_query(
            54,
            "Why should address verification and card "
            "verification results be interpreted in the "
            "context of market and implementation support?",
            "authentication",
            "avs_verification",
            "medium",
            "conceptual",
            {"KN-017": 3},
            "Verification usefulness depends on "
            "implementation and market support.",
        ),

        make_query(
            55,
            "Does using Visa Secure automatically establish "
            "that a merchant qualifies for protection "
            "against every fraud dispute?",
            "authentication",
            "visa_secure_eligibility",
            "hard",
            "boundary_case",
            {"KN-018": 3, "KN-003": 1},
            "Protection depends on qualifying processing "
            "and authentication data.",
            ["KN-003"],
        ),

        make_query(
            56,
            "How can grouping disputes by sales channel "
            "and dispute reason help identify recurring "
            "merchant operational problems?",
            "monitoring",
            "channel_monitoring",
            "easy",
            "conceptual",
            {"KN-019": 3, "KN-016": 2},
            "Channel-level dispute tracking supports "
            "operational monitoring.",
        ),

        make_query(
            57,
            "Why might small payment authentication "
            "exemptions be considered a possible fraud "
            "mechanism rather than proof of fraud?",
            "low_value_fraud",
            "low_value_fraud_hypothesis",
            "hard",
            "boundary_case",
            {"KN-020": 3, "KN-004": 2},
            "The reported mechanism is a hypothesis "
            "and requires independent verification.",
        ),

        make_query(
            58,
            "What difference between remote and non-remote "
            "card payments was observed in the reported "
            "distribution of card fraud?",
            "channel_risk",
            "remote_payment_risk",
            "easy",
            "comparative",
            {"KN-021": 3, "KN-001": 2},
            "Reported card fraud predominantly involved "
            "remote payments.",
        ),

        make_query(
            59,
            "Can the distance between a merchant and "
            "a customer's registered coordinates establish "
            "that the payment involved a counterparty "
            "outside the EEA?",
            "geography",
            "distance_vs_cross_border",
            "hard",
            "boundary_case",
            {"KN-022": 3, "PB-005": 2},
            "Merchant distance is not verified "
            "cross-border payment status.",
        ),

        make_query(
            60,
            "Which reported fraud drivers contribute "
            "to banks treating payment fraud as an "
            "important operational risk?",
            "operational_risk",
            "fraud_operational_risk",
            "easy",
            "conceptual",
            {"KN-023": 3, "KN-028": 2, "KN-032": 2},
            "Credential compromise and social engineering "
            "are reported operational risk drivers.",
        ),

        make_query(
            61,
            "Why does unauthorized use of a lost payment "
            "card not necessarily demonstrate that an "
            "existing customer account was taken over?",
            "account_takeover",
            "account_control_distinction",
            "medium",
            "comparative",
            {"KN-024": 3, "KN-030": 3},
            "Account takeover requires unauthorized "
            "account access or control.",
        ),

        make_query(
            62,
            "How many final PAN digits does the cited "
            "Mastercard guidance recommend displaying "
            "in supporting dispute documentation?",
            "data_security",
            "pan_masking",
            "easy",
            "conceptual",
            {"KN-025": 3, "KN-005": 1},
            "The guidance recommends displaying "
            "only the final four PAN digits.",
            ["KN-005"],
        ),

        make_query(
            63,
            "What merchant records may support an eligible "
            "Mastercard remote transaction second-presentment "
            "response concerning cardholder participation?",
            "evidence",
            "mastercard_second_presentment",
            "medium",
            "conceptual",
            {"KN-026": 3, "KN-007": 2},
            "Relevant merchant records depend on "
            "the applicable dispute scenario.",
        ),

        make_query(
            64,
            "A legitimate account holder is deceived into "
            "initiating a payment. How should this situation "
            "be distinguished from intentional fraud "
            "by an authorized payer?",
            "fraud_taxonomy",
            "authorized_payer_distinction",
            "medium",
            "comparative",
            {"KN-028": 3, "KN-029": 3},
            "Manipulation and deliberate fraudulent "
            "intent are distinct mechanisms.",
        ),

        make_query(
            65,
            "Can a payment be fraudulent even when the "
            "person initiating it is entitled to use "
            "the payment account?",
            "fraud_taxonomy",
            "fraudulent_authorized_payer",
            "medium",
            "boundary_case",
            {"KN-029": 3, "KN-028": 2},
            "An authorized initiator may act fraudulently "
            "or be manipulated into making a payment.",
        ),

        make_query(
            66,
            "An unauthorized person initiates a payment "
            "using valid account information without gaining "
            "control of the account. How does this differ "
            "from account takeover?",
            "fraud_taxonomy",
            "account_control_distinction",
            "hard",
            "comparative",
            {"KN-030": 3, "KN-024": 2, "KN-031": 2},
            "Instrument misuse does not necessarily "
            "involve account control.",
        ),

        make_query(
            67,
            "How does the unauthorized electronic use "
            "of genuine payment information differ from "
            "creating an imitation physical payment instrument?",
            "fraud_taxonomy",
            "digital_vs_counterfeit",
            "easy",
            "comparative",
            {"KN-031": 3, "KN-011": 2},
            "The taxonomy distinguishes digital misuse "
            "from physical instrument imitation.",
        ),

        make_query(
            68,
            "What distinguishes unauthorized acquisition "
            "of login credentials from impersonation "
            "using other authentication information?",
            "fraud_taxonomy",
            "credential_vs_impersonation",
            "medium",
            "comparative",
            {"KN-032": 3, "KN-030": 1},
            "Credential acquisition and impersonation "
            "are distinct authentication mechanisms.",
            ["KN-030"],
        ),

        make_query(
            69,
            "Can an investigator assume that a payment "
            "was exempt from strong customer authentication "
            "solely because its amount was small?",
            "low_value_fraud",
            "sca_exemption_conditions",
            "hard",
            "boundary_case",
            {"KN-004": 3, "KN-020": 2},
            "Small amount alone cannot establish "
            "authentication exemption eligibility.",
        ),

        make_query(
            70,
            "Does a merchant's successful refund establish "
            "that the original payment was fraudulent?",
            "refund",
            "refund_vs_fraud",
            "hard",
            "boundary_case",
            {"KN-008": 3, "KN-006": 2, "KN-015": 1},
            "A refund does not determine the fraud "
            "status of the original transaction.",
            ["KN-015"],
        ),

        make_query(
            71,
            "Can a merchant category label be treated "
            "as verified evidence that a card payment "
            "was made remotely?",
            "channel_risk",
            "category_vs_channel",
            "hard",
            "boundary_case",
            {"KN-021": 3, "PB-006": 2, "KN-019": 1},
            "Merchant category does not establish "
            "the actual payment channel.",
            ["KN-019"],
        ),

        make_query(
            72,
            "Does evidence that login credentials were "
            "compromised establish that an attacker "
            "successfully gained account control and "
            "initiated an unauthorized payment?",
            "account_takeover",
            "credential_compromise_vs_control",
            "hard",
            "boundary_case",
            {"KN-032": 3, "KN-030": 2, "KN-024": 2},
            "Credential compromise alone does not "
            "establish successful account takeover.",
        ),
    ]


def main():

    start = time.perf_counter()

    heading("SOURCE QUERY GENERATION")

    for path, expected_hash in EXPECTED_HASHES.items():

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
    documents = load_json(KNOWLEDGE_PATH)

    require(
        len(original) == 36,
        "Original query count verified",
    )

    require(
        len(documents) == 44,
        "Knowledge document count verified",
    )

    document_ids = {
        doc["document_id"]
        for doc in documents
    }

    source_ids = {
        doc["document_id"]
        for doc in documents
        if doc["knowledge_type"] == "source_based"
    }

    require(
        len(source_ids) == 32,
        "Source document count verified",
    )

    queries = build_queries()

    heading("QUERY VALIDATION")

    target = design["groups"]["source_based"]["new"]

    require(
        len(queries) == target == 36,
        "Expected source query count",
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
            for number in range(37, 73)
        },
        "Expected query ID sequence",
    )

    original_ids = {
        query["query_id"]
        for query in original
    }

    require(
        query_ids.isdisjoint(original_ids),
        "No original query ID overlap",
    )

    normalized_queries = [
        normalize(query["query"])
        for query in queries
    ]

    require(
        len(set(normalized_queries)) == len(queries),
        "No exact duplicates among new queries",
    )

    original_texts = {
        normalize(query["query"])
        for query in original
    }

    require(
        set(normalized_queries).isdisjoint(
            original_texts
        ),
        "No exact duplicates with original queries",
    )

    require(
        all(
            query["group"] == "source_based"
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
            set(query["relevance_grades"])
            .issubset(document_ids)
            for query in queries
        ),
        "All graded document IDs are valid",
    )

    require(
        all(
            type(grade) is int and 0 <= grade <= 3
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
                and doc_id in source_ids
                for doc_id, grade
                in query["relevance_grades"].items()
            )
            for query in queries
        ),
        "Every query has direct source relevance",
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

    covered_sources = {
        doc_id
        for query in queries
        for doc_id in query["relevant_ids"]
        if doc_id in source_ids
    }

    require(
        covered_sources == source_ids,
        "All source documents have proposed coverage",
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

    for query_type, count in sorted(
        Counter(
            query["query_type"]
            for query in queries
        ).items()
    ):

        print(f"{query_type}: {count}")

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

    hard_negative_count = sum(
        len(query["hard_negative_ids"])
        for query in queries
    )

    positive_count = sum(
        len(query["relevant_ids"])
        for query in queries
    )

    heading("GENERATED QUERIES")

    for query in queries:

        print(
            f"{query['query_id']} | "
            f"{query['difficulty']} | "
            f"{query['topic']} | "
            f"{', '.join(query['relevant_ids'])}"
        )

    heading("SAVING SOURCE QUERIES")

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

    for path, expected_hash in EXPECTED_HASHES.items():

        require(
            sha256(path) == expected_hash,
            f"Protected input unchanged: {path.name}",
        )

    temporary_path.replace(OUTPUT_PATH)

    print(f"[SAVED] {OUTPUT_PATH}")

    heading("FINAL GENERATION STATUS")

    print(f"Generated source queries: {len(queries)}")
    print(f"Positive relevance labels: {positive_count}")
    print(f"Hard negative labels: {hard_negative_count}")
    print(f"Graded pairs: {sum(grade_counts.values())}")

    print(
        f"Source document coverage: "
        f"{len(covered_sources)}/{len(source_ids)}"
    )

    print(f"Unique query families: {len(set(
        query['query_family'] for query in queries
    ))}")

    print(f"Total checks: {len(checks)}")
    print(f"Passed checks: {sum(checks)}")
    print(f"Failed checks: {len(checks) - sum(checks)}")

    print(
        f"Execution time: "
        f"{time.perf_counter() - start:.4f} s"
    )

    print("Original evaluation modified: No")
    print("Knowledge base modified: No")
    print("Model modified: No")
    print("Index modified: No")
    print("Independent label validation: No")
    print("Semantic duplicate review completed: No")
    print("Development/holdout split assigned: No")

    print(
        "\n[PASS] Source query generation "
        "completed successfully."
    )


if __name__ == "__main__":
    main()
