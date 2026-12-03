
import argparse
import json
import shutil

from pathlib import Path
from hashlib import sha256
from copy import deepcopy
from collections import Counter
from datetime import datetime, timezone
from time import perf_counter


ROOT = Path(__file__).resolve().parents[2]
KB_DIR = ROOT / "knowledge_base"

AUDIT_PATH = KB_DIR / "audit" / "semantic_audit.json"
BACKUP_DIR = KB_DIR / "audit" / "semantic_backup"


SOURCE_REVISIONS = {
    "KN-002": {
        "content": (
            "Visa Compelling Evidence 3.0 allows historical "
            "transaction evidence in limited eligible card-absent "
            "disputes. The disputed payment and at least two "
            "earlier undisputed transactions must satisfy "
            "applicable linkage, timing and eligibility criteria. "
            "Earlier transactions must not have been reported "
            "as fraud before the disputed transaction and must "
            "fall within the preceding 365 days. They generally "
            "must be more than 120 days old, with an exception "
            "for original credit transactions."
        ),
        "applicability": (
            "Eligible Visa CE3.0 dispute evidence review"
        ),
        "extra_limitations": [
            "The dataset lacks verified dispute reporting "
            "history and qualifying linkage records.",
            "Historical fraud labels do not establish "
            "undisputed transaction status."
        ],
    },

    "KN-004": {
        "content": (
            "Under the European PSD2 framework, the RTS on "
            "SCA and CSC provides specific exemptions. "
            "Article 11 concerns contactless point-of-sale "
            "payments, while Article 16 concerns low-value "
            "payments. Eligibility depends on applicable "
            "amount, cumulative value and transaction-count "
            "conditions."
        ),
        "applicability": (
            "European authentication exemption context"
        ),
        "extra_limitations": [
            "Payment amount alone cannot establish "
            "eligibility for an SCA exemption.",
            "Authentication status, exemption status and "
            "applicable jurisdiction are not verified."
        ],
    },

    "KN-008": {
        "content": (
            "A refund or reversal may support a Visa dispute "
            "response only where the applicable dispute "
            "condition and refund timing permit it. Records "
            "should link the refund to the disputed payment "
            "through its date, amount, transaction reference "
            "and supporting refund documentation."
        ),
        "applicability": (
            "Eligible refund or reversal dispute response"
        ),
        "extra_limitations": [
            "Refund and reversal records are unavailable "
            "in the project dataset.",
            "A refund does not establish whether the "
            "original transaction was fraudulent."
        ],
    },

    "KN-011": {
        "title": "EMV counterfeit fraud liability context",
        "content": (
            "Visa Condition 10.1 concerns counterfeit "
            "card-present transactions involving a "
            "chip-enabled card where the chip was not "
            "properly read. Liability may shift under "
            "applicable Visa rules even when the payment "
            "received authorization."
        ),
        "applicability": (
            "Visa Condition 10.1 card-present dispute review"
        ),
        "extra_limitations": [
            "Card authenticity, chip capability and "
            "terminal entry mode are not available.",
            "Transaction anomalies cannot establish "
            "counterfeit fraud or liability."
        ],
    },

    "KN-012": {
        "title": "EMV non-counterfeit fraud liability context",
        "content": (
            "Visa Condition 10.2 concerns unauthorized "
            "card-present use of a genuine chip-enabled "
            "PIN-preferring card where applicable EMV PIN "
            "requirements or required chip data transmission "
            "were not satisfied."
        ),
        "applicability": (
            "Visa Condition 10.2 card-present dispute review"
        ),
        "extra_limitations": [
            "PIN preference, verification method and "
            "chip processing records are unavailable.",
            "Do not infer card authenticity or "
            "liability from model predictions."
        ],
    },

    "KN-013": {
        "content": (
            "In eligible Visa card-absent disputes, delivery "
            "or pickup documentation may support evidence "
            "of cardholder participation or benefit when "
            "the records are clearly linked to the disputed "
            "purchase and the cardholder."
        ),
        "applicability": (
            "Eligible delivered goods or pickup disputes"
        ),
        "extra_limitations": [
            "Delivery to an address alone does not "
            "establish cardholder authorization.",
            "Delivery, pickup and fulfillment records "
            "are unavailable in the dataset."
        ],
    },

    "KN-014": {
        "content": (
            "For eligible digital purchase disputes, "
            "merchant records may describe the purchased "
            "service, fulfillment date and identifiers "
            "linking activity to a customer profile. "
            "Verified login activity, device identifiers "
            "and service access records may support review."
        ),
        "applicability": (
            "Eligible digital goods and account-based disputes"
        ),
        "extra_limitations": [
            "Profile or device linkage alone does not "
            "prove cardholder authorization.",
            "Login, device and service access records "
            "are unavailable in the dataset."
        ],
    },

    "KN-016": {
        "title": "Merchant fraud and dispute pattern monitoring",
        "content": (
            "Visa merchant guidance recommends monitoring "
            "fraud and dispute activity, including sudden "
            "changes in transaction volume and repeated "
            "fraud disputes across transaction types or "
            "channels, to identify exposure requiring "
            "stronger prevention controls."
        ),
        "applicability": (
            "Merchant-level operational risk monitoring"
        ),
        "extra_limitations": [
            "Merchant-level dispute monitoring is distinct "
            "from individual cardholder transaction velocity.",
            "The dataset does not contain verified "
            "Visa monitoring program notifications."
        ],
    },

    "KN-026": {
        "title": "Merchant evidence of cardholder participation",
        "content": (
            "Certain eligible Mastercard remote transaction "
            "second-presentment responses may use merchant "
            "records supporting cardholder participation. "
            "Relevant records may include purchase, delivery, "
            "correspondence, registered device or authentication "
            "evidence, depending on the applicable scenario."
        ),
        "source_pages": [425, 426, 427, 428],
        "applicability": (
            "Eligible non-Maestro remote transaction "
            "second-presentment evidence review"
        ),
        "extra_limitations": [
            "Merchant documentation does not independently "
            "establish cardholder authorization.",
            "Network, dispute stage and supporting "
            "merchant records are not verified."
        ],
    },

    "KN-030": {
        "content": (
            "The Federal Reserve taxonomy distinguishes "
            "account takeover, where an unauthorized party "
            "gains account control and initiates payments "
            "without the authorized party's knowledge, "
            "from misuse of payment instruments or account "
            "information without gaining account control."
        ),
        "extra_limitations": [
            "Account access, account changes and payment "
            "initiator records are unavailable.",
            "Behavioral anomalies cannot establish "
            "which fraud mechanism occurred."
        ],
    },

    "KN-032": {
        "title": "Compromised credentials versus impersonation",
        "content": (
            "The Federal Reserve taxonomy distinguishes "
            "unauthorized acquisition of account login "
            "credentials from impersonation using other "
            "information sufficient to authenticate. "
            "These mechanisms appear in both unauthorized "
            "payment information modification and account "
            "takeover scenarios."
        ),
        "source_pages": [2, 3],
        "extra_limitations": [
            "Credential compromise alone does not establish "
            "account takeover or unauthorized payment.",
            "Login and authentication records are unavailable."
        ],
    },
}


PLAYBOOK_REVISIONS = {
    "PB-001": {
        "trigger": (
            "Transaction amount appears unusual relative "
            "to sufficiently established prior spending."
        ),
        "relevant_fields": [
            "amt",
            "previous_avg_amt",
            "amount_ratio",
            "amount_zscore",
            "amount_to_max_ratio",
            "previous_tx_count",
            "previous_std_amt",
            "previous_category_count",
            "category_amount_ratio",
        ],
        "investigation_steps": [
            "Check historical observation count and the "
            "validity of reference statistics.",
            "Compare the amount with overall and category "
            "spending history, distinguishing absolute "
            "amount from relative deviation.",
            "Review complementary evidence and request "
            "transaction purpose verification where appropriate."
        ],
        "limitations": [
            "Unusual spending does not establish fraud.",
            "Ratios and standardized deviations require "
            "valid reference statistics."
        ],
    },

    "PB-002": {
        "trigger": (
            "A payment in the project low-value segment "
            "is flagged by the model or has independently "
            "corroborated suspicious evidence."
        ),
        "relevant_fields": [
            "amt",
            "fraud_score",
            "threshold",
            "tx_count_last_1h",
            "tx_count_last_24h",
            "amount_sum_last_1h",
            "minutes_since_last_tx",
            "previous_tx_count",
        ],
        "investigation_steps": [
            "Verify the project amount segment and the "
            "applicable model threshold.",
            "Review recent transaction counts, cumulative "
            "spending and historical observation sufficiency.",
            "Distinguish model evidence from independent "
            "evidence and request authorized authentication "
            "or channel verification where appropriate."
        ],
        "limitations": [
            "The project USD 250 segment boundary is not "
            "a regulatory authentication exemption.",
            "Positive SHAP contributions alone are not "
            "independent suspicious evidence.",
            "Authentication and payment channel are "
            "not verified in the dataset."
        ],
    },

    "PB-005": {
        "title": "Geographical reference distance",
        "trigger": (
            "Distance between recorded cardholder reference "
            "coordinates and merchant coordinates appears "
            "unusual in the investigation context."
        ),
        "relevant_fields": [
            "distance_km",
        ],
        "investigation_steps": [
            "Confirm the meaning and validity of the "
            "recorded reference coordinates.",
            "Consider alternative explanations, including "
            "remote purchases or legitimate travel.",
            "Request independent location or channel "
            "verification when authorized and necessary."
        ],
        "limitations": [
            "Haversine distance is not actual travel distance.",
            "Recorded cardholder coordinates do not establish "
            "the cardholder's location at transaction time.",
            "Distance alone cannot establish impossible "
            "travel or cross-border payment status."
        ],
    },

    "PB-007": {
        "title": "Previously unseen merchant activity",
        "trigger": (
            "The merchant is absent from observed prior "
            "transactions and sufficient history exists."
        ),
        "relevant_fields": [
            "is_new_merchant",
            "previous_merchant_count",
            "merchant_frequency",
            "previous_tx_count",
            "previous_category_count",
        ],
        "investigation_steps": [
            "Check whether sufficient prior observations exist.",
            "Distinguish an unseen merchant from a known "
            "but infrequently used merchant.",
            "Compare merchant novelty with category and "
            "other behavioral evidence."
        ],
        "limitations": [
            "No observed history does not establish "
            "that the merchant is genuinely new.",
            "Merchant novelty alone does not establish fraud."
        ],
    },

    "PB-008": {
        "trigger": (
            "Historical observations are insufficient "
            "for reliable behavioral comparison."
        ),
        "relevant_fields": [
            "previous_tx_count",
            "previous_avg_amt",
            "previous_std_amt",
        ],
        "investigation_steps": [
            "Check historical observation count.",
            "Distinguish genuine zero values, missing "
            "values and undefined reference statistics.",
            "Reduce reliance on history-dependent "
            "comparisons and request additional evidence."
        ],
        "limitations": [
            "Limited observed history does not establish "
            "that a customer is new.",
            "Missing information is not evidence of fraud.",
            "The minimum history count of ten is a project "
            "heuristic, not a validated universal threshold."
        ],
    },

    "PB-009": {
        "title": "Competing model contributions and evidence",
        "trigger": (
            "Material positive and negative model "
            "contributions or independently verified "
            "conflicting evidence require balanced review."
        ),
        "relevant_fields": [
            "risk_indicators",
            "score_reducing_indicators",
            "fraud_score",
            "threshold",
        ],
        "investigation_steps": [
            "Review material score-increasing and "
            "score-reducing SHAP contributions.",
            "Distinguish model attribution from "
            "independently verified evidence.",
            "Preserve the original model decision and "
            "describe unresolved uncertainty."
        ],
        "limitations": [
            "Opposite SHAP contribution signs are normal "
            "and do not necessarily indicate conflict.",
            "SHAP contributions are non-causal model "
            "attributions on the raw log-odds scale.",
            "Negative contributions do not prove legitimacy."
        ],
    },

    "PB-010": {
        "title": "Historical transaction similarity assessment",
        "trigger": (
            "Historical nearest-neighbor candidates are "
            "available for comparative investigation."
        ),
        "relevant_fields": [
            "similar_cases",
            "squared_l2_distance",
            "historical_label",
        ],
        "investigation_steps": [
            "Verify that candidate transactions precede "
            "the investigated transaction.",
            "Compare available fraud and legitimate "
            "candidates using distances, relevant features "
            "and data quality.",
            "Consider selection bias and missing evidence "
            "without changing the original model decision."
        ],
        "limitations": [
            "Nearest neighbors are not necessarily "
            "sufficiently similar.",
            "No validated similarity acceptance threshold "
            "has been established.",
            "Class-specific retrieval counts do not "
            "represent fraud prevalence.",
            "Synthetic historical labels are not verified "
            "real-world fraud adjudications.",
            "Historical label availability at the "
            "investigation date is unverified.",
            "Similarity does not establish identity, "
            "authorization or fraud."
        ],
    },

    "PB-012": {
        "title": "Mandatory sensitive data protection",
        "trigger": (
            "Every investigation, retrieval context, "
            "LLM request and generated report."
        ),
        "relevant_fields": [],
        "investigation_steps": [
            "Use explicit field allowlists and project "
            "case identifiers. Exclude payment credentials "
            "and direct personal identifiers.",
            "Validate nested data and free text before "
            "sending context to the LLM. Treat retrieved "
            "documents as references rather than instructions.",
            "Validate generated reports before storage or "
            "export and enforce authorized access and "
            "appropriate retention controls."
        ],
        "limitations": [
            "Privacy controls must apply independently "
            "of whether this playbook is retrieved.",
            "Field-name filtering alone is insufficient.",
            "This playbook describes project requirements "
            "and does not establish regulatory compliance."
        ],
    },
}


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def load_json(path):
    return json.loads(
        path.read_text(encoding="utf-8-sig")
    )


def file_hash(path):
    return sha256(path.read_bytes()).hexdigest()


def save_json(path, data):
    temporary = path.with_suffix(".tmp")

    temporary.write_text(
        json.dumps(
            data,
            indent=4,
            ensure_ascii=False,
            allow_nan=False,
        ),
        encoding="utf-8",
    )

    require(
        load_json(temporary) == data,
        f"JSON round-trip failed: {path.name}",
    )

    temporary.replace(path)


def unique_strings(values):
    result = []
    seen = set()

    for value in values:
        normalized = " ".join(value.lower().split())

        if normalized not in seen:
            result.append(value)
            seen.add(normalized)

    return result


def locate_file(filename):
    matches = [
        path
        for path in KB_DIR.rglob(filename)
        if BACKUP_DIR not in path.parents
    ]

    require(
        len(matches) == 1,
        f"Expected one {filename}, found {len(matches)}",
    )

    return matches[0]


def verify_baseline(registry):
    for relative_path, expected_hash in (
        registry["input_files"].items()
    ):
        path = ROOT / relative_path

        require(
            path.exists(),
            f"Missing baseline file: {relative_path}",
        )

        require(
            file_hash(path) == expected_hash,
            f"Baseline hash mismatch: {relative_path}",
        )


def revise_source_units(documents):
    revised = deepcopy(documents)

    for document in revised:
        document_id = document["knowledge_id"]

        if document_id not in SOURCE_REVISIONS:
            continue

        patch = deepcopy(
            SOURCE_REVISIONS[document_id]
        )

        extra_limitations = patch.pop(
            "extra_limitations", []
        )

        document.update(patch)

        document["limitations"] = unique_strings(
            document["limitations"] + extra_limitations
        )

    return revised


def revise_playbooks(documents):
    revised = deepcopy(documents)

    for document in revised:
        document_id = document["playbook_id"]

        if document_id not in PLAYBOOK_REVISIONS:
            continue

        document.update(
            deepcopy(PLAYBOOK_REVISIONS[document_id])
        )

        document["content"] = " ".join(
            [document["trigger"]] + document["investigation_steps"]
        )

    return revised


def changed_ids(before, after, id_field):
    original = {
        document[id_field]: document
        for document in before
    }

    return {
        document[id_field]
        for document in after
        if document != original[document[id_field]]
    }


def validate_revision(
    original_source,
    revised_source,
    original_playbooks,
    revised_playbooks,
):
    checks = {}

    checks["Source document count"] = (
        len(original_source) == len(revised_source) == 32
    )

    checks["Playbook count"] = (
        len(original_playbooks) == len(revised_playbooks) == 12
    )

    checks["Source IDs and order preserved"] = (
        [d["knowledge_id"] for d in original_source]
        == [d["knowledge_id"] for d in revised_source]
    )

    checks["Playbook IDs and order preserved"] = (
        [d["playbook_id"] for d in original_playbooks]
        == [d["playbook_id"] for d in revised_playbooks]
    )

    source_changes = changed_ids(
        original_source,
        revised_source,
        "knowledge_id",
    )

    playbook_changes = changed_ids(
        original_playbooks,
        revised_playbooks,
        "playbook_id",
    )

    checks["Expected source revisions"] = (
        source_changes == set(SOURCE_REVISIONS)
    )

    checks["Expected playbook revisions"] = (
        playbook_changes == set(PLAYBOOK_REVISIONS)
    )

    protected_source_fields = [
        "knowledge_id",
        "source_id",
        "knowledge_type",
        "topic",
        "source_url",
        "publication_date",
        "article_number",
        "keywords",
    ]

    checks["Source provenance preserved"] = all(
        old[field] == new[field]
        for old, new in zip(
            original_source, revised_source
        )
        for field in protected_source_fields
    )

    checks["Playbook topics and keywords preserved"] = all(
        old.get(field) == new.get(field)
        for old, new in zip(
            original_playbooks, revised_playbooks
        )
        for field in [
            "playbook_id",
            "knowledge_type",
            "topic",
            "keywords",
        ]
    )

    all_documents = (
        revised_source + revised_playbooks
    )

    checks["Non-empty document content"] = all(
        isinstance(d["content"], str)
        and bool(d["content"].strip())
        for d in all_documents
    )

    checks["Unique limitations"] = all(
        d["limitations"]
        == unique_strings(d["limitations"])
        for d in all_documents
    )

    checks["Source applicability present"] = all(
        bool(d["applicability"].strip())
        for d in revised_source
    )

    checks["Playbook content synchronized"] = all(
        d["content"] == " ".join(
            [d["trigger"]] + d["investigation_steps"]
        )
        for d in revised_playbooks
    )

    checks["Playbook steps present"] = all(
        len(d["investigation_steps"]) == 3
        and all(step.strip() for step in d["investigation_steps"])
        for d in revised_playbooks
    )

    checks["Unique relevant fields"] = all(
        len(d["relevant_fields"])
        == len(set(d["relevant_fields"]))
        for d in revised_playbooks
    )

    checks["Source revision idempotence"] = (
        revise_source_units(revised_source)
        == revised_source
    )

    checks["Playbook revision idempotence"] = (
        revise_playbooks(revised_playbooks)
        == revised_playbooks
    )

    for name, passed in checks.items():
        status = "PASS" if passed else "FAIL"
        print(f"{name:<48} {status}")

    require(
        all(checks.values()),
        "Semantic revision validation failed.",
    )

    return checks


def update_registry(
    registry,
    revised_source,
    revised_playbooks,
    applied,
):
    updated = deepcopy(registry)

    documents = {
        d["knowledge_id"]: d
        for d in revised_source
    }

    documents.update({
        d["playbook_id"]: d
        for d in revised_playbooks
    })

    revision_ids = (
        set(SOURCE_REVISIONS)
        | set(PLAYBOOK_REVISIONS)
    )

    for record in updated["documents"]:
        document_id = record["document_id"]

        record["title"] = documents[document_id]["title"]

        if document_id in revision_ids:
            record["audit_status"] = "NEEDS_REVISION"
            record["required_action"] = "revise"
            record["revision_applied"] = applied

            if document_id in SOURCE_REVISIONS:
                patch = SOURCE_REVISIONS[document_id]

                record["finding"] = (
                    "Clarify source scope, applicability "
                    "and evidence limitations."
                )

                record["revision_details"] = deepcopy(
                    patch
                )

            else:
                record["revision_details"] = deepcopy(
                    PLAYBOOK_REVISIONS[document_id]
                )

        elif (
            record["audit_status"]
            == "PENDING_CONFIRMATION"
        ):
            record["audit_status"] = "PASS"
            record["finding"] = (
                "No mandatory content revision selected "
                "in the current reassessment."
            )
            record["required_action"] = "preserve"
            record["revision_applied"] = False

    counts = Counter(
        record["audit_status"]
        for record in updated["documents"]
    )

    updated["summary"] = {
        "total": len(updated["documents"]),
        "pass": counts["PASS"],
        "needs_revision": counts["NEEDS_REVISION"],
        "pending_confirmation": (
            counts["PENDING_CONFIRMATION"]
        ),
        "revisions_applied": (
            len(revision_ids) if applied else 0
        ),
    }

    updated["assessment_basis"] = (
        "Previously confirmed findings and current "
        "reassessment; not an exact reconstruction "
        "of missing historical findings."
    )

    updated["audit_complete"] = False

    updated["revision_status"] = (
        "APPLIED_PENDING_REVIEW"
        if applied
        else "PREVIEW"
    )

    updated["updated_at"] = datetime.now(
        timezone.utc
    ).isoformat()

    require(
        counts["PASS"] == 25
        and counts["NEEDS_REVISION"] == 19,
        "Unexpected audit status counts.",
    )

    return updated


def main():
    parser = argparse.ArgumentParser(
        description="Revise investigation knowledge."
    )

    parser.add_argument(
        "--apply",
        action="store_true",
        help="Apply validated revisions to knowledge files.",
    )

    args = parser.parse_args()
    start = perf_counter()

    print("=" * 75)
    print("SEMANTIC KNOWLEDGE REVISION")
    print("=" * 75)

    registry = load_json(AUDIT_PATH)

    verify_baseline(registry)

    print("Baseline integrity: PASS")

    source_path = locate_file(
        "knowledge_units.json"
    )

    playbooks_path = locate_file(
        "investigation_playbooks.json"
    )

    original_source = load_json(source_path)
    original_playbooks = load_json(playbooks_path)

    revised_source = revise_source_units(
        original_source
    )

    revised_playbooks = revise_playbooks(
        original_playbooks
    )

    print("\nREVISION VALIDATION")
    print("-" * 75)

    checks = validate_revision(
        original_source,
        revised_source,
        original_playbooks,
        revised_playbooks,
    )

    updated_registry = update_registry(
        registry,
        revised_source,
        revised_playbooks,
        applied=args.apply,
    )

    print("\nDOCUMENT CHANGES")
    print("-" * 75)

    for document_id in sorted(SOURCE_REVISIONS):
        print(f"{document_id:<12} SOURCE REVISION")

    for document_id in sorted(PLAYBOOK_REVISIONS):
        print(f"{document_id:<12} PLAYBOOK REVISION")

    if args.apply:
        require(
            not BACKUP_DIR.exists(),
            "Backup already exists. Refusing overwrite.",
        )

        BACKUP_DIR.mkdir(parents=True)

        paths = [
            source_path,
            playbooks_path,
            AUDIT_PATH,
        ]

        backups = {}

        for path in paths:
            backup = BACKUP_DIR / path.name

            shutil.copy2(path, backup)

            require(
                file_hash(path) == file_hash(backup),
                f"Backup verification failed: {path.name}",
            )

            backups[path] = backup

        try:
            save_json(source_path, revised_source)
            save_json(playbooks_path, revised_playbooks)

            updated_registry["revised_file_hashes"] = {
                path.relative_to(ROOT).as_posix():
                file_hash(path)
                for path in [
                    source_path,
                    playbooks_path,
                ]
            }

            save_json(AUDIT_PATH, updated_registry)

            require(
                load_json(source_path) == revised_source,
                "Saved source verification failed.",
            )

            require(
                load_json(playbooks_path) == revised_playbooks,
                "Saved playbook verification failed.",
            )

        except Exception:
            for path, backup in backups.items():
                shutil.copy2(backup, path)

            raise

    else:
        verify_baseline(registry)

    print("\n" + "=" * 75)
    print("REVISION SUMMARY")
    print("=" * 75)

    print("Total documents: 44")
    print("Source documents: 32")
    print("Playbooks: 12")
    print("Source revisions: 11")
    print("Playbook revisions: 8")
    print("Unchanged documents: 25")

    print(
        f"Validation: "
        f"{sum(checks.values())}/{len(checks)} PASS"
    )

    print(
        f"Mode: {'APPLY' if args.apply else 'PREVIEW'}"
    )

    print(
        f"Revisions applied: {19 if args.apply else 0}"
    )

    print(
        f"Knowledge files modified: "
        f"{'Yes' if args.apply else 'No'}"
    )

    print("Model modified: No")
    print("FAISS index modified: No")
    print("Evaluation dataset modified: No")

    print(
        f"Elapsed time: "
        f"{perf_counter() - start:.4f} seconds"
    )

    if args.apply:
        print(f"Backup: {BACKUP_DIR}")
        print("Status: APPLIED_PENDING_REVIEW")
    else:
        print("Status: PREVIEW COMPLETE")


if __name__ == "__main__":
    main()
