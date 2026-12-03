
import json
from pathlib import Path
from collections import Counter
from datetime import datetime, timezone
from hashlib import sha256


ROOT = Path(__file__).resolve().parents[2]
KB_DIR = ROOT / "knowledge_base"
AUDIT_DIR = KB_DIR / "audit"

OUTPUT_PATH = AUDIT_DIR / "semantic_audit.json"

BASELINE_TAG = "retrieval-cleaned-v1"


REVISION_FINDINGS = {
    "KN-026": (
        "Clarify merchant evidence of cardholder "
        "participation, eligible dispute scope, "
        "required records and evidence limitations."
    ),
    "KN-030": (
        "Distinguish account takeover involving "
        "account control from payment instrument "
        "misuse without account control."
    ),
    "KN-032": (
        "Distinguish compromised login credentials "
        "from impersonation and expand source "
        "coverage to pages 2 and 3."
    ),
    "PB-001": (
        "Require sufficient historical observations "
        "and valid spending reference statistics."
    ),
    "PB-002": (
        "Require a flagged low-value payment or "
        "independent corroborating evidence. "
        "Distinguish project thresholds from "
        "regulatory exemptions."
    ),
    "PB-005": (
        "Clarify that geographic distance represents "
        "recorded reference coordinates rather "
        "than actual cardholder travel."
    ),
    "PB-007": (
        "Distinguish unseen merchants, infrequent "
        "merchants and insufficient history."
    ),
    "PB-008": (
        "Distinguish missing values, genuine zeros "
        "and insufficient historical observations."
    ),
    "PB-009": (
        "Distinguish competing SHAP contributions "
        "from independently verified conflicting "
        "evidence."
    ),
    "PB-010": (
        "Treat retrieved historical transactions "
        "as candidate neighbors rather than proof. "
        "Clarify distance, temporal and label "
        "availability limitations."
    ),
    "PB-012": (
        "Require mandatory privacy controls "
        "independently of retrieval results."
    ),
}


CONFIRMED_PASS = {
    "KN-023",
    "KN-024",
    "KN-025",
    "KN-027",
    "KN-028",
    "KN-029",
    "KN-031",
    "PB-003",
    "PB-004",
    "PB-006",
    "PB-011",
}


def locate_file(filename):
    matches = list(KB_DIR.rglob(filename))

    if len(matches) != 1:
        raise RuntimeError(
            f"Expected one {filename}, "
            f"found {len(matches)}"
        )

    return matches[0]


def load_json(path):
    with path.open("r", encoding="utf-8-sig") as file:
        return json.load(file)


def file_hash(path):
    return sha256(path.read_bytes()).hexdigest()


def build_record(document, id_field, path):
    document_id = document[id_field]

    if document_id in REVISION_FINDINGS:
        status = "NEEDS_REVISION"
        finding = REVISION_FINDINGS[document_id]
        action = "revise"

    elif document_id in CONFIRMED_PASS:
        status = "PASS"
        finding = "No mandatory revision identified."
        action = "preserve"

    else:
        status = "PENDING_CONFIRMATION"
        finding = "Exact prior audit finding unavailable."
        action = "recover_audit_finding"

    return {
        "document_id": document_id,
        "knowledge_type": document["knowledge_type"],
        "source_id": document.get("source_id"),
        "title": document["title"],
        "topic": document["topic"],
        "file": path.relative_to(ROOT).as_posix(),
        "audit_status": status,
        "finding": finding,
        "required_action": action,
        "revision_applied": False,
    }


def main():
    print("=" * 75)
    print("SEMANTIC AUDIT REGISTRY")
    print("=" * 75)

    knowledge_path = locate_file(
        "knowledge_units.json"
    )

    playbooks_path = locate_file(
        "investigation_playbooks.json"
    )

    knowledge = load_json(knowledge_path)
    playbooks = load_json(playbooks_path)

    input_hashes = {
        knowledge_path: file_hash(knowledge_path),
        playbooks_path: file_hash(playbooks_path),
    }

    records = []

    for document in knowledge:
        records.append(
            build_record(
                document,
                "knowledge_id",
                knowledge_path,
            )
        )

    for document in playbooks:
        records.append(
            build_record(
                document,
                "playbook_id",
                playbooks_path,
            )
        )

    document_ids = [
        record["document_id"]
        for record in records
    ]

    counts = Counter(
        record["audit_status"]
        for record in records
    )

    checks = {
        "Source knowledge count": len(knowledge) == 32,
        "Playbook count": len(playbooks) == 12,
        "Total document count": len(records) == 44,
        "Unique document IDs": (
            len(set(document_ids)) == len(records)
        ),
        "Known revision IDs exist": (
            set(REVISION_FINDINGS).issubset(document_ids)
        ),
        "Known PASS IDs exist": (
            CONFIRMED_PASS.issubset(document_ids)
        ),
        "No conflicting statuses": (
            not CONFIRMED_PASS.intersection(
                REVISION_FINDINGS
            )
        ),
        "Confirmed revisions": (
            counts["NEEDS_REVISION"] == 11
        ),
        "Confirmed PASS records": (
            counts["PASS"] == 11
        ),
        "Pending confirmations": (
            counts["PENDING_CONFIRMATION"] == 22
        ),
        "Original files unchanged": all(
            file_hash(path) == digest
            for path, digest in input_hashes.items()
        ),
    }

    for name, passed in checks.items():
        status = "PASS" if passed else "FAIL"
        print(f"{name:<45} {status}")

    if not all(checks.values()):
        raise RuntimeError(
            "Audit registry validation failed."
        )

    registry = {
        "schema_version": "1.0",
        "created_at": datetime.now(
            timezone.utc
        ).isoformat(),
        "baseline_checkpoint": BASELINE_TAG,
        "audit_complete": False,
        "reported_previous_audit": {
            "total": 44,
            "pass": 25,
            "needs_revision": 19,
            "fail": 0,
        },
        "summary": {
            "total": len(records),
            "pass": counts["PASS"],
            "needs_revision": counts["NEEDS_REVISION"],
            "pending_confirmation": (
                counts["PENDING_CONFIRMATION"]
            ),
            "revisions_applied": 0,
        },
        "input_files": {
            path.relative_to(ROOT).as_posix(): digest
            for path, digest in input_hashes.items()
        },
        "documents": records,
    }

    AUDIT_DIR.mkdir(parents=True, exist_ok=True)

    if OUTPUT_PATH.exists():
        raise FileExistsError(
            f"Registry already exists: {OUTPUT_PATH}. "
            "Existing audit will not be overwritten."
        )

    temporary_path = OUTPUT_PATH.with_suffix(".tmp")

    temporary_path.write_text(
        json.dumps(
            registry,
            indent=4,
            ensure_ascii=False,
            allow_nan=False,
        ),
        encoding="utf-8",
    )

    restored = load_json(temporary_path)

    if restored != registry:
        temporary_path.unlink(missing_ok=True)
        raise RuntimeError(
            "JSON round-trip validation failed."
        )

    temporary_path.replace(OUTPUT_PATH)

    print("\nDOCUMENT STATUS")
    print("-" * 75)

    for record in records:
        print(
            f"{record['document_id']:<10}"
            f"{record['audit_status']:<25}"
            f"{record['title']}"
        )

    print("\n" + "=" * 75)
    print("AUDIT SUMMARY")
    print("=" * 75)

    print(f"Total documents: {len(records)}")
    print(f"Confirmed PASS: {counts['PASS']}")
    print(
        f"Confirmed revisions: "
        f"{counts['NEEDS_REVISION']}"
    )
    print(
        f"Pending confirmation: "
        f"{counts['PENDING_CONFIRMATION']}"
    )
    print(
        f"Validation: "
        f"{sum(checks.values())}/{len(checks)} PASS"
    )
    print("Knowledge files modified: No")
    print("Model modified: No")
    print("Index modified: No")
    print("Revisions applied: 0")
    print(f"Registry: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
