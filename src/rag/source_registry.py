import json
from pathlib import Path
from hashlib import sha256
from datetime import datetime, timezone

import pandas as pd
from pypdf import PdfReader
from bs4 import BeautifulSoup


ROOT = Path(__file__).resolve().parents[2]

KB_DIR = ROOT / "knowledge_base"
SOURCE_DIR = KB_DIR / "sources"
RESULTS_DIR = ROOT / "results" / "rag"

REGISTRY_PATH = KB_DIR / "source_registry.json"


SOURCES = [
    {
        "source_id": "KB-001",
        "organization": "Visa",
        "title": "Visa Dispute Management Guide for Merchants",
        "publication_date": "2026-10",
        "filename": "visa_dispute_guidelines_2024.pdf",
        "document_type": "pdf",
        "knowledge_type": "industry_guidance",
        "source_url": (
            "https://by.visa.com/dam/VCOM/global/"
            "support-legal/documents/"
            "merchants-dispute-management-guidelines.pdf"
        ),
        "expected_sha256": (
            "bb3acc67569fa5f5320a0181fb131366beefe"
            "6100430e9944e1fbb57fae8d39b"
        ),
        "expected_pages": 112,
        "candidate_ranges": [
            [12, 16],
            [18, 19],
            [22, 36],
            [102, 104],
            [105, 106],
            [110, 111],
        ],
        "topics": [
            "fraud disputes",
            "cardholder authentication",
            "card-not-present fraud",
            "historical transaction evidence",
            "fraud prevention",
            "dispute monitoring",
        ],
        "scope": "Visa-specific merchant guidance",
        "usage_mode": "original_summary_only",
        "redistribution_allowed": False,
    },
    {
        "source_id": "KB-002",
        "organization": "EBA and ECB",
        "title": "2025 Report on Payment Fraud",
        "publication_date": "2025-12",
        "filename": "eba_ecb_payment_fraud_2025.pdf",
        "document_type": "pdf",
        "knowledge_type": "research_report",
        "source_url": (
            "https://www.eba.europa.eu/sites/default/"
            "files/2025-12/"
            "1709846a-84d9-47cf-86a0-b155efb34d66/"
            "EBA%20and%20ECB%20Report%20on%20Payment%20Fraud.pdf"
        ),
        "expected_sha256": (
            "c381792ccd350abeb4ed7cbd6d41daae0c0a7"
            "d79d8659e1a29a326b8817bb747"
        ),
        "expected_pages": 49,
        "candidate_ranges": [
            [6, 7],
            [10, 16],
            [17, 22],
            [23, 33],
            [41, 43],
        ],
        "topics": [
            "payment fraud statistics",
            "fraud types",
            "strong customer authentication",
            "geographical fraud patterns",
            "transaction values",
        ],
        "scope": "European payment fraud research",
        "usage_mode": "original_summary_only",
        "redistribution_allowed": None,
    },
    {
        "source_id": "KB-003",
        "organization": "PCI Security Standards Council",
        "title": (
            "Are merchants allowed to request "
            "card-verification codes/values from cardholders?"
        ),
        "publication_date": "2025-06",
        "filename": "pci_faq_1319.html",
        "document_type": "html",
        "knowledge_type": "security_guidance",
        "source_url": (
            "https://www.pcisecuritystandards.org/faqs/1319/"
        ),
        "expected_sha256": (
            "0a3b6d6f9b5f5ef548ae892754ea473026119"
            "1fbe3394f393030594f781ec117"
        ),
        "expected_pages": None,
        "candidate_ranges": [],
        "article_number": "1319",
        "topics": [
            "sensitive authentication data",
            "card verification codes",
            "data protection",
            "card-not-present transactions",
        ],
        "scope": "PCI DSS merchant security guidance",
        "usage_mode": "original_summary_only",
        "redistribution_allowed": None,
    },
    {
        "source_id": "KB-004",
        "organization": "European Banking Authority",
        "title": "Risk Assessment Report - June 2025",
        "publication_date": "2025-06",
        "filename": "eba_risk_assessment_2025.pdf",
        "document_type": "pdf",
        "knowledge_type": "risk_assessment",
        "source_url": (
            "https://eba.europa.eu/sites/default/files/"
            "2025-06/"
            "93431cb8-4877-4325-82f9-0a41ba71e45a/"
            "Risk%20Assessment%20Report%20Spring%202025.pdf"
        ),
        "expected_sha256": (
            "4d0be0f10b8eb1449f5fd1882cdd5ef44a789"
            "dcb9196396efcd2c4a47d4cc86d"
        ),
        "expected_pages": 86,
        "candidate_ranges": [
            [66, 71],
        ],
        "topics": [
            "operational risk",
            "financial crime",
            "digitalisation",
            "ICT risk",
        ],
        "scope": "EU and EEA banking sector",
        "usage_mode": "original_summary_only",
        "redistribution_allowed": None,
    },
    {
        "source_id": "KB-005",
        "organization": "Mastercard",
        "title": "Chargeback Guide Merchant Edition",
        "publication_date": "2025-05-13",
        "filename": "chargeback-guide.pdf",
        "document_type": "pdf",
        "knowledge_type": "industry_guidance",
        "source_url": (
            "https://www.mastercard.com/content/dam/"
            "public/mastercardcom/na/global-site/"
            "documents/chargeback-guide.pdf"
        ),
        "expected_sha256": (
            "6526537019edd3cf0878ed7ac551d4849e4bd"
            "84b5dc6dc9b1804e52abb490fde"
        ),
        "expected_pages": 1153,
        "candidate_ranges": [
            [410, 417],
            [425, 433],
            [522, 529],
            [754, 757],
        ],
        "topics": [
            "fraud-related chargebacks",
            "compelling evidence",
            "account takeover",
            "e-commerce fraud",
            "chip liability shift",
        ],
        "scope": "Mastercard-specific merchant guidance",
        "usage_mode": "original_summary_only",
        "redistribution_allowed": None,
    },
    {
        "source_id": "KB-006",
        "organization": "Federal Reserve Banks",
        "title": "FraudClassifier Model and Definitions",
        "publication_date": None,
        "filename": "fed_fraudclassifier.pdf",
        "document_type": "pdf",
        "knowledge_type": "fraud_taxonomy",
        "source_url": (
            "https://fedpaymentsimprovement.org/"
            "wp-content/uploads/"
            "fraudclassifier-model-and-definitions.pdf"
        ),
        "expected_sha256": (
            "73907ac5afbcbcf1a92407afcf00d8c5797e26"
            "d0056e4688838695ab66873b56"
        ),
        "expected_pages": 3,
        "candidate_ranges": [
            [2, 3],
        ],
        "topics": [
            "fraud classification",
            "unauthorized payments",
            "account takeover",
            "compromised credentials",
            "payment instrument misuse",
        ],
        "scope": "Voluntary payment fraud taxonomy",
        "usage_mode": "original_summary_only",
        "redistribution_allowed": None,
    },
]


def expand_page_ranges(ranges):

    pages = set()

    for start, end in ranges:

        if start < 1 or end < start:
            raise ValueError(
                f"Invalid page range: {start}-{end}"
            )

        pages.update(
            range(start, end + 1)
        )

    return sorted(pages)


def verify_source(source):

    path = SOURCE_DIR / source["filename"]

    if not path.is_file():
        raise FileNotFoundError(path)

    file_hash = sha256(
        path.read_bytes()
    ).hexdigest()

    if file_hash != source["expected_sha256"]:
        raise ValueError(
            f"Source hash mismatch: {path.name}"
        )

    selected_pages = expand_page_ranges(
        source["candidate_ranges"]
    )

    metadata = {}

    if source["document_type"] == "pdf":

        reader = PdfReader(path)

        page_count = len(reader.pages)

        if page_count != source["expected_pages"]:
            raise ValueError(
                f"Page count mismatch: {path.name}"
            )

        if not selected_pages:
            raise ValueError(
                f"No candidate pages: {path.name}"
            )

        if max(selected_pages) > page_count:
            raise ValueError(
                f"Page out of range: {path.name}"
            )

        pdf_metadata = reader.metadata or {}

        metadata = {
            "pdf_title": str(
                pdf_metadata.get("/Title", "")
            ),
            "pdf_author": str(
                pdf_metadata.get("/Author", "")
            ),
            "pdf_creation_date": str(
                pdf_metadata.get("/CreationDate", "")
            ),
        }

    elif source["document_type"] == "html":

        page_count = None

        soup = BeautifulSoup(
            path.read_bytes(),
            "html.parser",
        )

        text = " ".join(
            soup.stripped_strings
        )

        text = " ".join(text.split())

        required_markers = [
            "Are merchants allowed to request",
            "Article Number: 1319",
            "3.3.1.2",
        ]

        for marker in required_markers:

            if marker.lower() not in text.lower():
                raise ValueError(
                    f"Missing HTML marker: {marker}"
                )

    else:
        raise ValueError(
            "Unsupported document type"
        )

    record = dict(source)

    record.update({
        "sha256": file_hash,
        "file_size_bytes": path.stat().st_size,
        "page_count": page_count,
        "candidate_pages": selected_pages,
        "candidate_page_count": len(selected_pages),
        "page_numbering": "one_based_pdf_page",
        "file_integrity_verified": True,
        "content_review_status": "pending",
        "metadata": metadata,
    })

    return record


def main():

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("=" * 65)
    print("KNOWLEDGE SOURCE REGISTRY")
    print("=" * 65)

    records = []

    source_ids = [
        source["source_id"]
        for source in SOURCES
    ]

    filenames = [
        source["filename"]
        for source in SOURCES
    ]

    assert len(source_ids) == len(set(source_ids))
    assert len(filenames) == len(set(filenames))

    for source in SOURCES:

        record = verify_source(source)

        records.append(record)

        print(
            f"\n{record['source_id']} | "
            f"{record['organization']}"
        )

        print(f"File: {record['filename']}")
        print(
            f"Publication: "
            f"{record['publication_date']}"
        )
        print(
            f"Candidate pages: "
            f"{record['candidate_page_count']}"
        )

        print("[PASS] File integrity")
        print("[PASS] Source structure")

    total_pages = sum(
        record["page_count"] or 0
        for record in records
    )

    total_candidates = sum(
        record["candidate_page_count"]
        for record in records
    )

    registry = {
        "schema_version": "1.0",
        "created_at_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "source_count": len(records),
        "total_pdf_pages": total_pages,
        "candidate_pdf_pages": total_candidates,
        "purpose": (
            "Educational fraud investigation assistant"
        ),
        "limitations": [
            "Sources have different jurisdictions and scopes.",
            "Candidate pages require content review.",
            "Source guidance is not internal bank policy.",
            "Historical transactions are synthetic.",
            "Knowledge sources may postdate transactions.",
            "Raw document redistribution is not assumed.",
        ],
        "sources": records,
    }

    assert len(records) == 6
    assert total_pages == 1403
    assert total_candidates == 95

    REGISTRY_PATH.write_text(
        json.dumps(
            registry,
            indent=4,
            ensure_ascii=False,
            allow_nan=False,
        ),
        encoding="utf-8",
    )

    loaded = json.loads(
        REGISTRY_PATH.read_text(
            encoding="utf-8"
        )
    )

    assert loaded == registry

    summary = pd.DataFrame([
        {
            "Source_ID": record["source_id"],
            "Organization": record["organization"],
            "Filename": record["filename"],
            "Publication_Date": record["publication_date"],
            "Total_Pages": record["page_count"],
            "Candidate_Pages": record["candidate_page_count"],
            "Integrity_Verified": record[
                "file_integrity_verified"
            ],
            "Content_Review": record[
                "content_review_status"
            ],
        }
        for record in records
    ])

    summary_path = (
        RESULTS_DIR /
        "knowledge_source_summary.csv"
    )

    summary.to_csv(
        summary_path,
        index=False,
    )

    print("\n" + "=" * 65)
    print("SOURCE REGISTRY SUMMARY")
    print("=" * 65)

    print(summary.to_string(index=False))

    print(f"\nRegistered sources: {len(records)}")
    print(f"Total PDF pages: {total_pages}")
    print(f"Candidate PDF pages: {total_candidates}")

    reduction = (
        1 - total_candidates / total_pages
    ) * 100

    print(f"Page reduction: {reduction:.2f}%")

    print(f"\nRegistry: {REGISTRY_PATH}")
    print(f"Summary: {summary_path}")

    print("[PASS] Registry JSON round trip")
    print("[PASS] Source registry completed")


if __name__ == "__main__":
    main()