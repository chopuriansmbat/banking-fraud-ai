
import hashlib
import json
import time
from pathlib import Path
from collections import Counter


ROOT = Path(__file__).resolve().parents[2]

KNOWLEDGE_PATH = (
    ROOT / "knowledge_base" / "processed"
    / "knowledge_documents.json"
)

EXPECTED_HASH = (
    "E7E69AA6567B77A00866BB519ADED38EE0CEDE393DC720ADFBEA1ECD10D81217"
)


def heading(title):
    print(f"\n{title}")
    print("=" * 70)


def sha256(path):
    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest().upper()


def main():
    start = time.perf_counter()

    heading("KNOWLEDGE CONTENT REVIEW")

    if not KNOWLEDGE_PATH.is_file():
        raise FileNotFoundError(KNOWLEDGE_PATH)

    hash_before = sha256(KNOWLEDGE_PATH)

    if hash_before != EXPECTED_HASH:
        raise RuntimeError(
            "Knowledge base hash mismatch."
        )

    print("[PASS] Semantic knowledge base integrity verified")

    with KNOWLEDGE_PATH.open(
        "r", encoding="utf-8-sig"
    ) as file:
        documents = json.load(file)

    print(f"Root type: {type(documents).__name__}")

    if not isinstance(documents, list):
        raise TypeError(
            "Knowledge base root must be a list."
        )

    print(f"Document count: {len(documents)}")

    if len(documents) != 44:
        raise RuntimeError(
            f"Unexpected document count: {len(documents)}"
        )

    print("[PASS] Expected document count verified")

    document_ids = [
        doc["document_id"] for doc in documents
    ]

    expected_ids = (
        {f"KN-{i:03d}" for i in range(1, 33)}
        | {f"PB-{i:03d}" for i in range(1, 13)}
    )

    if (
        len(set(document_ids)) != 44
        or set(document_ids) != expected_ids
    ):
        raise RuntimeError(
            "Invalid or duplicate document IDs."
        )

    print("[PASS] All 44 document IDs verified")

    type_counts = Counter(
        doc["knowledge_type"]
        for doc in documents
    )

    if dict(type_counts) != {
        "source_based": 32,
        "project_derived": 12,
    }:
        raise RuntimeError(
            f"Unexpected document types: {type_counts}"
        )

    print("[PASS] Document type distribution verified")

    for document in sorted(
        documents,
        key=lambda doc: doc["document_id"]
    ):

        heading(
            f"DOCUMENT: {document['document_id']}"
        )

        print(f"Type: {document['knowledge_type']}")
        print(f"Topic: {document['topic']}")
        print(f"Title: {document['title']}")

        print("\nCONTENT:")
        print(document["content"])

        if document["knowledge_type"] == "source_based":

            print("\nSOURCE:")
            print(
                f"Source ID: "
                f"{document.get('source_id')}"
            )
            print(
                f"Pages: "
                f"{document.get('source_pages')}"
            )
            print(
                f"Article: "
                f"{document.get('article_number')}"
            )
            print(
                f"Applicability: "
                f"{document.get('applicability')}"
            )

        elif document["knowledge_type"] == "project_derived":

            print("\nTRIGGER:")
            print(document["trigger"])

            print("\nINVESTIGATION STEPS:")

            for step in document["investigation_steps"]:
                print(f"- {step}")

            print("\nRELEVANT FIELDS:")

            print(
                ", ".join(
                    document["relevant_fields"]
                )
            )

        print("\nKEYWORDS:")

        print(
            ", ".join(
                document.get("keywords", [])
            )
        )

        print("\nLIMITATIONS:")

        for limitation in document.get(
            "limitations", []
        ):
            print(f"- {limitation}")

    hash_after = sha256(KNOWLEDGE_PATH)

    if hash_before != hash_after:
        raise RuntimeError(
            "Knowledge base changed during inspection."
        )

    elapsed = time.perf_counter() - start

    heading("FINAL CONTENT REVIEW STATUS")

    print(f"Total documents: {len(documents)}")
    print(
        f"Source documents: "
        f"{type_counts['source_based']}"
    )
    print(
        f"Project playbooks: "
        f"{type_counts['project_derived']}"
    )
    print(
        f"Unique document IDs: "
        f"{len(set(document_ids))}"
    )

    print("Knowledge integrity: PASS")
    print("Knowledge base modified: No")
    print("Evaluation dataset modified: No")
    print("Model modified: No")
    print("Index modified: No")
    print(f"Execution time: {elapsed:.4f} s")

    print(
        "\n[PASS] Knowledge content inspection "
        "completed successfully."
    )


if __name__ == "__main__":
    main()
