
import json

from pathlib import Path
from collections import Counter
from time import perf_counter


ROOT = Path(__file__).resolve().parents[2]
KB_DIR = ROOT / "knowledge_base"


def load_json(path):
    return json.loads(
        path.read_text(encoding="utf-8-sig")
    )


def main():

    start = perf_counter()

    paths = [
        KB_DIR / "processed" / "knowledge_units.json",
        KB_DIR / "playbooks" / "investigation_playbooks.json",
        KB_DIR / "processed" / "knowledge_documents.json",
    ]

    print("=" * 70)
    print("KNOWLEDGE BASE QUALITY AUDIT")
    print("=" * 70)

    for path in paths:

        documents = load_json(path)

        affected = 0
        total_duplicates = 0
        total_limitations = 0
        total_characters = 0

        print("\n" + "-" * 70)
        print(f"FILE: {path.name}")
        print("-" * 70)

        for document in documents:

            document_id = (
                document.get("document_id")
                or document.get("knowledge_id")
                or document.get("playbook_id")
            )

            limitations = document.get(
                "limitations", []
            )

            normalized = [
                " ".join(text.lower().split())
                for text in limitations
            ]

            counts = Counter(normalized)

            duplicates = sum(
                count - 1
                for count in counts.values()
                if count > 1
            )

            total_limitations += len(limitations)
            total_duplicates += duplicates

            total_characters += len(
                document.get("retrieval_text", "")
            )

            if duplicates:

                affected += 1

                print(
                    f"{document_id:<10} | "
                    f"Limitations: {len(limitations):>3} | "
                    f"Unique: {len(counts):>3} | "
                    f"Duplicates: {duplicates:>3}"
                )

        print("\nAUDIT SUMMARY")

        print(f"Documents: {len(documents)}")
        print(f"Affected documents: {affected}")
        print(f"Total limitations: {total_limitations}")
        print(f"Duplicate limitations: {total_duplicates}")

        print(
            f"Unique limitation entries: "
            f"{total_limitations - total_duplicates}"
        )

        if total_limitations:

            print(
                f"Duplicate rate: "
                f"{total_duplicates / total_limitations * 100:.2f}%"
            )

        if total_characters:

            print(
                f"Retrieval text characters: "
                f"{total_characters:,}"
            )

        status = (
            "PASS" if total_duplicates == 0
            else "WARNING"
        )

        print(f"Quality status: {status}")

    print("\n" + "=" * 70)
    print("AUDIT COMPLETED")
    print("=" * 70)

    print("Source files modified: No")
    print("Knowledge index modified: No")
    print("ML model modified: No")

    print(
        f"Execution time: "
        f"{perf_counter() - start:.4f}s"
    )


if __name__ == "__main__":
    main()
