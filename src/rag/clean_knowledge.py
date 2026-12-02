
import json
import copy

from pathlib import Path
from time import perf_counter
from collections import Counter


ROOT = Path(__file__).resolve().parents[2]

KB_DIR = ROOT / "knowledge_base"

KNOWLEDGE_PATH = (
    KB_DIR / "processed" / "knowledge_units.json"
)

PLAYBOOK_PATH = (
    KB_DIR / "playbooks" / "investigation_playbooks.json"
)


def load_json(path):

    return json.loads(
        path.read_text(encoding="utf-8-sig")
    )


def normalize_text(text):

    return " ".join(text.lower().split())


def unique_texts(values):

    seen = set()
    result = []

    for value in values:

        if not isinstance(value, str) or not value.strip():
            raise ValueError("Invalid limitation text")

        normalized = normalize_text(value)

        if normalized not in seen:

            seen.add(normalized)
            result.append(value)

    return result


def count_duplicates(documents):

    return sum(
        len(item["limitations"])
        - len(unique_texts(item["limitations"]))
        for item in documents
    )


def count_limitations(documents):

    return sum(
        len(item["limitations"])
        for item in documents
    )


def main():

    start = perf_counter()

    original = load_json(KNOWLEDGE_PATH)
    playbooks = load_json(PLAYBOOK_PATH)

    cleaned = copy.deepcopy(original)

    original_ids = [
        item["knowledge_id"]
        for item in original
    ]

    before_count = count_limitations(original)
    before_duplicates = count_duplicates(original)

    affected = 0
    removed = 0

    print("=" * 70)
    print("KNOWLEDGE BASE CLEANING")
    print("=" * 70)

    print("\nDOCUMENT CLEANING")

    for document in cleaned:

        old_limitations = document["limitations"]

        new_limitations = unique_texts(
            old_limitations
        )

        difference = (
            len(old_limitations)
            - len(new_limitations)
        )

        if difference:

            affected += 1
            removed += difference

            print(
                f"{document['knowledge_id']:<10} | "
                f"Before: {len(old_limitations):>3} | "
                f"After: {len(new_limitations):>3} | "
                f"Removed: {difference:>3}"
            )

        document["limitations"] = new_limitations

    after_count = count_limitations(cleaned)
    after_duplicates = count_duplicates(cleaned)

    cleaned_ids = [
        item["knowledge_id"]
        for item in cleaned
    ]

    unchanged_fields = all(
        {
            key: value
            for key, value in old.items()
            if key != "limitations"
        }
        ==
        {
            key: value
            for key, value in new.items()
            if key != "limitations"
        }
        for old, new in zip(original, cleaned)
    )

    limitations_preserved = all(
        {
            normalize_text(value)
            for value in old["limitations"]
        }
        ==
        {
            normalize_text(value)
            for value in new["limitations"]
        }
        for old, new in zip(original, cleaned)
    )

    checks = {
        "Expected knowledge count":
            len(cleaned) == len(original) == 32,

        "Expected playbook count":
            len(playbooks) == 12,

        "Document IDs preserved":
            original_ids == cleaned_ids,

        "Unique document IDs":
            len(set(cleaned_ids)) == len(cleaned_ids),

        "Non-limitation fields unchanged":
            unchanged_fields,

        "Unique limitations preserved":
            limitations_preserved,

        "No empty limitations":
            all(item["limitations"] for item in cleaned),

        "No duplicate limitations":
            after_duplicates == 0,

        "Removal count consistent":
            removed == before_duplicates,

        "Limitation count consistent":
            before_count - removed == after_count,

        "Source distribution preserved":
            Counter(item["source_id"] for item in original)
            ==
            Counter(item["source_id"] for item in cleaned),

        "Playbooks contain no duplicates":
            count_duplicates(playbooks) == 0,

        "Cleaning is idempotent":
            all(
                unique_texts(item["limitations"])
                == item["limitations"]
                for item in cleaned
            ),

        "Strict JSON round-trip":
            json.loads(
                json.dumps(cleaned, allow_nan=False)
            ) == cleaned,
    }

    print("\n" + "=" * 70)
    print("CLEANING VERIFICATION")
    print("=" * 70)

    for name, passed in checks.items():

        status = "PASS" if passed else "FAIL"

        print(f"[{status}] {name}")

    if not all(checks.values()):

        raise RuntimeError(
            "Cleaning validation failed. "
            "Original file was not modified."
        )

    if removed:

        temporary_path = KNOWLEDGE_PATH.with_suffix(
            ".json.tmp"
        )

        temporary_path.write_text(
            json.dumps(
                cleaned,
                indent=4,
                ensure_ascii=False,
                allow_nan=False
            ) + "\n",
            encoding="utf-8"
        )

        if load_json(temporary_path) != cleaned:

            temporary_path.unlink()

            raise RuntimeError(
                "Temporary file verification failed"
            )

        temporary_path.replace(KNOWLEDGE_PATH)

    if load_json(KNOWLEDGE_PATH) != cleaned:

        raise RuntimeError(
            "Saved file verification failed"
        )

    print("\n" + "=" * 70)
    print("CLEANING SUMMARY")
    print("=" * 70)

    print(f"Knowledge documents: {len(cleaned)}")
    print(f"Investigation playbooks: {len(playbooks)}")
    print(f"Affected documents: {affected}")

    print(f"\nLimitations before: {before_count}")
    print(f"Limitations after: {after_count}")

    print(f"Duplicates before: {before_duplicates}")
    print(f"Duplicates after: {after_duplicates}")
    print(f"Removed entries: {removed}")

    reduction = (
        removed / before_count * 100
        if before_count else 0
    )

    print(f"Reduction: {reduction:.2f}%")

    print(
        f"\nCombined limitations: "
        f"{after_count + count_limitations(playbooks)}"
    )

    print(
        f"Verification: "
        f"{sum(checks.values())}/{len(checks)}"
    )

    print(
        f"Knowledge units modified: "
        f"{'Yes' if removed else 'No'}"
    )

    print("Playbooks modified: No")
    print("Prepared documents modified: No")
    print("Knowledge index modified: No")
    print("Historical index modified: No")
    print("ML model modified: No")

    print(
        f"\nExecution time: "
        f"{perf_counter() - start:.4f}s"
    )

    print("[PASS] Knowledge base cleaning completed")


if __name__ == "__main__":
    main()
