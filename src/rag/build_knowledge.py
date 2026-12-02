
import json
from pathlib import Path
from collections import Counter
from time import perf_counter

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
KB_DIR = ROOT / "knowledge_base"
RESULTS_DIR = ROOT / "results" / "rag"

KNOWLEDGE_PATH = (
    KB_DIR / "processed" / "knowledge_units.json"
)

PLAYBOOK_PATH = (
    KB_DIR / "playbooks" / "investigation_playbooks.json"
)

CANDIDATE_PATH = (
    KB_DIR / "processed" / "review" / "candidate_content.json"
)

REGISTRY_PATH = KB_DIR / "source_registry.json"

OUTPUT_PATH = (
    KB_DIR / "processed" / "knowledge_documents.json"
)


def load_json(path):

    with path.open("r", encoding="utf-8-sig") as file:
        return json.load(file)


def save_json(data, path):

    temporary_path = path.with_suffix(".json.tmp")

    try:

        with temporary_path.open(
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                data,
                file,
                indent=4,
                ensure_ascii=False,
                allow_nan=False
            )

        restored = load_json(temporary_path)

        if restored != data:
            raise RuntimeError(
                "Temporary JSON verification failed."
            )

        temporary_path.replace(path)

    finally:

        if temporary_path.exists():
            temporary_path.unlink()


def nonempty_text(value):

    return (
        isinstance(value, str)
        and bool(value.strip())
    )


def valid_text_list(value):

    return (
        isinstance(value, list)
        and len(value) > 0
        and all(
            nonempty_text(item)
            for item in value
        )
    )


def normalize_text(value):

    return " ".join(value.lower().split())


def unique_text_list(value):

    if not valid_text_list(value):
        return False

    normalized = [
        normalize_text(item)
        for item in value
    ]

    return len(normalized) == len(set(normalized))


def main():

    start = perf_counter()

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    knowledge = load_json(KNOWLEDGE_PATH)
    playbooks = load_json(PLAYBOOK_PATH)
    candidates = load_json(CANDIDATE_PATH)
    registry = load_json(REGISTRY_PATH)

    sources = {
        item["source_id"]: item
        for item in registry["sources"]
    }

    candidate_lookup = {
        (
            item["source_id"],
            item["pdf_page"],
            item["article_number"]
        ): item
        for item in candidates
    }

    checks = []

    def check(name, condition):

        passed = bool(condition)

        checks.append({
            "check": name,
            "passed": passed
        })

        status = "PASS" if passed else "FAIL"

        print(f"[{status}] {name}")

    print("=" * 70)
    print("KNOWLEDGE BASE VALIDATION")
    print("=" * 70)

    knowledge_ids = [
        item["knowledge_id"]
        for item in knowledge
    ]

    playbook_ids = [
        item["playbook_id"]
        for item in playbooks
    ]

    all_ids = knowledge_ids + playbook_ids

    check(
        "Expected knowledge count",
        len(knowledge) == 32
    )

    check(
        "Expected playbook count",
        len(playbooks) == 12
    )

    check(
        "Unique knowledge IDs",
        len(set(knowledge_ids))
        == len(knowledge_ids)
    )

    check(
        "Unique playbook IDs",
        len(set(playbook_ids))
        == len(playbook_ids)
    )

    check(
        "Globally unique document IDs",
        len(set(all_ids)) == len(all_ids)
    )

    check(
        "Knowledge type consistency",
        all(
            item["knowledge_type"] == "source_based"
            for item in knowledge
        )
    )

    check(
        "Playbook type consistency",
        all(
            item["knowledge_type"] == "project_derived"
            for item in playbooks
        )
    )

    check(
        "Registered source IDs",
        all(
            item["source_id"] in sources
            for item in knowledge
        )
    )

    check(
        "All registered sources represented",
        {
            item["source_id"]
            for item in knowledge
        }
        == set(sources)
    )

    check(
        "Source URL consistency",
        all(
            item["source_id"] in sources
            and item["source_url"]
            == sources[item["source_id"]]["source_url"]
            for item in knowledge
        )
    )

    check(
        "Publication date consistency",
        all(
            item["source_id"] in sources
            and item["publication_date"]
            == sources[item["source_id"]]["publication_date"]
            for item in knowledge
        )
    )

    def valid_reference(item):

        source_id = item["source_id"]
        pages = item["source_pages"]
        article = item.get("article_number")

        if pages:

            return all(
                (source_id, page, None)
                in candidate_lookup
                for page in pages
            )

        return (
            article is not None
            and (source_id, None, article)
            in candidate_lookup
        )

    check(
        "Source page and article references",
        all(
            valid_reference(item)
            for item in knowledge
        )
    )

    documents = knowledge + playbooks

    check(
        "Non-empty titles",
        all(
            nonempty_text(item.get("title"))
            for item in documents
        )
    )

    check(
        "Non-empty topics",
        all(
            nonempty_text(item.get("topic"))
            for item in documents
        )
    )

    check(
        "Non-empty document content",
        all(
            nonempty_text(item.get("content"))
            for item in documents
        )
    )

    check(
        "Valid limitations",
        all(
            valid_text_list(item.get("limitations"))
            for item in documents
        )
    )

    check(
        "No duplicate limitations",
        all(
            unique_text_list(item.get("limitations"))
            for item in documents
        )
    )

    check(
        "Valid keywords",
        all(
            valid_text_list(item.get("keywords"))
            for item in documents
        )
    )

    check(
        "No duplicate keywords",
        all(
            unique_text_list(item.get("keywords"))
            for item in documents
        )
    )

    check(
        "Valid investigation steps",
        all(
            valid_text_list(
                item.get("investigation_steps")
            )
            for item in playbooks
        )
    )

    check(
        "No duplicate investigation steps",
        all(
            unique_text_list(
                item.get("investigation_steps")
            )
            for item in playbooks
        )
    )

    check(
        "Expected investigation step count",
        all(
            valid_text_list(
                item.get("investigation_steps")
            )
            for item in playbooks
        )
        and sum(
            len(item["investigation_steps"])
            for item in playbooks
        ) == 36
    )

    check(
        "Valid playbook triggers",
        all(
            nonempty_text(item.get("trigger"))
            for item in playbooks
        )
    )

    check(
        "Valid source applicability",
        all(
            nonempty_text(item.get("applicability"))
            for item in knowledge
        )
    )

    check(
        "No duplicate document content",
        all(
            nonempty_text(item.get("content"))
            for item in documents
        )
        and len({
            normalize_text(item["content"])
            for item in documents
        }) == len(documents)
    )

    verification = pd.DataFrame(checks)

    verification.to_csv(
        RESULTS_DIR / "knowledge_validation.csv",
        index=False
    )

    passed = sum(
        item["passed"]
        for item in checks
    )

    failed = len(checks) - passed

    print("\n" + "=" * 70)
    print("VALIDATION SUMMARY")
    print("=" * 70)

    print(
        f"Source-based knowledge: "
        f"{len(knowledge)}"
    )

    print(
        f"Investigation playbooks: "
        f"{len(playbooks)}"
    )

    print(
        f"Total documents: "
        f"{len(documents)}"
    )

    print(
        f"Registered sources: "
        f"{len(sources)}"
    )

    print(
        f"\nChecks passed: "
        f"{passed}/{len(checks)}"
    )

    print(f"Checks failed: {failed}")

    if failed:

        print("\nFAILED CHECKS")

        for item in checks:

            if not item["passed"]:
                print(f"- {item['check']}")

        print("\nDUPLICATE FIELD DIAGNOSTICS")

        for item in documents:

            document_id = item.get(
                "knowledge_id",
                item.get("playbook_id", "UNKNOWN")
            )

            fields = [
                "limitations",
                "keywords"
            ]

            if item.get("knowledge_type") == "project_derived":
                fields.append("investigation_steps")

            for field in fields:

                values = item.get(field)

                if not valid_text_list(values):
                    continue

                normalized = [
                    normalize_text(value)
                    for value in values
                ]

                duplicates = {
                    value: count
                    for value, count
                    in Counter(normalized).items()
                    if count > 1
                }

                for value, count in duplicates.items():

                    print(
                        f"{document_id} | "
                        f"{field} | "
                        f"Occurrences: {count} | "
                        f"{value}"
                    )

        raise RuntimeError(
            "Knowledge base validation failed. "
            "Prepared documents were not modified."
        )

    print("\nSOURCE DISTRIBUTION")

    counts = Counter(
        item["source_id"]
        for item in knowledge
    )

    for source_id in sorted(counts):

        organization = sources[source_id]["organization"]

        print(
            f"{source_id:<8} "
            f"{organization:<35} "
            f"{counts[source_id]:>3}"
        )

    print("\n" + "=" * 70)
    print("DOCUMENT PREPARATION")
    print("=" * 70)

    prepared = []

    for item in knowledge:

        document = item.copy()

        document["document_id"] = (
            item["knowledge_id"]
        )

        document["retrieval_text"] = "\n".join([
            item["title"],
            item["topic"],
            item["content"],
            item["applicability"],
            "Keywords: " + ", ".join(item["keywords"]),
            "Limitations: " + " ".join(item["limitations"])
        ])

        prepared.append(document)

    for item in playbooks:

        document = item.copy()

        document["document_id"] = (
            item["playbook_id"]
        )

        document["retrieval_text"] = "\n".join([
            item["title"],
            item["topic"],
            item["trigger"],
            item["content"],
            "Keywords: " + ", ".join(item["keywords"]),
            "Limitations: " + " ".join(item["limitations"])
        ])

        prepared.append(document)

    save_json(prepared, OUTPUT_PATH)

    restored = load_json(OUTPUT_PATH)

    if restored != prepared:

        raise RuntimeError(
            "JSON round-trip failed."
        )

    lengths = [
        len(item["retrieval_text"])
        for item in prepared
    ]

    source_limitations = sum(
        len(item["limitations"])
        for item in knowledge
    )

    playbook_limitations = sum(
        len(item["limitations"])
        for item in playbooks
    )

    total_limitations = sum(
        len(item["limitations"])
        for item in prepared
    )

    duplicate_limitations = sum(
        len(item["limitations"])
        - len({
            normalize_text(value)
            for value in item["limitations"]
        })
        for item in prepared
    )

    print(
        f"Prepared documents: "
        f"{len(prepared)}"
    )

    print(
        f"Minimum characters: "
        f"{min(lengths)}"
    )

    print(
        f"Maximum characters: "
        f"{max(lengths)}"
    )

    print(
        f"Average characters: "
        f"{sum(lengths) / len(lengths):.2f}"
    )

    print(
        f"Total retrieval characters: "
        f"{sum(lengths)}"
    )

    print("[PASS] JSON round-trip")

    print("\n" + "=" * 70)
    print("KNOWLEDGE QUALITY SUMMARY")
    print("=" * 70)

    print(
        f"Source-based limitations: "
        f"{source_limitations}"
    )

    print(
        f"Playbook limitations: "
        f"{playbook_limitations}"
    )

    print(
        f"Total limitations: "
        f"{total_limitations}"
    )

    print(
        f"Duplicate limitations: "
        f"{duplicate_limitations}"
    )

    print("\n" + "=" * 70)
    print("OUTPUT FILES")
    print("=" * 70)

    print(
        OUTPUT_PATH.relative_to(ROOT)
    )

    print(
        (RESULTS_DIR / "knowledge_validation.csv")
        .relative_to(ROOT)
    )

    print("\nSYSTEM STATUS")

    print("Knowledge units modified: No")
    print("Playbooks modified: No")
    print("Source registry modified: No")
    print("Evaluation benchmark modified: No")
    print("Prepared documents rebuilt: Yes")
    print("Retrieval text structure changed: No")
    print("Knowledge index modified: No")
    print("Historical index modified: No")
    print("ML model modified: No")

    print(
        f"\nExecution time: "
        f"{perf_counter() - start:.4f}s"
    )

    print(
        "[PASS] Knowledge base preparation completed"
    )


if __name__ == "__main__":
    main()
