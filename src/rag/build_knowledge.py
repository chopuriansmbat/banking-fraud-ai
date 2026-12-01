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


def load_json(path):
    with path.open("r", encoding="utf-8-sig") as file:
        return json.load(file)


def save_json(data, path):
    with path.open("w", encoding="utf-8") as file:
        json.dump(
            data,
            file,
            indent=4,
            ensure_ascii=False,
            allow_nan=False
        )


def nonempty_text(value):
    return isinstance(value, str) and bool(value.strip())


def valid_text_list(value):
    return (
        isinstance(value, list)
        and len(value) > 0
        and all(nonempty_text(item) for item in value)
    )


def main():

    start = perf_counter()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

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

    print("=" * 65)
    print("KNOWLEDGE BASE VALIDATION")
    print("=" * 65)

    knowledge_ids = [
        item["knowledge_id"] for item in knowledge
    ]

    playbook_ids = [
        item["playbook_id"] for item in playbooks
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
        len(set(knowledge_ids)) == len(knowledge_ids)
    )

    check(
        "Unique playbook IDs",
        len(set(playbook_ids)) == len(playbook_ids)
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
        {item["source_id"] for item in knowledge}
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
                (source_id, page, None) in candidate_lookup
                for page in pages
            )

        return (
            article is not None
            and (source_id, None, article)
            in candidate_lookup
        )

    check(
        "Source page and article references",
        all(valid_reference(item) for item in knowledge)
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
        "Valid keywords",
        all(
            valid_text_list(item.get("keywords"))
            for item in documents
        )
    )

    check(
        "Valid investigation steps",
        all(
            valid_text_list(item.get("investigation_steps"))
            for item in playbooks
        )
    )

    check(
        "Expected investigation step count",
        sum(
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
        "No duplicate document content",
        len({
            " ".join(item["content"].lower().split())
            for item in documents
        }) == len(documents)
    )

    verification = pd.DataFrame(checks)

    verification.to_csv(
        RESULTS_DIR / "knowledge_validation.csv",
        index=False
    )

    passed = sum(item["passed"] for item in checks)
    failed = len(checks) - passed

    print("\n" + "=" * 65)
    print("VALIDATION SUMMARY")
    print("=" * 65)

    print(f"Source-based knowledge: {len(knowledge)}")
    print(f"Investigation playbooks: {len(playbooks)}")
    print(f"Total documents: {len(documents)}")
    print(f"Registered sources: {len(sources)}")

    print(f"Checks passed: {passed}/{len(checks)}")
    print(f"Checks failed: {failed}")

    print("\nSOURCE DISTRIBUTION")

    counts = Counter(
        item["source_id"] for item in knowledge
    )

    for source_id in sorted(counts):
        organization = sources[source_id]["organization"]

        print(
            f"{source_id:<8} "
            f"{organization:<35} "
            f"{counts[source_id]:>3}"
        )

    if failed:
        raise RuntimeError(
            "Knowledge base validation failed."
        )

    print("\n" + "=" * 65)
    print("DOCUMENT PREPARATION")
    print("=" * 65)

    prepared = []

    for item in knowledge:

        document = item.copy()
        document["document_id"] = item["knowledge_id"]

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
        document["document_id"] = item["playbook_id"]

        document["retrieval_text"] = "\n".join([
            item["title"],
            item["topic"],
            item["trigger"],
            item["content"],
            "Keywords: " + ", ".join(item["keywords"]),
            "Limitations: " + " ".join(item["limitations"])
        ])

        prepared.append(document)

    output_path = (
        KB_DIR / "processed" / "knowledge_documents.json"
    )

    save_json(prepared, output_path)

    restored = load_json(output_path)

    if restored != prepared:
        raise RuntimeError("JSON round-trip failed.")

    lengths = [
        len(item["retrieval_text"])
        for item in prepared
    ]

    print(f"Prepared documents: {len(prepared)}")
    print(f"Minimum characters: {min(lengths)}")
    print(f"Maximum characters: {max(lengths)}")
    print(f"Average characters: {sum(lengths)/len(lengths):.2f}")

    print("[PASS] JSON round-trip")

    print("\nOUTPUT FILES")

    print(output_path.relative_to(ROOT))

    print(
        (RESULTS_DIR / "knowledge_validation.csv")
        .relative_to(ROOT)
    )

    print(f"\nExecution time: {perf_counter() - start:.3f}s")
    print("Knowledge base preparation completed.")


if __name__ == "__main__":
    main()