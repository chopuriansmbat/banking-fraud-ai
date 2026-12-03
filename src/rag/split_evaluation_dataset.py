import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]

INPUT = (
    ROOT
    / "results"
    / "rag"
    / "evaluation_audit"
    / "query_revision"
    / "revised_queries.json"
)

OUTPUT = (
    ROOT
    / "knowledge_base"
    / "evaluation"
    / "frozen_split"
)

GROUPS = (
    "source_based",
    "project_derived",
    "combined",
    "out_of_domain",
)

TARGET = (15, 11, 6, 4)

REVISED = {
    47, 53, 62, 67, 73,
    77, 79, 81, 91
}

checks = []


def heading(title):
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


def require(condition, message):
    checks.append(bool(condition))

    if not condition:
        print(f"[FAIL] {message}")
        raise RuntimeError(message)

    print(f"[PASS] {message}")


def digest(path):
    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def block_key(query):
    number = int(
        query["query_id"].split("-")[1]
    )

    if number == 47:
        return "BLOCK-002"

    if number in REVISED:
        return f"REVISED-{number:03d}"

    return query["previous_split_block"]


def build_blocks(queries):
    blocks = defaultdict(list)

    for query in queries:
        query["split_block"] = block_key(query)

        blocks[
            query["split_block"]
        ].append(query)

    while True:
        owners = {}
        merge = None

        for key, rows in sorted(blocks.items()):
            for query in rows:
                family = query["query_family"]

                if (
                    family in owners
                    and owners[family] != key
                ):
                    merge = (
                        owners[family],
                        key,
                    )
                    break

                owners[family] = key

            if merge:
                break

        if not merge:
            return dict(blocks)

        first, second = merge

        for query in blocks.pop(second):
            query["split_block"] = first
            blocks[first].append(query)


def choose_holdout(blocks):
    states = {
        (0, 0, 0, 0, 0, 0): ()
    }

    for key, rows in sorted(blocks.items()):

        if any(
            query["origin"] == "original"
            for query in rows
        ):
            continue

        counts = Counter(
            query["group"]
            for query in rows
        )

        difficulty = Counter(
            query["difficulty"]
            for query in rows
        )

        delta = tuple(
            counts[group]
            for group in GROUPS
        ) + (
            difficulty["easy"],
            difficulty["medium"],
        )

        for state, selected in list(states.items()):

            new_state = tuple(
                a + b
                for a, b in zip(state, delta)
            )

            if any(
                new_state[i] > TARGET[i]
                for i in range(4)
            ):
                continue

            states.setdefault(
                new_state,
                selected + (key,),
            )

    feasible = [
        (state, keys)
        for state, keys in states.items()
        if state[:4] == TARGET
    ]

    require(
        bool(feasible),
        "Exact revised group targets are feasible",
    )

    all_rows = [
        query
        for rows in blocks.values()
        for query in rows
    ]

    distribution = Counter(
        query["difficulty"]
        for query in all_rows
    )

    def objective(item):
        state, keys = item

        actual = (
            state[4],
            state[5],
            36 - state[4] - state[5],
        )

        deviation = sum(
            abs(
                10 * count
                - 3 * distribution[level]
            )
            for count, level in zip(
                actual,
                ("easy", "medium", "hard"),
            )
        )

        return deviation, keys

    best = min(
        feasible,
        key=objective,
    )

    return set(best[1])


def main():
    heading("Evaluation Dataset Split")

    require(
        INPUT.is_file(),
        "Revised input exists",
    )

    require(
        not OUTPUT.exists(),
        "Output directory does not already exist",
    )

    original_hash = digest(INPUT)

    queries = json.loads(
        INPUT.read_text(
            encoding="utf-8-sig"
        )
    )

    heading("Input Dataset Validation")

    require(
        len(queries) == 120,
        "120 queries loaded",
    )

    require(
        {
            query["query_id"]
            for query in queries
        }
        == {
            f"Q-{number:03d}"
            for number in range(1, 121)
        },
        "Complete unique query IDs",
    )

    normalized_queries = {
        " ".join(
            query["query"].casefold().split()
        )
        for query in queries
    }

    require(
        len(normalized_queries) == 120,
        "No exact normalized duplicates",
    )

    require(
        all(
            query["split"] is None
            for query in queries
        ),
        "Input is unsplit",
    )

    revised_ids = {
        int(
            query["query_id"].split("-")[1]
        )
        for query in queries
        if query["revision_status"] == "revised"
    }

    require(
        revised_ids == REVISED,
        "Expected revised queries",
    )

    original_ids = {
        query["query_id"]
        for query in queries
        if query["origin"] == "original"
    }

    require(
        original_ids
        == {
            f"Q-{number:03d}"
            for number in range(1, 37)
        },
        "Original query identities preserved",
    )

    require(
        Counter(
            query["group"]
            for query in queries
        )
        == dict(
            zip(
                GROUPS,
                (54, 36, 18, 12),
            )
        ),
        "Group totals preserved",
    )

    heading("Relevance Metadata Validation")

    valid_docs = {
        f"KN-{number:03d}"
        for number in range(1, 33)
    } | {
        f"PB-{number:03d}"
        for number in range(1, 13)
    }

    for query in queries:

        query_id = query["query_id"]

        grades = query["relevance_grades"]

        if not set(grades) <= valid_docs:
            raise RuntimeError(
                f"{query_id}: Invalid document IDs"
            )

        if not all(
            type(value) is int
            and 0 <= value <= 3
            for value in grades.values()
        ):
            raise RuntimeError(
                f"{query_id}: Invalid relevance grades"
            )

        positive_ids = {
            key
            for key, value in grades.items()
            if value >= 2
        }

        if set(query["relevant_ids"]) != positive_ids:
            raise RuntimeError(
                f"{query_id}: Positive label mismatch"
            )

        if not all(
            key in grades
            and grades[key] <= 1
            for key in query["hard_negative_ids"]
        ):
            raise RuntimeError(
                f"{query_id}: Invalid hard negatives"
            )

        if bool(query["relevant_ids"]) != (
            query["group"] != "out_of_domain"
        ):
            raise RuntimeError(
                f"{query_id}: Invalid relevance behavior"
            )

        if query["label_status"] != "proposed":
            raise RuntimeError(
                f"{query_id}: Invalid label status"
            )

        if query["label_completeness"] != "partial":
            raise RuntimeError(
                f"{query_id}: Invalid label completeness"
            )

        if query["difficulty"] not in {
            "easy", "medium", "hard"
        }:
            raise RuntimeError(
                f"{query_id}: Invalid difficulty"
            )

        expected_behavior = (
            "abstain"
            if query["group"] == "out_of_domain"
            else "retrieve"
        )

        if query["expected_behavior"] != expected_behavior:
            raise RuntimeError(
                f"{query_id}: Expected behavior mismatch"
            )

    require(
        True,
        "Relevance metadata checks passed",
    )

    heading("Query Family and Block Construction")

    blocks = build_blocks(queries)

    eligible_blocks = {
        key: rows
        for key, rows in blocks.items()
        if all(
            query["origin"] == "new"
            for query in rows
        )
    }

    eligible_queries = [
        query
        for rows in eligible_blocks.values()
        for query in rows
    ]

    print(
        f"Total split blocks: {len(blocks)}"
    )

    print(
        f"Holdout eligible blocks: "
        f"{len(eligible_blocks)}"
    )

    print(
        f"Holdout eligible queries: "
        f"{len(eligible_queries)}"
    )

    eligibility_counts = Counter(
        query["group"]
        for query in eligible_queries
    )

    print("\nHoldout eligibility by group:")

    for group in GROUPS:
        print(
            f"{group:<22}"
            f"{eligibility_counts[group]:>5}"
        )

    heading("Deterministic Group-aware Split")

    selected = choose_holdout(blocks)

    for query in queries:
        query["split"] = (
            "holdout"
            if query["split_block"] in selected
            else "development"
        )

    development = [
        query
        for query in queries
        if query["split"] == "development"
    ]

    holdout = [
        query
        for query in queries
        if query["split"] == "holdout"
    ]

    heading("Split Integrity Validation")

    require(
        (
            len(development),
            len(holdout),
        ) == (84, 36),
        "Development/Holdout sizes are 84/36",
    )

    require(
        all(
            query["origin"] == "new"
            for query in holdout
        ),
        "All original queries remain in development",
    )

    for field in (
        "query_id",
        "query_family",
        "split_block",
    ):
        development_values = {
            query[field]
            for query in development
        }

        holdout_values = {
            query[field]
            for query in holdout
        }

        overlap = (
            development_values
            & holdout_values
        )

        require(
            not overlap,
            f"No cross-split {field} overlap",
        )

    holdout_counts = Counter(
        query["group"]
        for query in holdout
    )

    require(
        tuple(
            holdout_counts[group]
            for group in GROUPS
        ) == TARGET,
        "Revised group targets met",
    )

    covered_docs = set().union(
        *(
            set(query["relevant_ids"])
            for query in queries
        )
    )

    require(
        covered_docs == valid_docs,
        "Full dataset covers all 44 document IDs",
    )

    require(
        digest(INPUT) == original_hash,
        "Input hash unchanged",
    )

    heading("Query Group Distribution")

    development_counts = Counter(
        query["group"]
        for query in development
    )

    print(
        f"{'Group':<22}"
        f"{'Development':>14}"
        f"{'Holdout':>10}"
        f"{'Total':>10}"
    )

    print("-" * 56)

    for group in GROUPS:
        dev_count = development_counts[group]
        hold_count = holdout_counts[group]

        print(
            f"{group:<22}"
            f"{dev_count:>14}"
            f"{hold_count:>10}"
            f"{dev_count + hold_count:>10}"
        )

    print("-" * 56)

    print(
        f"{'TOTAL':<22}"
        f"{len(development):>14}"
        f"{len(holdout):>10}"
        f"{len(queries):>10}"
    )

    heading("Difficulty Distribution")

    dev_difficulty = Counter(
        query["difficulty"]
        for query in development
    )

    hold_difficulty = Counter(
        query["difficulty"]
        for query in holdout
    )

    print(
        f"{'Difficulty':<15}"
        f"{'Development':>14}"
        f"{'Holdout':>10}"
        f"{'Total':>10}"
    )

    print("-" * 49)

    for level in ("easy", "medium", "hard"):

        dev_count = dev_difficulty[level]
        hold_count = hold_difficulty[level]

        print(
            f"{level:<15}"
            f"{dev_count:>14}"
            f"{hold_count:>10}"
            f"{dev_count + hold_count:>10}"
        )

    heading("Saving Frozen Evaluation Dataset")

    OUTPUT.mkdir(
        parents=True,
        exist_ok=False,
    )

    hashes = {}

    datasets = [
        (
            "development_queries.json",
            development,
        ),
        (
            "holdout_queries.json",
            holdout,
        ),
        (
            "evaluation_queries.json",
            queries,
        ),
    ]

    for filename, rows in datasets:

        path = OUTPUT / filename

        path.write_text(
            json.dumps(
                rows,
                ensure_ascii=False,
                indent=2,
            ) + "\n",
            encoding="utf-8",
        )

        saved_rows = json.loads(
            path.read_text(
                encoding="utf-8"
            )
        )

        require(
            saved_rows == rows,
            f"{filename} round-trip verified",
        )

        hashes[filename] = digest(path)

    summary = {
        "input_sha256": original_hash,

        "output_sha256": hashes,

        "label_status": "proposed",

        "label_completeness": "partial",

        "holdout_type": "internal_model_assisted",

        "group_counts": {
            "development": dict(
                development_counts
            ),
            "holdout": dict(
                holdout_counts
            ),
        },

        "difficulty_counts": {
            "development": dict(
                dev_difficulty
            ),
            "holdout": dict(
                hold_difficulty
            ),
        },

        "holdout_blocks": sorted(
            selected
        ),

        "original_holdout_group_targets": {
            "source_based": 16,
            "project_derived": 11,
            "combined": 5,
            "out_of_domain": 4,
        },

        "revised_holdout_group_targets": dict(
            zip(GROUPS, TARGET)
        ),

        "group_target_revision_reason": (
            "Preserve reviewed query blocks "
            "while maintaining the 84/36 split."
        ),
    }

    manifest_path = (
        OUTPUT / "split_manifest.json"
    )

    manifest_path.write_text(
        json.dumps(
            summary,
            ensure_ascii=False,
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )

    require(
        json.loads(
            manifest_path.read_text(
                encoding="utf-8"
            )
        ) == summary,
        "Split manifest round-trip verified",
    )

    require(
        all(
            digest(OUTPUT / filename) == expected_hash
            for filename, expected_hash in hashes.items()
        ),
        "All dataset hashes verified",
    )

    require(
        digest(INPUT) == original_hash,
        "Original input remains unchanged",
    )

    heading("Final Validation Summary")

    passed = sum(checks)
    total = len(checks)
    failed = total - passed

    print(f"Total checks: {total}")
    print(f"Passed:       {passed}")
    print(f"Failed:       {failed}")

    print(
        f"\nDevelopment queries: "
        f"{len(development)}"
    )

    print(
        f"Holdout queries:     "
        f"{len(holdout)}"
    )

    print(
        f"Knowledge coverage:  "
        f"{len(covered_docs)}/44"
    )

    print("\nLabel status: PROPOSED")
    print("Label completeness: PARTIAL")
    print("Holdout type: INTERNAL")

    print(f"\nOutput directory:\n{OUTPUT}")

    print(
        "\nEvaluation dataset split "
        "completed successfully."
    )


if __name__ == "__main__":
    main()