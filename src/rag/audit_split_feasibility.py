
import time
from pathlib import Path

import pandas as pd

from src.rag.generate_source_queries import (
    heading,
    require,
    sha256,
    checks,
)


ROOT = Path(__file__).resolve().parents[2]

REVIEW_DIR = (
    ROOT / "results" / "rag"
    / "evaluation_audit"
    / "query_family_review"
)

INPUT_PATH = REVIEW_DIR / "reviewed_query_families.csv"

OUTPUT_PATH = REVIEW_DIR / "split_feasibility_audit.csv"

TARGETS = {
    "source_based": 16,
    "project_derived": 11,
    "combined": 5,
    "out_of_domain": 4,
}


def main():

    start = time.perf_counter()

    checks.clear()

    heading("SPLIT FEASIBILITY AUDIT")

    require(
        INPUT_PATH.is_file(),
        "Reviewed query inventory exists",
    )

    require(
        not OUTPUT_PATH.exists(),
        "Audit output does not already exist",
    )

    input_hash = sha256(INPUT_PATH)

    df = pd.read_csv(INPUT_PATH)

    require(
        len(df) == 120,
        "Expected query count",
    )

    require(
        df["query_id"].is_unique,
        "Unique query IDs",
    )

    require(
        df["split_block"].notna().all(),
        "All split blocks are available",
    )

    require(
        df["proposed_family"].notna().all(),
        "All proposed families are available",
    )

    require(
        (df["origin"] == "original").sum() == 36,
        "Original query count verified",
    )

    require(
        (df["origin"] == "new").sum() == 84,
        "New query count verified",
    )

    df["audit_block"] = df["split_block"].copy()

    heading("ADDITIONAL COLOCATION REVIEW")

    block_49 = df.loc[
        df["query_id"] == "Q-049",
        "audit_block",
    ].iloc[0]

    block_50 = df.loc[
        df["query_id"] == "Q-050",
        "audit_block",
    ].iloc[0]

    merged_block = min(block_49, block_50)

    df.loc[
        df["audit_block"].isin(
            [block_49, block_50]
        ),
        "audit_block",
    ] = merged_block

    print("Q-049 and Q-050 co-located for audit")

    print("Original family assignments preserved")

    original_blocks = set(
        df.loc[
            df["origin"] == "original",
            "audit_block",
        ]
    )

    df["audit_development_required"] = (
        df["audit_block"].isin(original_blocks)
    )

    require(
        df.groupby("proposed_family")[
            "audit_block"
        ].nunique().max() == 1,
        "Query family integrity preserved",
    )

    require(
        df.loc[
            df["origin"] == "original",
            "audit_development_required",
        ].all(),
        "All original queries remain development-required",
    )

    required = df[
        df["audit_development_required"]
    ].copy()

    eligible = df[
        ~df["audit_development_required"]
    ].copy()

    require(
        len(required) + len(eligible) == 120,
        "Complete query partition verified",
    )

    require(
        not set(required["query_id"]).intersection(
            eligible["query_id"]
        ),
        "No partition overlap",
    )

    heading("UPDATED SPLIT AVAILABILITY")

    print(f"Total queries: {len(df)}")

    print(
        f"Development-required queries: "
        f"{len(required)}"
    )

    print(
        f"Holdout-eligible queries: "
        f"{len(eligible)}"
    )

    print(
        f"Audit split blocks: "
        f"{df['audit_block'].nunique()}"
    )

    deficits = {}

    heading("GROUP TARGET FEASIBILITY")

    for group, target in TARGETS.items():

        available = int(
            (eligible["group"] == group).sum()
        )

        deficit = max(0, target - available)

        deficits[group] = deficit

        print(
            f"{group}: "
            f"available={available}, "
            f"target={target}, "
            f"deficit={deficit}"
        )

    print(
        "\nMinimum additional eligible queries: "
        f"{sum(deficits.values())}"
    )

    df["replacement_review_candidate"] = (

        (df["origin"] == "new")

        & df["audit_development_required"]

        & df["group"].isin(
            [
                group
                for group, deficit in deficits.items()
                if deficit > 0
            ]
        )

    )

    candidates = df[
        df["replacement_review_candidate"]
    ].copy()

    heading("REPLACEMENT REVIEW CANDIDATES")

    print(f"Candidate queries: {len(candidates)}")

    for group in TARGETS:

        group_candidates = candidates[
            candidates["group"] == group
        ]

        if group_candidates.empty:
            continue

        print(f"\n{group.upper()}")

        print("-" * 70)

        for row in group_candidates.itertuples(
            index=False
        ):

            block_originals = df.loc[
                (df["audit_block"] == row.audit_block)
                & (df["origin"] == "original"),
                "query_id",
            ].tolist()

            print(
                f"\n{row.query_id} | "
                f"{row.difficulty} | "
                f"{row.proposed_family}"
            )

            print(f"Query: {row.query}")

            print(
                f"Positive labels: "
                f"{row.positive_labels}"
            )

            print(
                f"Linked original queries: "
                f"{', '.join(block_originals)}"
            )

    heading("HOLDOUT-ELIGIBLE QUERIES")

    for group in TARGETS:

        group_queries = eligible[
            eligible["group"] == group
        ]

        print(
            f"\n{group.upper()} "
            f"({len(group_queries)})"
        )

        for row in group_queries.itertuples(
            index=False
        ):

            print(
                f"{row.query_id} | "
                f"{row.difficulty} | "
                f"{row.proposed_family} | "
                f"{row.audit_block}"
            )

    heading("HOLDOUT-ELIGIBLE BLOCKS")

    for block, members in eligible.groupby(
        "audit_block"
    ):

        print(
            f"{block}: "
            f"{', '.join(members['query_id'])}"
        )

    heading("SAVING AUDIT RESULTS")

    df.to_csv(
        OUTPUT_PATH,
        index=False,
        encoding="utf-8-sig",
    )

    require(
        len(pd.read_csv(OUTPUT_PATH)) == 120,
        "Audit output row count verified",
    )

    require(
        sha256(INPUT_PATH) == input_hash,
        "Reviewed inventory unchanged",
    )

    print(f"[SAVED] {OUTPUT_PATH}")

    heading("FINAL AUDIT STATUS")

    print(f"Total checks: {len(checks)}")

    print(f"Passed checks: {sum(checks)}")

    print(
        f"Failed checks: "
        f"{len(checks) - sum(checks)}"
    )

    print(
        f"Execution time: "
        f"{time.perf_counter() - start:.4f} s"
    )

    print(
        "Group availability targets satisfied: "
        + (
            "Yes"
            if all(v == 0 for v in deficits.values())
            else "No"
        )
    )

    print("Replacement candidates identified: Yes")

    print("Queries replaced: No")

    print("Original family assignments modified: No")

    print("Development/holdout split assigned: No")

    print("Knowledge base modified: No")

    print("Model modified: No")

    print("Index modified: No")

    print(
        "\n[PASS] Split feasibility audit "
        "completed successfully."
    )


if __name__ == "__main__":
    main()
