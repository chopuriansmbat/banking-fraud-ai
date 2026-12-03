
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

INVENTORY_PATH = (
    REVIEW_DIR / "query_family_inventory.csv"
)

CANDIDATES_PATH = (
    REVIEW_DIR / "semantic_review_candidates.csv"
)

OUTPUT_PATH = (
    REVIEW_DIR / "reviewed_query_families.csv"
)

PAIR_OUTPUT_PATH = (
    REVIEW_DIR / "reviewed_query_pairs.csv"
)


# Original query metadata:
# topic, difficulty, query type, family

ORIGINAL_METADATA = {
    1: ("card_not_present_fraud", "easy",
        "conceptual", "remote_payment_risk"),

    2: ("historical_evidence", "medium",
        "conceptual", "ce3_historical_evidence"),

    3: ("authentication", "easy",
        "conceptual", "sca_fraud_risk"),

    4: ("low_value_fraud", "medium",
        "conceptual", "low_value_fraud_hypothesis"),

    5: ("data_security", "easy",
        "conceptual", "cvv_retention"),

    6: ("dispute", "easy",
        "boundary_case", "dispute_vs_fraud"),

    7: ("refund", "easy",
        "conceptual", "refund_evidence"),

    8: ("authorization", "medium",
        "boundary_case", "authorization_vs_participation"),

    9: ("emv", "medium",
        "comparative", "emv_fraud_distinction"),

    10: ("evidence", "medium",
         "conceptual", "fulfillment_evidence"),

    11: ("authentication", "easy",
         "conceptual", "avs_verification"),

    12: ("monitoring", "easy",
         "conceptual", "merchant_fraud_monitoring"),

    13: ("geography", "medium",
         "comparative", "cross_border_fraud_risk"),

    14: ("operational_risk", "easy",
         "conceptual", "fraud_operational_risk"),

    15: ("account_takeover", "medium",
         "comparative", "account_control_distinction"),

    16: ("data_security", "easy",
         "conceptual", "pan_masking"),

    17: ("fraud_taxonomy", "medium",
         "comparative", "authorized_payer_distinction"),

    18: ("fraud_taxonomy", "medium",
         "comparative", "digital_vs_counterfeit"),

    19: ("transaction_amount", "easy",
         "scenario_based", "unusual_transaction_amount"),

    20: ("low_value_payment", "medium",
         "scenario_based", "repeated_low_value_payments"),

    21: ("transaction_velocity", "easy",
         "scenario_based", "transaction_velocity"),

    22: ("transaction_time", "easy",
         "scenario_based", "unusual_transaction_time"),

    23: ("geographical_context", "medium",
         "scenario_based", "registered_coordinate_distance"),

    24: ("merchant_category", "medium",
         "scenario_based", "unusual_merchant_category"),

    25: ("new_merchant", "easy",
         "scenario_based", "new_merchant"),

    26: ("limited_history", "medium",
         "scenario_based", "limited_history"),

    27: ("conflicting_indicators", "hard",
         "scenario_based", "shap_evidence_interpretation"),

    28: ("historical_similarity", "medium",
         "scenario_based", "historical_similarity"),

    29: ("below_threshold", "hard",
         "scenario_based", "below_threshold_investigation"),

    30: ("data_security", "easy",
         "conceptual", "report_privacy"),

    31: ("low_value_payment", "hard",
         "multi_topic", "repeated_low_value_payments"),

    32: ("data_security", "medium",
         "multi_topic", "report_privacy"),

    33: ("historical_similarity", "hard",
         "multi_topic", "historical_similarity_vs_identity"),

    34: ("biology", "easy",
         "out_of_domain", "photosynthesis"),

    35: ("cooking", "easy",
         "out_of_domain", "pasta_preparation"),

    36: ("physics", "easy",
         "out_of_domain", "planetary_gravity"),
}


# Conservative split-control families.
# Related questions are grouped only where
# their central reasoning substantially overlaps.

FAMILY_GROUPS = {
    "remote_payment_risk": [1, 41, 58],

    "ce3_historical_evidence": [2, 42],

    "sca_fraud_risk": [3, 43],

    "low_value_fraud_hypothesis": [4, 57],

    "sca_exemption_conditions": [44, 69],

    "cvv_retention": [5, 45],

    "dispute_vs_fraud": [6, 46],

    "refund_evidence": [7, 47],

    "authorization_vs_participation": [8, 48],

    "emv_fraud_distinction": [9, 50],

    "avs_verification": [11, 54],

    "merchant_fraud_monitoring": [12, 53, 56],

    "fraud_operational_risk": [14, 60],

    "account_control_distinction": [15, 61, 66, 72],

    "pan_masking": [16, 62],

    "authorized_payer_distinction": [17, 64, 65],

    "digital_vs_counterfeit": [18, 67],

    "unusual_transaction_amount": [19, 73],

    "repeated_low_value_payments": [20, 31, 75, 97],

    "transaction_velocity": [21, 77],

    "unusual_transaction_time": [22, 79],

    "registered_coordinate_distance": [23, 81],

    "unusual_merchant_category": [24, 83, 84],

    "new_merchant": [25, 85, 86],

    "limited_history": [26, 87, 88],

    "shap_evidence_interpretation": [27, 89, 90],

    "historical_similarity": [28, 91],

    "below_threshold_investigation": [29, 93],

    "report_privacy": [30, 32, 95, 108],

    "historical_similarity_vs_identity": [33, 104, 106],

    "dispute_outcome": [37, 111],

    "distance_vs_cross_border": [59, 101],

    "category_vs_channel": [71, 100],
}


# Additional conservative co-location constraints.
# These do not imply that the questions
# are semantic duplicates.

COLOCATION_GROUPS = [
    [4, 44, 69, 97],
    [5, 16, 30, 32, 108],
    [2, 33, 103, 104, 106],
    [6, 46, 102],
    [19, 74, 84],
    [8, 105],
    [29, 94],
]


def query_id(number):
    return f"Q-{number:03d}"


def assign_original_metadata(inventory):

    for number, metadata in ORIGINAL_METADATA.items():

        topic, difficulty, query_type, family = metadata

        mask = inventory["query_id"] == query_id(number)

        require(
            mask.sum() == 1,
            f"Original query verified: {query_id(number)}",
        )

        inventory.loc[mask, "topic"] = topic

        inventory.loc[mask, "difficulty"] = difficulty

        inventory.loc[mask, "query_type"] = query_type

        inventory.loc[mask, "proposed_family"] = family

    return inventory


def assign_families(inventory):

    heading("QUERY FAMILY ASSIGNMENT")

    assigned_ids = set()

    for family, numbers in FAMILY_GROUPS.items():

        ids = {query_id(n) for n in numbers}

        require(
            not assigned_ids.intersection(ids),
            f"No overlapping assignments: {family}",
        )

        require(
            ids.issubset(set(inventory["query_id"])),
            f"Valid query IDs: {family}",
        )

        inventory.loc[
            inventory["query_id"].isin(ids),
            "proposed_family",
        ] = family

        assigned_ids.update(ids)

    require(
        inventory["proposed_family"].notna().all(),
        "All queries have proposed families",
    )

    require(
        inventory["difficulty"].isin(
            ["easy", "medium", "hard"]
        ).all(),
        "All difficulty values are valid",
    )

    return inventory


def assign_split_blocks(inventory):

    heading("SPLIT BLOCK CONSTRUCTION")

    ids = inventory["query_id"].tolist()

    parent = {qid: qid for qid in ids}

    def find(qid):

        while parent[qid] != qid:

            parent[qid] = parent[parent[qid]]

            qid = parent[qid]

        return qid

    def union(a, b):

        root_a = find(a)

        root_b = find(b)

        if root_a != root_b:

            first, second = sorted([root_a, root_b])

            parent[second] = first

    # Keep every semantic family together.

    for _, group in inventory.groupby("proposed_family"):

        members = group["query_id"].tolist()

        for member in members[1:]:

            union(members[0], member)

    # Apply additional conservative constraints.

    for numbers in COLOCATION_GROUPS:

        members = [query_id(n) for n in numbers]

        for member in members[1:]:

            union(members[0], member)

    inventory["split_block"] = [

        f"BLOCK-{find(qid)[2:]}"

        for qid in ids

    ]

    original_blocks = set(

        inventory.loc[
            inventory["origin"] == "original",
            "split_block",
        ]

    )

    inventory["development_required"] = (

        inventory["split_block"].isin(original_blocks)

    )

    require(
        inventory.groupby("proposed_family")[
            "split_block"
        ].nunique().max() == 1,
        "Every query family belongs to one split block",
    )

    require(
        inventory.loc[
            inventory["origin"] == "original",
            "development_required",
        ].all(),
        "All original queries require development",
    )

    return inventory


def annotate_candidates(candidates, inventory):

    heading("PAIR REVIEW ANNOTATION")

    family_map = inventory.set_index(
        "query_id"
    )["proposed_family"].to_dict()

    block_map = inventory.set_index(
        "query_id"
    )["split_block"].to_dict()

    decisions = []

    for row in candidates.itertuples(index=False):

        a = row.query_id_a

        b = row.query_id_b

        if family_map[a] == family_map[b]:

            decision = "SAME_PROPOSED_FAMILY"

        elif block_map[a] == block_map[b]:

            decision = "CONSERVATIVE_COLOCATION"

        else:

            decision = "DISTINCT_PROPOSED_FAMILIES"

        decisions.append(decision)

    candidates["proposed_family_a"] = (

        candidates["query_id_a"].map(family_map)

    )

    candidates["proposed_family_b"] = (

        candidates["query_id_b"].map(family_map)

    )

    candidates["proposed_decision"] = decisions

    candidates["review_status"] = "PROPOSED"

    require(
        len(candidates) == 396,
        "All candidate pairs retained",
    )

    return candidates


def print_statistics(inventory, candidates):

    heading("QUERY FAMILY STATISTICS")

    sizes = inventory.groupby(
        "proposed_family"
    ).size()

    print(f"Total queries: {len(inventory)}")

    print(f"Proposed families: {len(sizes)}")

    print(f"Singleton families: {(sizes == 1).sum()}")

    print(f"Multi-query families: {(sizes > 1).sum()}")

    print(f"Largest family size: {sizes.max()}")

    print(
        f"Split blocks: "
        f"{inventory['split_block'].nunique()}"
    )

    heading("MULTI-QUERY FAMILIES")

    for family, group in inventory.groupby(
        "proposed_family"
    ):

        if len(group) > 1:

            members = ", ".join(group["query_id"])

            print(f"{family}: {members}")

    heading("DIFFICULTY DISTRIBUTION")

    print(
        inventory["difficulty"]
        .value_counts()
        .to_string()
    )

    heading("DIFFICULTY TARGET COMPARISON")

    targets = {
        "easy": 36,
        "medium": 48,
        "hard": 36,
    }

    actual = inventory["difficulty"].value_counts()

    for difficulty, target in targets.items():

        count = int(actual.get(difficulty, 0))

        print(
            f"{difficulty}: "
            f"actual={count}, "
            f"target={target}, "
            f"deviation={count - target:+d}"
        )

    heading("DEVELOPMENT CONSTRAINTS")

    required = inventory[
        inventory["development_required"]
    ]

    eligible = inventory[
        ~inventory["development_required"]
    ]

    print(f"Development-required queries: {len(required)}")

    print(f"Holdout-eligible queries: {len(eligible)}")

    print(
        f"Development-required new queries: "
        f"{(required['origin'] == 'new').sum()}"
    )

    heading("GROUP AVAILABILITY")

    group_targets = {
        "source_based": 16,
        "project_derived": 11,
        "combined": 5,
        "out_of_domain": 4,
    }

    for group, target in group_targets.items():

        available = int(
            (eligible["group"] == group).sum()
        )

        print(
            f"{group}: "
            f"holdout_eligible={available}, "
            f"holdout_target={target}"
        )

        if available < target:

            print(
                "[WARNING] Exact group target "
                "cannot be reached with current constraints"
            )

    if len(eligible) < 36:

        print(
            "[WARNING] Fewer than 36 queries "
            "are eligible for holdout"
        )

    heading("PROPOSED PAIR DECISIONS")

    print(
        candidates["proposed_decision"]
        .value_counts()
        .to_string()
    )

    heading("HIGH SIMILARITY CROSS-BLOCK PAIRS")

    cross_block = candidates[

        (
            candidates["proposed_decision"]
            == "DISTINCT_PROPOSED_FAMILIES"
        )

        & (candidates["cosine_similarity"] >= 0.85)

    ]

    print(
        cross_block[
            [
                "query_id_a",
                "query_id_b",
                "cosine_similarity",
                "proposed_family_a",
                "proposed_family_b",
            ]
        ].to_string(index=False)
    )


def main():

    start = time.perf_counter()

    checks.clear()

    heading("QUERY FAMILY REVIEW AND ASSIGNMENT")

    for path in [INVENTORY_PATH, CANDIDATES_PATH]:

        require(
            path.is_file(),
            f"Input exists: {path.name}",
        )

    protected_hashes = {

        path: sha256(path)

        for path in [INVENTORY_PATH, CANDIDATES_PATH]

    }

    require(
        not OUTPUT_PATH.exists(),
        "Family output does not already exist",
    )

    require(
        not PAIR_OUTPUT_PATH.exists(),
        "Pair output does not already exist",
    )

    inventory = pd.read_csv(INVENTORY_PATH)

    candidates = pd.read_csv(CANDIDATES_PATH)

    require(
        len(inventory) == 120,
        "Expected inventory size",
    )

    require(
        inventory["query_id"].is_unique,
        "Unique inventory query IDs",
    )

    require(
        set(inventory["query_id"]) == {
            query_id(n) for n in range(1, 121)
        },
        "Complete query ID sequence",
    )

    require(
        len(candidates) == 396,
        "Expected candidate count",
    )

    require(
        not candidates.duplicated(
            ["query_id_a", "query_id_b"]
        ).any(),
        "Unique candidate pairs",
    )

    require(
        set(candidates["query_id_a"])
        .union(candidates["query_id_b"])
        .issubset(set(inventory["query_id"])),
        "All candidate query IDs are valid",
    )

    require(
        (inventory["origin"] == "original").sum() == 36,
        "Original query count verified",
    )

    # Preserve original input fields.

    inventory["proposed_family"] = (

        inventory["existing_family"].astype("object")

    )

    inventory["topic"] = inventory["topic"].astype("object")

    inventory["difficulty"] = (

        inventory["difficulty"].astype("object")

    )

    inventory["query_type"] = pd.Series(

        None,

        index=inventory.index,

        dtype="object",

    )

    inventory = assign_original_metadata(inventory)

    inventory = assign_families(inventory)

    inventory = assign_split_blocks(inventory)

    inventory["review_status"] = "PROPOSED"

    inventory["split"] = None

    candidates = annotate_candidates(

        candidates,

        inventory,

    )

    print_statistics(inventory, candidates)

    heading("SAVING PROPOSED FAMILY REVIEW")

    inventory.to_csv(

        OUTPUT_PATH,

        index=False,

        encoding="utf-8-sig",

    )

    candidates.to_csv(

        PAIR_OUTPUT_PATH,

        index=False,

        encoding="utf-8-sig",

    )

    require(
        len(pd.read_csv(OUTPUT_PATH)) == 120,
        "Family output row count verified",
    )

    require(
        len(pd.read_csv(PAIR_OUTPUT_PATH)) == 396,
        "Pair output row count verified",
    )

    for path, expected_hash in protected_hashes.items():

        require(
            sha256(path) == expected_hash,
            f"Protected input unchanged: {path.name}",
        )

    print(f"[SAVED] {OUTPUT_PATH}")

    print(f"[SAVED] {PAIR_OUTPUT_PATH}")

    heading("FINAL ASSIGNMENT STATUS")

    print(f"Total checks: {len(checks)}")

    print(f"Passed checks: {sum(checks)}")

    print(f"Failed checks: {len(checks) - sum(checks)}")

    print(
        f"Execution time: "
        f"{time.perf_counter() - start:.4f} s"
    )

    print("Proposed query families assigned: Yes")

    print("Conservative split blocks assigned: Yes")

    print("Independent human review: No")

    print("Exhaustive semantic validation: No")

    print("Development/holdout split assigned: No")

    print("Original evaluation modified: No")

    print("Knowledge base modified: No")

    print("Model modified: No")

    print("Index modified: No")

    print(
        "\n[PASS] Proposed query family "
        "assignment completed successfully."
    )


if __name__ == "__main__":
    main()
