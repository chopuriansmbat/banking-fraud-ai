
import json
import time
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

from src.rag.generate_source_queries import (
    EVALUATION_DIR,
    DESIGN_PATH,
    ORIGINAL_PATH,
    KNOWLEDGE_PATH,
    EXPECTED_HASHES,
    heading,
    require,
    sha256,
    load_json,
    normalize,
    checks,
)


ROOT = Path(__file__).resolve().parents[2]

AUDIT_DIR = ROOT / "results" / "rag" / "evaluation_audit"

EXPANDED_AUDIT_PATH = (
    AUDIT_DIR / "relevance_matrix_expanded.csv"
)

QUERY_PATHS = [
    ORIGINAL_PATH,
    EVALUATION_DIR / "source_queries.json",
    EVALUATION_DIR / "project_queries.json",
    EVALUATION_DIR / "combined_queries.json",
    EVALUATION_DIR / "ood_queries.json",
]

OUTPUT_DIR = AUDIT_DIR / "query_family_review"

MODEL_NAME = "BAAI/bge-base-en-v1.5"

EXPECTED_DIMENSION = 768

BATCH_SIZE = 8

HIGH_SIMILARITY = 0.85
MEDIUM_SIMILARITY = 0.75

TOP_NEIGHBORS = 5


def load_original_grades():

    audit = pd.read_csv(EXPANDED_AUDIT_PATH)

    require(
        len(audit) == 1584,
        "Expanded relevance matrix size verified",
    )

    require(
        not audit.duplicated(
            ["query_id", "document_id"]
        ).any(),
        "Expanded relevance pairs are unique",
    )

    assessed = audit[
        audit["proposed_grade"].notna()
    ].copy()

    require(
        len(assessed) == 75,
        "Proposed original assessments verified",
    )

    require(
        assessed["proposed_grade"].isin(
            [0, 1, 2, 3]
        ).all(),
        "Original proposed grades are valid",
    )

    grades = {}

    for row in assessed.itertuples(index=False):

        grades.setdefault(
            row.query_id, {}
        )[row.document_id] = int(
            row.proposed_grade
        )

    return grades


def load_queries():

    original_grades = load_original_grades()

    queries = []

    for path in QUERY_PATHS:

        records = load_json(path)

        for record in records:

            query = dict(record)

            if path == ORIGINAL_PATH:

                query["origin"] = "original"

                query["query_family"] = None

                query["difficulty"] = None

                query["topic"] = None

                query["relevance_grades"] = (
                    original_grades.get(
                        query["query_id"], {}
                    )
                )

                query["original_relevant_ids"] = (
                    list(query["relevant_ids"])
                )

                query["relevant_ids"] = sorted(
                    doc_id
                    for doc_id, grade
                    in query["relevance_grades"].items()
                    if grade >= 2
                )

                query["expected_behavior"] = (
                    "abstain"
                    if query["group"] == "out_of_domain"
                    else "retrieve"
                )

                query["label_status"] = "proposed"

                query["label_completeness"] = "partial"

            query["split"] = None

            queries.append(query)

    return sorted(
        queries,
        key=lambda q: q["query_id"],
    )


def validate_queries(queries, design, documents):

    heading("QUERY COLLECTION VALIDATION")

    require(
        len(queries) == 120,
        "Expected query count",
    )

    require(
        len({
            q["query_id"] for q in queries
        }) == 120,
        "Unique query IDs",
    )

    require(
        {q["query_id"] for q in queries}
        == {
            f"Q-{i:03d}"
            for i in range(1, 121)
        },
        "Complete query ID sequence",
    )

    require(
        len({
            normalize(q["query"])
            for q in queries
        }) == 120,
        "No exact query duplicates",
    )

    require(
        sum(
            q["origin"] == "original"
            for q in queries
        ) == 36,
        "Original query count verified",
    )

    require(
        sum(
            q["origin"] == "new"
            for q in queries
        ) == 84,
        "New query count verified",
    )

    group_counts = Counter(
        q["group"] for q in queries
    )

    require(
        all(
            group_counts[group] == config["total"]
            for group, config
            in design["groups"].items()
        ),
        "Dataset group targets verified",
    )

    document_ids = {
        doc["document_id"]
        for doc in documents
    }

    require(
        len(document_ids) == 44,
        "Knowledge document count verified",
    )

    require(
        all(
            set(q["relevance_grades"])
            .issubset(document_ids)
            for q in queries
        ),
        "All proposed document IDs are valid",
    )

    require(
        all(
            type(grade) is int
            and 0 <= grade <= 3
            for q in queries
            for grade in q["relevance_grades"].values()
        ),
        "All proposed relevance grades are valid",
    )

    require(
        all(
            q["relevant_ids"] == sorted(
                doc_id
                for doc_id, grade
                in q["relevance_grades"].items()
                if grade >= 2
            )
            for q in queries
        ),
        "Binary and graded relevance are consistent",
    )

    require(
        sum(
            len(q["relevance_grades"])
            for q in queries
        ) == 272,
        "Total proposed assessment count verified",
    )

    require(
        sum(
            len(q["relevant_ids"])
            for q in queries
        ) == 241,
        "Total proposed positive labels verified",
    )

    covered_documents = {
        doc_id
        for q in queries
        for doc_id in q["relevant_ids"]
    }

    require(
        covered_documents == document_ids,
        "All documents have proposed coverage",
    )

    require(
        all(
            q["split"] is None
            for q in queries
        ),
        "No premature split assignments",
    )


def create_embeddings(queries):

    heading("QUERY EMBEDDING GENERATION")

    start = time.perf_counter()

    model = SentenceTransformer(
        MODEL_NAME,
        device="cpu",
        trust_remote_code=False,
        local_files_only=True,
    )

    model.eval()

    print(f"Model: {MODEL_NAME}")
    print("Device: CPU")

    print(
        f"Model loading time: "
        f"{time.perf_counter() - start:.4f} s"
    )

    texts = [
        q["query"]
        for q in queries
    ]

    token_lengths = [
        len(
            model.tokenizer(
                text,
                truncation=False,
                add_special_tokens=True,
            )["input_ids"]
        )
        for text in texts
    ]

    require(
        max(token_lengths) <= model.max_seq_length,
        "No query requires token truncation",
    )

    start = time.perf_counter()

    embeddings = model.encode(
        texts,
        batch_size=BATCH_SIZE,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=True,
    ).astype(np.float32)

    require(
        embeddings.shape == (
            120, EXPECTED_DIMENSION
        ),
        "Expected embedding matrix shape",
    )

    require(
        np.isfinite(embeddings).all(),
        "All embeddings contain finite values",
    )

    require(
        np.allclose(
            np.linalg.norm(
                embeddings, axis=1
            ),
            1.0,
            atol=1e-5,
        ),
        "Embedding normalization verified",
    )

    print(
        f"Embedding shape: {embeddings.shape}"
    )

    print(
        f"Maximum query tokens: "
        f"{max(token_lengths)}"
    )

    print(
        f"Encoding time: "
        f"{time.perf_counter() - start:.4f} s"
    )

    return embeddings


def calculate_similarity(embeddings):

    heading("COSINE SIMILARITY ANALYSIS")

    similarity = np.clip(
        embeddings @ embeddings.T,
        -1.0,
        1.0,
    )

    require(
        similarity.shape == (120, 120),
        "Expected similarity matrix shape",
    )

    require(
        np.allclose(
            similarity,
            similarity.T,
            atol=1e-6,
        ),
        "Similarity matrix is symmetric",
    )

    require(
        np.allclose(
            np.diag(similarity),
            1.0,
            atol=1e-5,
        ),
        "Self-similarity verified",
    )

    require(
        np.isfinite(similarity).all(),
        "All similarity values are finite",
    )

    return similarity


def build_pair_record(
    query_a,
    query_b,
    similarity,
):

    labels_a = set(
        query_a["relevant_ids"]
    )

    labels_b = set(
        query_b["relevant_ids"]
    )

    shared_labels = labels_a & labels_b

    union_labels = labels_a | labels_b

    label_jaccard = (
        len(shared_labels) / len(union_labels)
        if union_labels
        else None
    )

    family_a = query_a.get("query_family")

    family_b = query_b.get("query_family")

    same_family = bool(
        family_a
        and family_b
        and family_a == family_b
    )

    original_new_pair = (
        query_a["origin"]
        != query_b["origin"]
    )

    both_ood = (
        query_a["group"] == "out_of_domain"
        and query_b["group"] == "out_of_domain"
    )

    identical_positive_labels = bool(
        labels_a
        and labels_a == labels_b
    )

    if same_family:

        review_priority = "HIGH"

        reason = "Existing family match"

    elif similarity >= HIGH_SIMILARITY:

        review_priority = "HIGH"

        reason = "High semantic similarity"

    elif (
        similarity >= MEDIUM_SIMILARITY
        and identical_positive_labels
    ):

        review_priority = "HIGH"

        reason = (
            "Semantic similarity and "
            "identical positive labels"
        )

    elif similarity >= MEDIUM_SIMILARITY:

        review_priority = "MEDIUM"

        reason = "Moderate semantic similarity"

    elif identical_positive_labels:

        review_priority = "MEDIUM"

        reason = "Identical positive labels"

    else:

        review_priority = "LOW"

        reason = "No strong automatic review signal"

    return {
        "query_id_a": query_a["query_id"],
        "query_id_b": query_b["query_id"],
        "query_a": query_a["query"],
        "query_b": query_b["query"],
        "group_a": query_a["group"],
        "group_b": query_b["group"],
        "origin_a": query_a["origin"],
        "origin_b": query_b["origin"],
        "family_a": family_a,
        "family_b": family_b,
        "cosine_similarity": float(similarity),
        "shared_positive_labels": ", ".join(
            sorted(shared_labels)
        ),
        "shared_label_count": len(shared_labels),
        "label_jaccard": label_jaccard,
        "identical_positive_labels": (
            identical_positive_labels
        ),
        "same_existing_family": same_family,
        "original_new_pair": original_new_pair,
        "both_ood": both_ood,
        "review_priority": review_priority,
        "review_reason": reason,
        "review_decision": "PENDING",
    }


def build_pairwise_review(
    queries,
    similarity,
):

    rows = []

    for i, j in combinations(
        range(len(queries)), 2
    ):

        rows.append(
            build_pair_record(
                queries[i],
                queries[j],
                similarity[i, j],
            )
        )

    pairs = pd.DataFrame(rows)

    require(
        len(pairs) == 7140,
        "All unique query pairs included",
    )

    require(
        not pairs.duplicated(
            ["query_id_a", "query_id_b"]
        ).any(),
        "No duplicate comparison pairs",
    )

    require(
        (
            pairs["query_id_a"]
            != pairs["query_id_b"]
        ).all(),
        "No self-comparison pairs",
    )

    pairs = pairs.sort_values(
        "cosine_similarity",
        ascending=False,
    ).reset_index(drop=True)

    return pairs


def build_nearest_neighbors(
    queries,
    similarity,
):

    rows = []

    for i, query in enumerate(queries):

        ranked_indices = [
            int(j)
            for j in np.argsort(
                -similarity[i],
                kind="stable",
            )
            if j != i
        ][:TOP_NEIGHBORS]

        for rank, j in enumerate(
            ranked_indices, start=1
        ):

            neighbor = queries[j]

            rows.append({
                "query_id": query["query_id"],
                "query": query["query"],
                "origin": query["origin"],
                "rank": rank,
                "neighbor_id": neighbor["query_id"],
                "neighbor_query": neighbor["query"],
                "neighbor_origin": neighbor["origin"],
                "cosine_similarity": float(
                    similarity[i, j]
                ),
            })

    neighbors = pd.DataFrame(rows)

    require(
        len(neighbors) == 600,
        "Five nearest neighbors per query",
    )

    require(
        (
            neighbors["query_id"]
            != neighbors["neighbor_id"]
        ).all(),
        "Nearest neighbor self-matches excluded",
    )

    return neighbors


def build_family_inventory(queries):

    rows = []

    for query in queries:

        rows.append({
            "query_id": query["query_id"],
            "group": query["group"],
            "origin": query["origin"],
            "query": query["query"],
            "topic": query.get("topic"),
            "difficulty": query.get("difficulty"),
            "existing_family": query.get(
                "query_family"
            ),
            "positive_labels": ", ".join(
                query["relevant_ids"]
            ),
            "development_required": (
                query["origin"] == "original"
            ),
            "proposed_family": None,
            "review_status": "PENDING",
            "split": None,
        })

    inventory = pd.DataFrame(rows)

    require(
        len(inventory) == 120,
        "Family inventory includes all queries",
    )

    require(
        inventory["proposed_family"].isna().all(),
        "No automatic family assignments",
    )

    return inventory


def save_results(
    queries,
    similarity,
    pairs,
    neighbors,
    inventory,
    protected_hashes,
):

    heading("SAVING QUERY FAMILY REVIEW")

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=False,
    )

    query_ids = [
        q["query_id"]
        for q in queries
    ]

    matrix = pd.DataFrame(
        similarity,
        index=query_ids,
        columns=query_ids,
    )

    matrix.index.name = "query_id"

    candidates = pairs[
        pairs["review_priority"].isin(
            ["HIGH", "MEDIUM"]
        )
    ].copy()

    original_new_candidates = candidates[
        candidates["original_new_pair"]
    ].copy()

    original_new_candidates = (
        original_new_candidates.sort_values(
            "cosine_similarity",
            ascending=False,
        )
    )

    outputs = {
        "query_similarity_matrix.csv": matrix,
        "all_query_pairs.csv": pairs,
        "semantic_review_candidates.csv": candidates,
        "original_new_candidates.csv": (
            original_new_candidates
        ),
        "nearest_query_neighbors.csv": neighbors,
        "query_family_inventory.csv": inventory,
    }

    for filename, dataframe in outputs.items():

        path = OUTPUT_DIR / filename

        dataframe.to_csv(
            path,
            index=(
                filename
                == "query_similarity_matrix.csv"
            ),
            encoding="utf-8-sig",
        )

        require(
            len(pd.read_csv(path)) == len(dataframe),
            f"Saved row count verified: {filename}",
        )

        print(f"[SAVED] {filename}")

    for path, expected_hash in (
        protected_hashes.items()
    ):

        require(
            sha256(path) == expected_hash,
            f"Protected input unchanged: {path.name}",
        )

    return candidates, original_new_candidates


def main():

    start = time.perf_counter()

    checks.clear()

    heading("QUERY FAMILY AND SEMANTIC REVIEW")

    protected_hashes = dict(EXPECTED_HASHES)

    for path in [
        *QUERY_PATHS,
        EXPANDED_AUDIT_PATH,
    ]:

        require(
            path.is_file(),
            f"Input exists: {path.name}",
        )

        if path not in protected_hashes:

            protected_hashes[path] = sha256(path)

    for path, expected_hash in (
        protected_hashes.items()
    ):

        require(
            path.is_file(),
            f"Protected input exists: {path.name}",
        )

        require(
            sha256(path) == expected_hash,
            f"Input integrity verified: {path.name}",
        )

    require(
        not OUTPUT_DIR.exists(),
        "Review output directory does not exist",
    )

    design = load_json(DESIGN_PATH)

    documents = load_json(KNOWLEDGE_PATH)

    queries = load_queries()

    validate_queries(
        queries,
        design,
        documents,
    )

    embeddings = create_embeddings(queries)

    similarity = calculate_similarity(
        embeddings
    )

    pairs = build_pairwise_review(
        queries,
        similarity,
    )

    neighbors = build_nearest_neighbors(
        queries,
        similarity,
    )

    inventory = build_family_inventory(
        queries
    )

    heading("SIMILARITY DISTRIBUTION")

    scores = pairs["cosine_similarity"]

    print(f"Minimum: {scores.min():.6f}")
    print(f"Maximum: {scores.max():.6f}")
    print(f"Mean: {scores.mean():.6f}")
    print(f"Median: {scores.median():.6f}")
    print(f"P95: {scores.quantile(0.95):.6f}")

    print(
        f"Pairs >= 0.85: "
        f"{(scores >= HIGH_SIMILARITY).sum()}"
    )

    print(
        f"Pairs >= 0.75: "
        f"{(scores >= MEDIUM_SIMILARITY).sum()}"
    )

    heading("REVIEW PRIORITY DISTRIBUTION")

    print(
        pairs["review_priority"]
        .value_counts()
        .to_string()
    )

    heading("TOP 30 SEMANTICALLY SIMILAR PAIRS")

    print(
        pairs[
            [
                "query_id_a",
                "query_id_b",
                "cosine_similarity",
                "shared_label_count",
                "original_new_pair",
                "review_priority",
            ]
        ]
        .head(30)
        .to_string(index=False)
    )

    heading("TOP 30 ORIGINAL-NEW QUERY PAIRS")

    print(
        pairs[
            pairs["original_new_pair"]
        ][
            [
                "query_id_a",
                "query_id_b",
                "cosine_similarity",
                "shared_label_count",
                "review_priority",
            ]
        ]
        .head(30)
        .to_string(index=False)
    )

    heading("DIFFICULTY DISTRIBUTION")

    print(
        inventory["difficulty"]
        .fillna("unassigned")
        .value_counts()
        .to_string()
    )

    candidates, original_new = save_results(
        queries,
        similarity,
        pairs,
        neighbors,
        inventory,
        protected_hashes,
    )

    heading("FINAL REVIEW STATUS")

    print(f"Total queries: {len(queries)}")
    print(f"Total query pairs: {len(pairs)}")

    print(
        f"High priority pairs: "
        f"{(pairs['review_priority'] == 'HIGH').sum()}"
    )

    print(
        f"Medium priority pairs: "
        f"{(pairs['review_priority'] == 'MEDIUM').sum()}"
    )

    print(
        f"Review candidates: {len(candidates)}"
    )

    print(
        f"Original-new review candidates: "
        f"{len(original_new)}"
    )

    print(
        f"Existing family matches: "
        f"{pairs['same_existing_family'].sum()}"
    )

    print(
        f"Identical positive label pairs: "
        f"{pairs['identical_positive_labels'].sum()}"
    )

    print(f"Nearest neighbor records: {len(neighbors)}")

    print("Proposed relevance assessments: 272")
    print("Proposed positive labels: 241")
    print("Unassessed document pairs: 5008")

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

    print("Original evaluation modified: No")
    print("Generated queries modified: No")
    print("Knowledge base modified: No")
    print("Model modified: No")
    print("Index modified: No")
    print("Final query families assigned: No")
    print("Semantic review completed: No")
    print("Development/holdout split assigned: No")

    print(
        "\n[PASS] Query family review "
        "candidates generated successfully."
    )


if __name__ == "__main__":
    main()
