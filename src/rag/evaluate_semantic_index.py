import hashlib
import json
import math
import time
from pathlib import Path

import faiss
import numpy as np
import pandas as pd

from sentence_transformers import SentenceTransformer


ROOT = Path(__file__).resolve().parents[2]

DATASET_DIR = (
    ROOT / "knowledge_base"
    / "evaluation" / "frozen_split"
)

DEVELOPMENT_PATH = (
    DATASET_DIR / "development_queries.json"
)

MANIFEST_PATH = (
    DATASET_DIR / "split_manifest.json"
)

KNOWLEDGE_PATH = (
    ROOT / "knowledge_base"
    / "processed" / "knowledge_documents.json"
)

INDEX_DIR = ROOT / "indexes" / "knowledge"

CONFIG_PATH = INDEX_DIR / "config.json"

OUTPUT_DIR = (
    ROOT / "results" / "rag"
    / "development_semantic"
)

EXPECTED_KNOWLEDGE_HASH = (
    "E7E69AA6567B77A00866BB519ADED38EE0"
    "CEDE393DC720ADFBEA1ECD10D81217"
)

TOP_K_VALUES = (1, 3, 5, 10)

checks = []


def heading(title):

    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


def require(condition, message):

    checks.append(bool(condition))

    if not condition:
        raise RuntimeError(message)

    print(f"[PASS] {message}")


def load_json(path):

    return json.loads(
        path.read_text(encoding="utf-8-sig")
    )


def digest(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def dcg(grades):

    return sum(
        (2 ** grade - 1) / math.log2(rank + 2)
        for rank, grade in enumerate(grades)
    )


def calculate_metrics(query, ranking, k):

    top_ids = ranking[:k]

    grades = query["relevance_grades"]

    positives = set(query["relevant_ids"])

    hits = sum(
        doc_id in positives
        for doc_id in top_ids
    )

    judged = sum(
        doc_id in grades
        for doc_id in top_ids
    )

    unjudged = len(top_ids) - judged

    reciprocal_rank = next(
        (
            1.0 / rank
            for rank, doc_id in enumerate(
                top_ids, start=1
            )
            if doc_id in positives
        ),
        0.0,
    )

    retrieved_grades = [
        grades.get(doc_id, 0)
        for doc_id in top_ids
    ]

    ideal_grades = sorted(
        grades.values(),
        reverse=True,
    )[:k]

    ideal_dcg = dcg(ideal_grades)

    hard_negatives = set(
        query["hard_negative_ids"]
    )

    return {
        "query_id": query["query_id"],
        "group": query["group"],
        "difficulty": query["difficulty"],
        "k": k,

        "known_hit": float(hits > 0),

        "known_precision": hits / k,

        "known_recall": hits / len(positives),

        "known_mrr": reciprocal_rank,

        "known_ndcg": (
            dcg(retrieved_grades) / ideal_dcg
            if ideal_dcg > 0
            else 0.0
        ),

        "judged_precision": (
            hits / judged
            if judged > 0
            else np.nan
        ),

        "judged_coverage": judged / k,

        "unjudged_rate": unjudged / k,

        "hard_negative_hits": sum(
            doc_id in hard_negatives
            for doc_id in top_ids
        ),

        "known_positive_hits": hits,

        "judged_documents": judged,

        "unjudged_documents": unjudged,
    }


def summarize_metrics(metrics, columns):

    return (
        metrics
        .groupby(columns, sort=True)
        .agg(
            queries=("query_id", "nunique"),

            known_hit=("known_hit", "mean"),

            known_precision=(
                "known_precision", "mean"
            ),

            known_recall=(
                "known_recall", "mean"
            ),

            known_mrr=("known_mrr", "mean"),

            known_ndcg=("known_ndcg", "mean"),

            judged_precision=(
                "judged_precision", "mean"
            ),

            judged_precision_query_count=(
                "judged_precision", "count"
            ),

            judged_coverage=(
                "judged_coverage", "mean"
            ),

            unjudged_rate=(
                "unjudged_rate", "mean"
            ),

            hard_negative_hits=(
                "hard_negative_hits", "sum"
            ),
        )
        .reset_index()
    )


def main():

    start = time.perf_counter()

    checks.clear()

    heading("Development Semantic Index Evaluation")

    for path in (
        DEVELOPMENT_PATH,
        MANIFEST_PATH,
        KNOWLEDGE_PATH,
        CONFIG_PATH,
    ):

        require(
            path.is_file(),
            f"Required input exists: {path.name}",
        )

    require(
        not OUTPUT_DIR.exists(),
        "Evaluation output does not already exist",
    )

    manifest = load_json(MANIFEST_PATH)

    require(
        digest(DEVELOPMENT_PATH).lower()
        == manifest["output_sha256"][
            "development_queries.json"
        ].lower(),
        "Development dataset hash verified",
    )

    require(
        digest(KNOWLEDGE_PATH).upper()
        == EXPECTED_KNOWLEDGE_HASH,
        "Knowledge base checkpoint verified",
    )

    queries = load_json(DEVELOPMENT_PATH)

    documents = load_json(KNOWLEDGE_PATH)

    require(
        len(queries) == 84,
        "84 development queries loaded",
    )

    require(
        all(
            q["split"] == "development"
            for q in queries
        ),
        "Development-only evaluation",
    )

    require(
        len({
            q["query_id"] for q in queries
        }) == 84,
        "Unique development query IDs",
    )

    in_domain = [
        q for q in queries
        if q["group"] != "out_of_domain"
    ]

    ood = [
        q for q in queries
        if q["group"] == "out_of_domain"
    ]

    require(
        len(in_domain) == 76 and len(ood) == 8,
        "In-domain and OOD counts verified",
    )

    valid_ids = {
        doc["document_id"]
        for doc in documents
    }

    require(
        len(documents) == len(valid_ids) == 44,
        "44 unique knowledge documents",
    )

    heading("Semantic Index Loading")

    config = load_json(CONFIG_PATH)

    index_path = INDEX_DIR / config["index_file"]

    metadata_path = (
        INDEX_DIR / config["metadata_file"]
    )

    require(
        index_path.is_file(),
        "FAISS index exists",
    )

    require(
        metadata_path.is_file(),
        "Index metadata exists",
    )

    require(
        digest(index_path).lower()
        == config["index_sha256"].lower(),
        "FAISS index hash verified",
    )

    require(
        digest(metadata_path).lower()
        == config["metadata_sha256"].lower(),
        "Index metadata hash verified",
    )

    protected_paths = [
        DEVELOPMENT_PATH,
        MANIFEST_PATH,
        KNOWLEDGE_PATH,
        CONFIG_PATH,
        index_path,
        metadata_path,
    ]

    protected_hashes = {
        path: digest(path)
        for path in protected_paths
    }

    index = faiss.read_index(str(index_path))

    metadata = load_json(metadata_path)

    if isinstance(metadata, dict):

        metadata = next(
            (
                metadata[key]
                for key in (
                    "documents",
                    "metadata",
                    "records",
                )
                if isinstance(
                    metadata.get(key), list
                )
            ),
            None,
        )

    require(
        isinstance(metadata, list),
        "Metadata records available",
    )

    require(
        isinstance(index, faiss.IndexFlatIP),
        "IndexFlatIP verified",
    )

    require(
        index.metric_type
        == faiss.METRIC_INNER_PRODUCT,
        "Inner-product metric verified",
    )

    require(
        index.ntotal == len(metadata) == 44,
        "Index and metadata document counts match",
    )

    require(
        index.d == 768,
        "768-dimensional index verified",
    )

    require(
        all(
            item["vector_id"] == position
            for position, item
            in enumerate(metadata)
        ),
        "Metadata vector alignment verified",
    )

    require(
        {
            item["document_id"]
            for item in metadata
        } == valid_ids,
        "Index document IDs match knowledge base",
    )

    vectors = np.asarray(
        [
            index.reconstruct(position)
            for position in range(index.ntotal)
        ],
        dtype=np.float32,
    )

    require(
        np.isfinite(vectors).all(),
        "Index vectors are finite",
    )

    require(
        np.allclose(
            np.linalg.norm(vectors, axis=1),
            1.0,
            atol=1e-4,
        ),
        "Index vectors are normalized",
    )

    heading("Embedding Model Loading")

    model_name = config["embedding_model"]

    query_prefix = config["query_prefix"]

    model = SentenceTransformer(
        model_name,
        device="cpu",
        trust_remote_code=False,
        local_files_only=True,
    )

    require(
        model.get_sentence_embedding_dimension()
        == index.d,
        "Model and index dimensions match",
    )

    print(f"Embedding model: {model_name}")
    print(f"Query prefix: {query_prefix!r}")
    print(f"Index documents: {index.ntotal}")

    def prepare_query(text):

        if not query_prefix:
            return text

        return query_prefix.rstrip() + " " + text

    prepared_queries = [
        prepare_query(q["query"])
        for q in queries
    ]

    token_lengths = [
        len(
            model.tokenizer(
                text,
                truncation=False,
            )["input_ids"]
        )
        for text in prepared_queries
    ]

    require(
        max(token_lengths) <= model.max_seq_length,
        "No query embedding truncation",
    )

    model.encode(
        [prepared_queries[0]],
        normalize_embeddings=True,
        show_progress_bar=False,
    )

    heading("Development Query Retrieval")

    ranking_rows = []

    metric_rows = []

    query_rows = []

    for position, query in enumerate(queries):

        retrieval_start = time.perf_counter()

        embedding = model.encode(
            [prepared_queries[position]],
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )

        embedding = np.ascontiguousarray(
            embedding,
            dtype=np.float32,
        )

        scores, indices = index.search(
            embedding,
            index.ntotal,
        )

        latency_ms = (
            time.perf_counter()
            - retrieval_start
        ) * 1000

        if not np.isfinite(scores).all():
            raise RuntimeError(
                "Non-finite retrieval scores"
            )

        if np.any(indices < 0):
            raise RuntimeError(
                "Invalid FAISS result indices"
            )

        ranking = [
            metadata[int(vector_id)]["document_id"]
            for vector_id in indices[0]
        ]

        if set(ranking) != valid_ids:
            raise RuntimeError(
                "Incomplete or invalid ranking"
            )

        grades = query["relevance_grades"]

        positives = set(query["relevant_ids"])

        is_ood = (
            query["group"] == "out_of_domain"
        )

        first_positive_rank = next(
            (
                rank
                for rank, doc_id
                in enumerate(ranking, start=1)
                if doc_id in positives
            ),
            None,
        )

        query_rows.append({
            "query_id": query["query_id"],
            "query": query["query"],
            "group": query["group"],
            "difficulty": query["difficulty"],
            "is_ood": is_ood,

            "top_document": ranking[0],

            "top_score": float(scores[0][0]),

            "second_score": float(scores[0][1]),

            "score_gap": float(
                scores[0][0] - scores[0][1]
            ),

            "first_known_positive_rank":
                first_positive_rank,

            "known_positive_count":
                len(positives),

            "latency_ms": latency_ms,
        })

        for rank, (doc_id, score) in enumerate(
            zip(ranking, scores[0]),
            start=1,
        ):

            ranking_rows.append({
                "query_id": query["query_id"],
                "group": query["group"],
                "difficulty": query["difficulty"],
                "rank": rank,
                "document_id": doc_id,
                "cosine_similarity": float(score),

                "relevance_grade":
                    grades.get(doc_id),

                "is_judged":
                    doc_id in grades,

                "is_known_positive":
                    doc_id in positives,

                "is_hard_negative":
                    doc_id
                    in query["hard_negative_ids"],
            })

        if not is_ood:

            for k in TOP_K_VALUES:

                metric_rows.append(
                    calculate_metrics(
                        query,
                        ranking,
                        k,
                    )
                )

        print(
            f"[{position + 1:>2}/84] "
            f"{query['query_id']} | "
            f"Top: {ranking[0]} | "
            f"Score: {scores[0][0]:.4f} | "
            f"{latency_ms:.2f} ms"
        )

    rankings = pd.DataFrame(ranking_rows)

    metrics = pd.DataFrame(metric_rows)

    query_summary = pd.DataFrame(query_rows)

    require(
        len(rankings) == 84 * 44,
        "All 3696 ranking records generated",
    )

    require(
        len(metrics) == 76 * len(TOP_K_VALUES),
        "All in-domain metric records generated",
    )

    require(
        len(query_summary) == 84,
        "All query summaries generated",
    )

    require(
        metrics["known_recall"]
        .between(0, 1).all(),
        "Recall values are valid",
    )

    require(
        metrics["known_ndcg"]
        .between(0, 1.000001).all(),
        "nDCG values are valid",
    )

    aggregate = summarize_metrics(
        metrics,
        ["k"],
    )

    by_group = summarize_metrics(
        metrics,
        ["group", "k"],
    )

    by_difficulty = summarize_metrics(
        metrics,
        ["difficulty", "k"],
    )

    heading("Overall Ranking Metrics")

    print(
        aggregate.round(4).to_string(index=False)
    )

    heading("Ranking Metrics by Query Group")

    print(
        by_group[
            by_group["k"] == 5
        ].round(4).to_string(index=False)
    )

    heading("Ranking Metrics by Difficulty")

    print(
        by_difficulty[
            by_difficulty["k"] == 5
        ].round(4).to_string(index=False)
    )

    heading("Out-of-Domain Score Analysis")

    id_scores = query_summary.loc[
        ~query_summary["is_ood"],
        "top_score",
    ]

    ood_scores = query_summary.loc[
        query_summary["is_ood"],
        "top_score",
    ]

    score_summary = (
        query_summary
        .groupby("is_ood")["top_score"]
        .agg(
            ["count", "mean", "std",
             "min", "median", "max"]
        )
        .reset_index()
    )

    print(
        score_summary.round(4).to_string(index=False)
    )

    mean_gap = float(
        id_scores.mean() - ood_scores.mean()
    )

    separation = float(
        id_scores.min() - ood_scores.max()
    )

    print(f"\nMean score gap: {mean_gap:.6f}")

    print(
        f"Strict score separation: "
        f"{separation:.6f}"
    )

    heading("Incomplete Top-5 Retrieval")

    incomplete = metrics[
        (metrics["k"] == 5)
        & (metrics["known_recall"] < 1)
    ].merge(
        query_summary[
            [
                "query_id",
                "query",
                "top_document",
                "top_score",
            ]
        ],
        on="query_id",
    )

    print(
        incomplete[
            [
                "query_id",
                "group",
                "known_recall",
                "known_ndcg",
                "top_document",
            ]
        ].round(4).to_string(index=False)
    )

    print(
        f"\nIncomplete queries: "
        f"{len(incomplete)}/76"
    )

    heading("Retrieval Latency")

    latencies = query_summary["latency_ms"]

    latency_summary = {
        "mean_ms": float(latencies.mean()),
        "median_ms": float(latencies.median()),
        "p95_ms": float(latencies.quantile(0.95)),
        "max_ms": float(latencies.max()),
    }

    for key, value in latency_summary.items():

        print(f"{key}: {value:.4f}")

    heading("Protected Input Verification")

    for path, expected_hash in protected_hashes.items():

        require(
            digest(path) == expected_hash,
            f"Input unchanged: {path.name}",
        )

    heading("Saving Evaluation Results")

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=False,
    )

    output_tables = {
        "full_rankings.csv": rankings,
        "query_metrics.csv": metrics,
        "query_summary.csv": query_summary,
        "aggregate_metrics.csv": aggregate,
        "metrics_by_group.csv": by_group,
        "metrics_by_difficulty.csv": by_difficulty,
        "ood_scores.csv": query_summary[
            query_summary["is_ood"]
        ],
        "score_distribution.csv": score_summary,
        "incomplete_top5.csv": incomplete,
    }

    output_hashes = {}

    for filename, frame in output_tables.items():

        path = OUTPUT_DIR / filename

        frame.to_csv(
            path,
            index=False,
            encoding="utf-8-sig",
        )

        require(
            len(pd.read_csv(path)) == len(frame),
            f"{filename}: row count verified",
        )

        output_hashes[filename] = digest(path)

        print(f"[SAVED] {filename}")

    summary = {
        "evaluation_split": "development",
        "queries": 84,
        "in_domain_queries": 76,
        "ood_queries": 8,
        "embedding_model": model_name,
        "query_prefix": query_prefix,
        "index_documents": 44,
        "embedding_dimension": 768,

        "binary_relevance_threshold": 2,

        "ndcg_gain": "2**grade - 1",

        "label_status": "proposed",

        "label_completeness": "partial",

        "holdout_evaluated": False,

        "mean_ood_score_gap": mean_gap,

        "strict_ood_score_separation": separation,

        "incomplete_top5_queries":
            len(incomplete),

        "latency": latency_summary,

        "input_sha256": {
            str(path.relative_to(ROOT)): value
            for path, value
            in protected_hashes.items()
        },

        "output_sha256": output_hashes,

        "limitations": [
            "Metrics are based on known proposed labels.",
            "Unjudged documents are not confirmed negatives.",
            "Known nDCG uses zero gain for unjudged documents.",
            "Grade 1 receives weak graded gain.",
            "No OOD rejection threshold was applied.",
            "This is a development-only evaluation.",
        ],
    }

    summary_path = OUTPUT_DIR / "summary.json"

    summary_path.write_text(
        json.dumps(
            summary,
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        ),
        encoding="utf-8",
    )

    require(
        load_json(summary_path) == summary,
        "Evaluation summary verified",
    )

    heading("Final Evaluation Status")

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

    print("\nDevelopment evaluated: YES")
    print("Holdout evaluated: NO")
    print("Knowledge base modified: NO")
    print("Index modified: NO")
    print("Frozen dataset modified: NO")
    print("Parameters optimized: NO")

    print(f"\nResults: {OUTPUT_DIR}")

    print(
        "\nDevelopment semantic index "
        "evaluation completed successfully."
    )


if __name__ == "__main__":
    main()