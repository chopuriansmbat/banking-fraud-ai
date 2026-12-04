import argparse
import hashlib
import json
import time
from pathlib import Path

import faiss
import numpy as np
import pandas as pd

from sentence_transformers import (
    SentenceTransformer,
    CrossEncoder,
)

from src.rag.evaluate_semantic_index import (
    calculate_metrics,
)


ROOT = Path(__file__).resolve().parents[2]

INDEX_DIR = ROOT / "indexes/knowledge"

KB_PATH = (
    ROOT / "knowledge_base/processed/knowledge_documents.json"
)

DATASET_DIR = (
    ROOT / "knowledge_base/evaluation/frozen_split"
)

DEV_PATH = DATASET_DIR / "development_queries.json"
MANIFEST_PATH = DATASET_DIR / "split_manifest.json"

BASELINE_DIR = ROOT / "results/rag/development_semantic"
OUTPUT_DIR = ROOT / "results/rag/retriever_v2"

SELECTION_PATH = OUTPUT_DIR / "selection.json"

RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L6-v2"

EXPECTED_KB_HASH = (
    "E7E69AA6567B77A00866BB519ADED38EE0"
    "CEDE393DC720ADFBEA1ECD10D81217"
)

CANDIDATE_K = 10

TOP_K_VALUES = (1, 3, 5, 10)


def heading(title):
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


def require(condition, message):
    if not condition:
        raise RuntimeError(message)

    print(f"[PASS] {message}")


def load_json(path):
    return json.loads(
        Path(path).read_text(encoding="utf-8-sig")
    )


def save_json(path, data):
    Path(path).write_text(
        json.dumps(
            data,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        ) + "\n",
        encoding="utf-8",
    )


def digest(path):
    return hashlib.sha256(
        Path(path).read_bytes()
    ).hexdigest()


class KnowledgeRetrieverV2:

    def __init__(
        self,
        mode="dense",
        threshold=None,
        reranker_model=RERANKER_MODEL,
    ):

        if mode not in {
            "dense", "reranker", "rank_fusion"
        }:
            raise ValueError("Invalid retrieval mode")

        self.mode = mode
        self.threshold = threshold
        self.reranker_model = reranker_model

        self.config_path = INDEX_DIR / "config.json"
        self.config = load_json(self.config_path)

        self.index_path = (
            INDEX_DIR / self.config["index_file"]
        )

        self.metadata_path = (
            INDEX_DIR / self.config["metadata_file"]
        )

        require(
            digest(KB_PATH).upper()
            == EXPECTED_KB_HASH,
            "Knowledge base hash verified",
        )

        require(
            digest(self.index_path).lower()
            == self.config["index_sha256"].lower(),
            "FAISS index hash verified",
        )

        require(
            digest(self.metadata_path).lower()
            == self.config["metadata_sha256"].lower(),
            "Metadata hash verified",
        )

        self.index = faiss.read_index(
            str(self.index_path)
        )

        metadata = load_json(self.metadata_path)

        if isinstance(metadata, dict):

            metadata = next(
                metadata[key]
                for key in (
                    "documents",
                    "metadata",
                    "records",
                )
                if isinstance(metadata.get(key), list)
            )

        self.metadata = metadata

        self.document_ids = [
            item["document_id"]
            for item in metadata
        ]

        self.documents = {
            item["document_id"]: item
            for item in load_json(KB_PATH)
        }

        require(
            len(set(self.document_ids))
            == len(self.document_ids)
            == self.index.ntotal
            == 44,
            "Document count verified",
        )

        require(
            set(self.document_ids)
            == set(self.documents),
            "Document IDs verified",
        )

        require(
            all(
                item["vector_id"] == position
                for position, item in enumerate(
                    self.metadata
                )
            ),
            "Metadata alignment verified",
        )

        require(
            isinstance(
                self.index,
                faiss.IndexFlatIP,
            )
            and self.index.d == 768
            and self.index.metric_type
            == faiss.METRIC_INNER_PRODUCT,
            "Semantic index structure verified",
        )

        self.encoder = SentenceTransformer(
            self.config["embedding_model"],
            device="cpu",
            local_files_only=True,
            trust_remote_code=False,
        )

        self.reranker = None

        if mode != "dense":
            self.load_reranker()

    def load_reranker(self):

        if self.reranker is None:

            self.reranker = CrossEncoder(
                self.reranker_model,
                device="cpu",
                max_length=512,
            )

        return self.reranker

    def dense_search(self, query):

        if not isinstance(query, str):
            raise TypeError("Query must be a string")

        query = query.strip()

        if not query:
            raise ValueError("Empty query")

        prefix = self.config["query_prefix"]

        prepared = (
            prefix.rstrip() + " " + query
            if prefix else query
        )

        tokens = self.encoder.tokenizer(
            prepared,
            truncation=False,
        )["input_ids"]

        if len(tokens) > self.encoder.max_seq_length:
            raise ValueError(
                "Query exceeds embedding token limit"
            )

        vector = self.encoder.encode(
            [prepared],
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )

        vector = np.ascontiguousarray(
            vector,
            dtype=np.float32,
        )

        if not np.isfinite(vector).all():
            raise RuntimeError(
                "Non-finite query embedding"
            )

        scores, positions = self.index.search(
            vector,
            self.index.ntotal,
        )

        if not np.isfinite(scores).all():
            raise RuntimeError(
                "Non-finite retrieval score"
            )

        if np.any(positions < 0):
            raise RuntimeError(
                "Invalid retrieval position"
            )

        ranking = []

        for rank, (score, position) in enumerate(
            zip(scores[0], positions[0]),
            start=1,
        ):

            doc_id = self.document_ids[int(position)]

            ranking.append({
                "document_id": doc_id,
                "dense_score": float(score),
                "dense_rank": rank,
                "reranker_score": None,
                "reranker_rank": None,
                "fusion_score": None,
            })

        if len({
            row["document_id"]
            for row in ranking
        }) != self.index.ntotal:

            raise RuntimeError(
                "Invalid document ranking"
            )

        return ranking

    def rerank(self, query, dense_ranking):

        model = self.load_reranker()

        candidates = [
            dict(row)
            for row in dense_ranking[:CANDIDATE_K]
        ]

        pairs = []

        for candidate in candidates:

            document = self.documents[
                candidate["document_id"]
            ]

            passage = (
                document["title"].strip()
                + "\n\n"
                + document["content"].strip()
            )

            pairs.append((query, passage))

        scores = np.asarray(
            model.predict(
                pairs,
                batch_size=8,
                show_progress_bar=False,
            )
        ).reshape(-1)

        if (
            len(scores) != len(candidates)
            or not np.isfinite(scores).all()
        ):
            raise RuntimeError(
                "Invalid reranker output"
            )

        for candidate, score in zip(
            candidates,
            scores,
        ):
            candidate["reranker_score"] = float(score)

        reranked = sorted(
            candidates,
            key=lambda row: (
                -row["reranker_score"],
                row["dense_rank"],
            ),
        )

        for rank, row in enumerate(
            reranked,
            start=1,
        ):

            row["reranker_rank"] = rank

            row["fusion_score"] = (
                1.0 / (60 + row["dense_rank"])
                + 1.0 / (60 + rank)
            )

        fused = sorted(
            reranked,
            key=lambda row: (
                -row["fusion_score"],
                row["dense_rank"],
            ),
        )

        remainder = [
            dict(row)
            for row in dense_ranking[CANDIDATE_K:]
        ]

        return {
            "reranker": reranked + remainder,
            "rank_fusion": fused + remainder,
        }

    def retrieve(self, query, top_k=5):

        if not isinstance(top_k, int):
            raise TypeError("top_k must be an integer")

        if not 1 <= top_k <= CANDIDATE_K:
            raise ValueError(
                "top_k must be between 1 and 10"
            )

        start = time.perf_counter()

        dense = self.dense_search(query)

        top_score = dense[0]["dense_score"]

        accepted = (
            self.threshold is None
            or top_score >= self.threshold
        )

        result = {
            "query": query,
            "retrieval_mode": self.mode,
            "accepted": accepted,
            "top_dense_score": top_score,
            "relevance_threshold": self.threshold,
            "documents": [],
        }

        if not accepted:

            result["rejection_reason"] = (
                "Top semantic score below "
                "development-calibrated threshold"
            )

        else:

            ranking = dense

            if self.mode != "dense":

                ranking = self.rerank(
                    query,
                    dense,
                )[self.mode]

            for rank, item in enumerate(
                ranking[:top_k],
                start=1,
            ):

                result["documents"].append({
                    **item,
                    "rank": rank,
                    "document": dict(
                        self.documents[
                            item["document_id"]
                        ]
                    ),
                })

        result["latency_ms"] = (
            time.perf_counter() - start
        ) * 1000

        return result

    @classmethod
    def from_selection(cls):

        selection = load_json(SELECTION_PATH)

        for relative_path, expected_hash in (
            selection["input_sha256"].items()
        ):

            if (
                digest(ROOT / Path(relative_path.replace("\\", "/")))
                != expected_hash
            ):

                raise RuntimeError(
                    f"Selection input changed: "
                    f"{relative_path}"
                )

        return cls(
            mode=selection["selected_mode"],
            threshold=selection["relevance_threshold"],
            reranker_model=selection["reranker_model"],
        )


def evaluate_ranking(
    query,
    ranking,
    mode,
    metric_rows,
    ranking_rows,
):

    document_ids = [
        row["document_id"]
        for row in ranking
    ]

    if query["group"] != "out_of_domain":

        for k in TOP_K_VALUES:

            metrics = calculate_metrics(
                query,
                document_ids,
                k,
            )

            metrics["mode"] = mode

            metric_rows.append(metrics)

    for rank, row in enumerate(
        ranking[:CANDIDATE_K],
        start=1,
    ):

        ranking_rows.append({
            "mode": mode,
            "query_id": query["query_id"],
            "group": query["group"],
            "rank": rank,
            **row,
            "relevance_grade":
                query["relevance_grades"].get(
                    row["document_id"]
                ),
        })


def summarize_modes(metrics):

    summaries = []

    for mode, frame in metrics.groupby(
        "mode",
        sort=False,
    ):

        top1 = frame[frame["k"] == 1]
        top3 = frame[frame["k"] == 3]
        top5 = frame[frame["k"] == 5]

        combined = top5[
            top5["group"] == "combined"
        ]

        summaries.append({
            "mode": mode,

            "hit_at_1": float(
                top1["known_hit"].mean()
            ),

            "hit_at_3": float(
                top3["known_hit"].mean()
            ),

            "recall_at_5": float(
                top5["known_recall"].mean()
            ),

            "mrr_at_5": float(
                top5["known_mrr"].mean()
            ),

            "ndcg_at_5": float(
                top5["known_ndcg"].mean()
            ),

            "combined_recall_at_5": float(
                combined["known_recall"].mean()
            ),

            "unjudged_rate_at_5": float(
                top5["unjudged_rate"].mean()
            ),

            "incomplete_top5": int(
                (top5["known_recall"] < 1).sum()
            ),

            "hard_negative_hits_at_5": int(
                top5["hard_negative_hits"].sum()
            ),
        })

    return summaries


def select_mode(summaries):

    baseline = next(
        row for row in summaries
        if row["mode"] == "dense"
    )

    def objective(row):

        return (
            0.6 * row["ndcg_at_5"]
            + 0.4 * row["combined_recall_at_5"]
        )

    accepted = [baseline]

    for row in summaries:

        if row["mode"] == "dense":
            continue

        improves_objective = (
            objective(row)
            >= objective(baseline) + 0.005
        )

        preserves_hit = (
            row["hit_at_3"]
            >= baseline["hit_at_3"] - 0.02
        )

        preserves_recall = (
            row["recall_at_5"]
            >= baseline["recall_at_5"] - 0.02
        )

        preserves_ndcg = (
            row["ndcg_at_5"]
            >= baseline["ndcg_at_5"] - 0.01
        )

        preserves_combined = (
            row["combined_recall_at_5"]
            >= baseline["combined_recall_at_5"]
            - 0.01
        )

        if all([
            improves_objective,
            preserves_hit,
            preserves_recall,
            preserves_ndcg,
            preserves_combined,
        ]):

            accepted.append(row)

    return max(
        accepted,
        key=lambda row: (
            objective(row),
            row["recall_at_5"],
        ),
    )


def calibrate_threshold(score_frame):

    in_domain = score_frame.loc[
        ~score_frame["is_ood"],
        "top_dense_score",
    ]

    out_of_domain = score_frame.loc[
        score_frame["is_ood"],
        "top_dense_score",
    ]

    minimum_id = float(in_domain.min())
    maximum_ood = float(out_of_domain.max())

    separation = minimum_id - maximum_ood

    # Avoid relying on an extremely narrow
    # separation between development samples.

    if separation >= 0.02:

        threshold = (
            minimum_id + maximum_ood
        ) / 2

        policy = "midpoint_with_clear_separation"

    else:

        threshold = minimum_id - 0.01

        policy = "conservative_id_preservation"

    accepted = (
        score_frame["top_dense_score"]
        >= threshold
    )

    is_ood = score_frame["is_ood"]

    id_accepted = int(
        (accepted & ~is_ood).sum()
    )

    id_rejected = int(
        (~accepted & ~is_ood).sum()
    )

    ood_accepted = int(
        (accepted & is_ood).sum()
    )

    ood_rejected = int(
        (~accepted & is_ood).sum()
    )

    statistics = {
        "threshold": threshold,
        "policy": policy,
        "minimum_in_domain_score": minimum_id,
        "maximum_ood_score": maximum_ood,
        "strict_separation": separation,

        "in_domain_accepted": id_accepted,
        "in_domain_rejected": id_rejected,

        "ood_accepted": ood_accepted,
        "ood_rejected": ood_rejected,

        "in_domain_acceptance_rate":
            id_accepted / len(in_domain),

        "ood_rejection_rate":
            ood_rejected / len(out_of_domain),
    }

    score_frame["accepted"] = accepted

    return threshold, statistics


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--dense-only",
        action="store_true",
        help="Skip cross-encoder evaluation",
    )

    args = parser.parse_args()

    start = time.perf_counter()

    heading("Knowledge Retriever V2 Evaluation")

    require(
        not OUTPUT_DIR.exists(),
        "Output directory does not already exist",
    )

    manifest = load_json(MANIFEST_PATH)

    require(
        digest(DEV_PATH).lower()
        == manifest["output_sha256"][
            "development_queries.json"
        ].lower(),
        "Frozen development dataset verified",
    )

    queries = load_json(DEV_PATH)

    require(
        len(queries) == 84
        and all(
            q["split"] == "development"
            for q in queries
        ),
        "Development-only evaluation",
    )

    require(
        sum(
            q["group"] == "out_of_domain"
            for q in queries
        ) == 8,
        "Expected OOD query count verified",
    )

    heading("Loading Semantic Retriever")

    retriever = KnowledgeRetrieverV2()

    protected_paths = [
        KB_PATH,
        DEV_PATH,
        MANIFEST_PATH,
        retriever.config_path,
        retriever.index_path,
        retriever.metadata_path,
    ]

    protected_hashes = {
        path: digest(path)
        for path in protected_paths
    }

    if not args.dense_only:

        heading("Loading Cross-Encoder Reranker")

        print(f"Model: {RERANKER_MODEL}")

        retriever.load_reranker()

    modes = ["dense"]

    if not args.dense_only:

        modes.extend([
            "reranker",
            "rank_fusion",
        ])

    heading("Comparative Retrieval Evaluation")

    metric_rows = []
    ranking_rows = []
    score_rows = []
    latency_rows = []

    for position, query in enumerate(
        queries,
        start=1,
    ):

        dense_start = time.perf_counter()

        dense = retriever.dense_search(
            query["query"]
        )

        dense_ms = (
            time.perf_counter() - dense_start
        ) * 1000

        rankings = {"dense": dense}

        rerank_ms = 0.0

        if not args.dense_only:

            rerank_start = time.perf_counter()

            rankings.update(
                retriever.rerank(
                    query["query"],
                    dense,
                )
            )

            rerank_ms = (
                time.perf_counter()
                - rerank_start
            ) * 1000

        score_rows.append({
            "query_id": query["query_id"],
            "group": query["group"],

            "is_ood":
                query["group"] == "out_of_domain",

            "top_dense_score":
                dense[0]["dense_score"],
        })

        for mode, ranking in rankings.items():

            evaluate_ranking(
                query,
                ranking,
                mode,
                metric_rows,
                ranking_rows,
            )

            latency_rows.append({
                "query_id": query["query_id"],
                "mode": mode,

                "latency_ms": (
                    dense_ms
                    if mode == "dense"
                    else dense_ms + rerank_ms
                ),
            })

        if (
            position % 10 == 0
            or position == len(queries)
        ):

            print(
                f"Evaluated queries: "
                f"{position}/{len(queries)}"
            )

    metrics = pd.DataFrame(metric_rows)
    rankings = pd.DataFrame(ranking_rows)
    scores = pd.DataFrame(score_rows)
    latencies = pd.DataFrame(latency_rows)

    require(
        len(metrics)
        == 76 * len(TOP_K_VALUES) * len(modes),
        "Complete ranking metrics generated",
    )

    require(
        len(rankings)
        == 84 * CANDIDATE_K * len(modes),
        "Complete top-10 rankings generated",
    )

    summaries = summarize_modes(metrics)

    baseline = next(
        row for row in summaries
        if row["mode"] == "dense"
    )

    baseline_metrics_path = (
        BASELINE_DIR / "aggregate_metrics.csv"
    )

    baseline_summary = load_json(
        BASELINE_DIR / "summary.json"
    )

    require(
        digest(baseline_metrics_path).lower()
        == baseline_summary["output_sha256"][
            "aggregate_metrics.csv"
        ].lower(),
        "Baseline metrics hash verified",
    )

    saved_baseline = pd.read_csv(
        baseline_metrics_path
    )

    saved_top5 = saved_baseline.loc[
        saved_baseline["k"] == 5
    ].iloc[0]

    require(
        abs(
            baseline["recall_at_5"]
            - saved_top5["known_recall"]
        ) <= 0.005

        and abs(
            baseline["ndcg_at_5"]
            - saved_top5["known_ndcg"]
        ) <= 0.005,

        "Semantic baseline reproduced",
    )

    comparison = pd.DataFrame(summaries)

    heading("Retrieval Mode Comparison")

    print(
        comparison.round(6).to_string(
            index=False
        )
    )

    selected = select_mode(summaries)

    heading("Selected Retrieval Mode")

    print(f"Selected mode: {selected['mode']}")

    for metric in (
        "hit_at_3",
        "recall_at_5",
        "ndcg_at_5",
        "combined_recall_at_5",
    ):

        print(
            f"{metric}: "
            f"{baseline[metric]:.6f} -> "
            f"{selected[metric]:.6f}"
        )

    heading("Query Relevance Filtering")

    threshold, filter_statistics = (
        calibrate_threshold(scores)
    )

    for key, value in filter_statistics.items():

        print(f"{key}: {value}")

    require(
        filter_statistics["in_domain_rejected"] == 0,
        "No development in-domain queries rejected",
    )

    heading("Latency Comparison")

    latency_summary = (
        latencies
        .groupby("mode")["latency_ms"]
        .agg(
            mean_ms="mean",
            median_ms="median",
            p95_ms=lambda x: x.quantile(0.95),
            max_ms="max",
        )
        .reset_index()
    )

    print(
        latency_summary.round(4).to_string(
            index=False
        )
    )

    heading("Protected Input Verification")

    for path, expected_hash in protected_hashes.items():

        require(
            digest(path) == expected_hash,
            f"Unchanged: {path.name}",
        )

    heading("Saving Retrieval Evaluation")

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=False,
    )

    tables = {
        "comparison.csv": comparison,
        "query_metrics.csv": metrics,
        "top10_rankings.csv": rankings,
        "relevance_filter_results.csv": scores,
        "latency_comparison.csv": latency_summary,
    }

    for filename, frame in tables.items():

        frame.to_csv(
            OUTPUT_DIR / filename,
            index=False,
            encoding="utf-8-sig",
        )

        print(f"[SAVED] {filename}")

    selection = {
        "selected_mode": selected["mode"],
        "evaluation_split": "development",
        "reranker_model": RERANKER_MODEL,
        "reranker_evaluated": not args.dense_only,
        "candidate_k": CANDIDATE_K,
        "relevance_threshold": threshold,
        "filter_statistics": filter_statistics,
        "baseline_metrics": baseline,
        "selected_metrics": selected,

        "selection_policy": {
            "objective":
                "0.6 * known_ndcg_at_5 + "
                "0.4 * combined_known_recall_at_5",

            "minimum_objective_improvement": 0.005,
            "maximum_hit_at_3_drop": 0.02,
            "maximum_recall_at_5_drop": 0.02,
            "maximum_ndcg_at_5_drop": 0.01,
            "maximum_combined_recall_drop": 0.01,
        },

        "input_sha256": {
            str(path.relative_to(ROOT)): value
            for path, value in protected_hashes.items()
        },

        "label_status": "proposed",
        "label_completeness": "partial",
        "holdout_evaluated": False,

        "limitations": [
            "Known-label metrics are not exhaustive.",
            "Reranker scores are not fraud probabilities.",
            "Relevance threshold is development-calibrated.",
            "Query acceptance does not verify every document.",
            "Ranking metrics are calculated before filtering.",
        ],
    }

    save_json(
        SELECTION_PATH,
        selection,
    )

    require(
        load_json(SELECTION_PATH) == selection,
        "Retrieval selection saved and verified",
    )

    heading("Final Retrieval Status")

    print(f"Selected mode: {selected['mode']}")
    print(f"Relevance threshold: {threshold:.6f}")
    print(f"Reranker evaluated: {not args.dense_only}")
    print("Development evaluated: YES")
    print("Holdout evaluated: NO")
    print("Knowledge base modified: NO")
    print("Original index modified: NO")
    print("Runtime hybrid integration: PENDING")

    print(
        f"Execution time: "
        f"{time.perf_counter() - start:.4f} s"
    )

    print(f"\nResults: {OUTPUT_DIR}")

    print(
        "\nKnowledge Retriever V2 "
        "evaluation completed successfully."
    )


if __name__ == "__main__":
    main()