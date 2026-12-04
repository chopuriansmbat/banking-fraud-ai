import hashlib
import json
import shutil
import time
from pathlib import Path

import faiss
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

from src.rag.evaluate_semantic_index import calculate_metrics


ROOT = Path(__file__).resolve().parents[2]

KB_PATH = (
    ROOT / "knowledge_base/processed/knowledge_documents.json"
)

DATASET_DIR = (
    ROOT / "knowledge_base/evaluation/frozen_split"
)

DEV_PATH = DATASET_DIR / "development_queries.json"
MANIFEST_PATH = DATASET_DIR / "split_manifest.json"

INDEX_DIR = ROOT / "indexes/knowledge"
CONFIG_PATH = INDEX_DIR / "config.json"

BASELINE_DIR = ROOT / "results/rag/development_semantic"

OUTPUT_DIR = ROOT / "results/rag/embedding_optimization"
OPTIMIZED_INDEX = ROOT / "indexes/knowledge_optimized"

MODEL_NAME = "BAAI/bge-base-en-v1.5"

EXPECTED_KB_HASH = (
    "E7E69AA6567B77A00866BB519ADED38EE0"
    "CEDE393DC720ADFBEA1ECD10D81217"
)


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
        path.read_text(encoding="utf-8-sig")
    )


def save_json(path, data):
    path.write_text(
        json.dumps(
            data,
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        ),
        encoding="utf-8",
    )


def digest(path):
    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def build_text(document, variant):

    title = document["title"].strip()
    content = document["content"].strip()

    parts = [title, content]

    if variant == "content_keywords":

        keywords = document.get("keywords", [])

        if isinstance(keywords, list):
            keywords = ", ".join(
                str(value) for value in keywords
            )

        if keywords:
            parts.append(f"Keywords: {keywords}")

    return "\n\n".join(parts)


def encode_texts(model, texts):

    lengths = [
        len(
            model.tokenizer(
                text,
                truncation=False,
            )["input_ids"]
        )
        for text in texts
    ]

    if max(lengths) > model.max_seq_length:
        raise RuntimeError(
            "Embedding text exceeds model token limit"
        )

    vectors = model.encode(
        texts,
        batch_size=8,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=True,
    )

    vectors = np.ascontiguousarray(
        vectors,
        dtype=np.float32,
    )

    if not np.isfinite(vectors).all():
        raise RuntimeError("Non-finite embeddings")

    if not np.allclose(
        np.linalg.norm(vectors, axis=1),
        1.0,
        atol=1e-4,
    ):
        raise RuntimeError("Embeddings are not normalized")

    return vectors


def evaluate_variant(
    name,
    index,
    query_vectors,
    queries,
    document_ids,
):

    scores, positions = index.search(
        query_vectors,
        index.ntotal,
    )

    metric_rows = []
    ranking_rows = []
    in_domain_scores = []
    ood_scores = []

    for i, query in enumerate(queries):

        ranking = [
            document_ids[int(position)]
            for position in positions[i]
        ]

        if len(set(ranking)) != len(document_ids):
            raise RuntimeError("Invalid document ranking")

        if not np.isfinite(scores[i]).all():
            raise RuntimeError("Invalid similarity scores")

        is_ood = (
            query["group"] == "out_of_domain"
        )

        top_score = float(scores[i][0])

        if is_ood:
            ood_scores.append(top_score)

        else:
            in_domain_scores.append(top_score)

            for k in (3, 5, 10):

                row = calculate_metrics(
                    query,
                    ranking,
                    k,
                )

                row["variant"] = name
                metric_rows.append(row)

        for rank, (doc_id, score) in enumerate(
            zip(ranking, scores[i]),
            start=1,
        ):

            ranking_rows.append({
                "variant": name,
                "query_id": query["query_id"],
                "group": query["group"],
                "rank": rank,
                "document_id": doc_id,
                "cosine_similarity": float(score),
                "relevance_grade":
                    query["relevance_grades"].get(doc_id),
            })

    metrics = pd.DataFrame(metric_rows)

    top3 = metrics[metrics["k"] == 3]
    top5 = metrics[metrics["k"] == 5]
    top10 = metrics[metrics["k"] == 10]

    combined = top5[
        top5["group"] == "combined"
    ]

    summary = {
        "variant": name,
        "hit_at_3": float(top3["known_hit"].mean()),
        "recall_at_5": float(top5["known_recall"].mean()),
        "mrr_at_5": float(top5["known_mrr"].mean()),
        "ndcg_at_5": float(top5["known_ndcg"].mean()),
        "recall_at_10": float(top10["known_recall"].mean()),
        "combined_recall_at_5": float(
            combined["known_recall"].mean()
        ),
        "unjudged_rate_at_5": float(
            top5["unjudged_rate"].mean()
        ),
        "judged_precision_at_5": float(
            top5["judged_precision"].mean()
        ),
        "incomplete_top5": int(
            (top5["known_recall"] < 1).sum()
        ),
        "mean_ood_gap": float(
            np.mean(in_domain_scores)
            - np.mean(ood_scores)
        ),
        "ood_separation": float(
            min(in_domain_scores) - max(ood_scores)
        ),
    }

    return (
        summary,
        metrics,
        pd.DataFrame(ranking_rows),
    )


def select_variant(results):

    baseline = results[0]

    eligible = [baseline]

    for candidate in results[1:]:

        improves_ndcg = (
            candidate["ndcg_at_5"]
            >= baseline["ndcg_at_5"] + 0.005
        )

        preserves_recall = (
            candidate["recall_at_5"]
            >= baseline["recall_at_5"] - 0.02
        )

        preserves_combined = (
            candidate["combined_recall_at_5"]
            >= baseline["combined_recall_at_5"] - 0.02
        )

        preserves_hit = (
            candidate["hit_at_3"]
            >= baseline["hit_at_3"] - 0.02
        )

        if (
            improves_ndcg
            and preserves_recall
            and preserves_combined
            and preserves_hit
        ):
            eligible.append(candidate)

    return max(
        eligible,
        key=lambda row: (
            row["ndcg_at_5"],
            row["recall_at_5"],
            row["combined_recall_at_5"],
        ),
    )


def main():

    start = time.perf_counter()

    heading("Embedding Text Optimization")

    require(
        not OUTPUT_DIR.exists(),
        "Output directory does not already exist",
    )

    require(
        not OPTIMIZED_INDEX.exists(),
        "Optimized index directory does not already exist",
    )

    config = load_json(CONFIG_PATH)
    manifest = load_json(MANIFEST_PATH)

    index_path = INDEX_DIR / config["index_file"]
    metadata_path = INDEX_DIR / config["metadata_file"]

    baseline_summary_path = BASELINE_DIR / "summary.json"

    baseline_summary = load_json(baseline_summary_path)

    protected_paths = [
        KB_PATH,
        DEV_PATH,
        MANIFEST_PATH,
        CONFIG_PATH,
        index_path,
        metadata_path,
        baseline_summary_path,
    ]

    protected_hashes = {
        path: digest(path)
        for path in protected_paths
    }

    require(
        digest(KB_PATH).upper() == EXPECTED_KB_HASH,
        "Knowledge base hash verified",
    )

    require(
        digest(DEV_PATH).lower()
        == manifest["output_sha256"][
            "development_queries.json"
        ].lower(),
        "Frozen development dataset verified",
    )

    require(
        digest(index_path).lower()
        == config["index_sha256"].lower(),
        "Original index hash verified",
    )

    require(
        digest(metadata_path).lower()
        == config["metadata_sha256"].lower(),
        "Original metadata hash verified",
    )

    for relative_path, expected_hash in (
        baseline_summary["input_sha256"].items()
    ):

        require(
            digest(ROOT / relative_path).lower()
            == expected_hash.lower(),
            f"Baseline input verified: {relative_path}",
        )

    queries = load_json(DEV_PATH)
    documents = load_json(KB_PATH)
    metadata = load_json(metadata_path)

    require(
        len(queries) == 84
        and all(
            q["split"] == "development"
            for q in queries
        ),
        "Development-only evaluation",
    )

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

    document_ids = [
        item["document_id"]
        for item in metadata
    ]

    document_map = {
        doc["document_id"]: doc
        for doc in documents
    }

    require(
        len(document_ids) == len(set(document_ids)) == 44
        and set(document_ids) == set(document_map),
        "Document alignment verified",
    )

    require(
        all(
            item["vector_id"] == position
            for position, item in enumerate(metadata)
        ),
        "Metadata vector positions verified",
    )

    ordered_documents = [
        document_map[doc_id]
        for doc_id in document_ids
    ]

    baseline_index = faiss.read_index(
        str(index_path)
    )

    require(
        isinstance(baseline_index, faiss.IndexFlatIP)
        and baseline_index.ntotal == 44
        and baseline_index.d == 768,
        "Baseline FAISS index verified",
    )

    require(
        config["embedding_model"] == MODEL_NAME,
        "Original embedding model preserved",
    )

    heading("Loading Embedding Model")

    model = SentenceTransformer(
        MODEL_NAME,
        device="cpu",
        local_files_only=True,
        trust_remote_code=False,
    )

    prefix = config["query_prefix"]

    query_texts = [
        (
            prefix.rstrip() + " " + query["query"]
            if prefix else query["query"]
        )
        for query in queries
    ]

    heading("Development Query Embeddings")

    query_vectors = encode_texts(
        model,
        query_texts,
    )

    require(
        query_vectors.shape == (84, 768),
        "Query embedding dimensions verified",
    )

    indexes = {
        "baseline": baseline_index
    }

    embedding_texts = {}

    for variant in (
        "content",
        "content_keywords",
    ):

        heading(f"Building Embeddings: {variant}")

        texts = [
            build_text(document, variant)
            for document in ordered_documents
        ]

        vectors = encode_texts(model, texts)

        require(
            vectors.shape == (44, 768),
            f"{variant}: embedding dimensions verified",
        )

        candidate_index = faiss.IndexFlatIP(768)
        candidate_index.add(vectors)

        indexes[variant] = candidate_index

        embedding_texts[variant] = [
            {
                "document_id": doc_id,
                "embedding_text": text,
            }
            for doc_id, text in zip(
                document_ids,
                texts,
            )
        ]

    heading("Comparative Retrieval Evaluation")

    results = []
    all_metrics = []
    all_rankings = []

    for variant, index in indexes.items():

        summary, metrics, rankings = evaluate_variant(
            variant,
            index,
            query_vectors,
            queries,
            document_ids,
        )

        results.append(summary)
        all_metrics.append(metrics)
        all_rankings.append(rankings)

        print(
            f"{variant}: "
            f"Recall@5={summary['recall_at_5']:.4f} | "
            f"nDCG@5={summary['ndcg_at_5']:.4f} | "
            f"Combined Recall@5="
            f"{summary['combined_recall_at_5']:.4f}"
        )

    comparison = pd.DataFrame(results)

    baseline_metrics_path = (
        BASELINE_DIR / "aggregate_metrics.csv"
    )

    require(
        digest(baseline_metrics_path).lower()
        == baseline_summary["output_sha256"][
            "aggregate_metrics.csv"
        ].lower(),
        "Saved baseline metrics hash verified",
    )

    saved_baseline = pd.read_csv(
        baseline_metrics_path
    )

    saved_top5 = saved_baseline[
        saved_baseline["k"] == 5
    ].iloc[0]

    require(
        abs(
            results[0]["recall_at_5"]
            - saved_top5["known_recall"]
        ) <= 0.005
        and abs(
            results[0]["ndcg_at_5"]
            - saved_top5["known_ndcg"]
        ) <= 0.005,
        "Baseline results reproduced within tolerance",
    )

    heading("Embedding Variant Comparison")

    print(
        comparison.round(6).to_string(index=False)
    )

    selected = select_variant(results)
    selected_name = selected["variant"]

    heading("Selected Embedding Representation")

    print(f"Selected variant: {selected_name}")

    for metric in (
        "recall_at_5",
        "ndcg_at_5",
        "combined_recall_at_5",
        "ood_separation",
    ):

        change = (
            selected[metric] - results[0][metric]
        )

        print(
            f"{metric}: "
            f"{results[0][metric]:.6f} -> "
            f"{selected[metric]:.6f} "
            f"({change:+.6f})"
        )

    heading("Saving Optimization Results")

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=False,
    )

    comparison.to_csv(
        OUTPUT_DIR / "comparison.csv",
        index=False,
        encoding="utf-8-sig",
    )

    pd.concat(
        all_metrics,
        ignore_index=True,
    ).to_csv(
        OUTPUT_DIR / "query_metrics.csv",
        index=False,
        encoding="utf-8-sig",
    )

    pd.concat(
        all_rankings,
        ignore_index=True,
    ).to_csv(
        OUTPUT_DIR / "full_rankings.csv",
        index=False,
        encoding="utf-8-sig",
    )

    selected_index_dir = INDEX_DIR

    if selected_name != "baseline":

        OPTIMIZED_INDEX.mkdir(
            parents=True,
            exist_ok=False,
        )

        new_index_path = (
            OPTIMIZED_INDEX / config["index_file"]
        )

        new_metadata_path = (
            OPTIMIZED_INDEX / config["metadata_file"]
        )

        faiss.write_index(
            indexes[selected_name],
            str(new_index_path),
        )

        shutil.copyfile(
            metadata_path,
            new_metadata_path,
        )

        text_path = (
            OUTPUT_DIR / "selected_embedding_texts.json"
        )

        save_json(
            text_path,
            embedding_texts[selected_name],
        )

        new_config = dict(config)

        new_config["index_sha256"] = (
            digest(new_index_path).upper()
            if config["index_sha256"].isupper()
            else digest(new_index_path)
        )

        new_config["embedding_text_variant"] = (
            selected_name
        )

        new_config["embedding_text_sha256"] = (
            digest(text_path)
        )

        new_config["original_config_sha256"] = (
            digest(CONFIG_PATH)
        )

        save_json(
            OPTIMIZED_INDEX / "config.json",
            new_config,
        )

        reloaded_index = faiss.read_index(
            str(new_index_path)
        )

        require(
            reloaded_index.ntotal == 44
            and reloaded_index.d == 768,
            "Optimized index reload verified",
        )

        require(
            digest(new_metadata_path)
            == digest(metadata_path),
            "Original document metadata preserved",
        )

        selected_index_dir = OPTIMIZED_INDEX

    selection = {
        "selected_variant": selected_name,
        "selected_index": str(
            selected_index_dir.relative_to(ROOT)
        ),
        "evaluation_split": "development",
        "baseline": results[0],
        "selected_metrics": selected,
        "selection_policy": {
            "primary_metric": "known_ndcg_at_5",
            "minimum_ndcg_improvement": 0.005,
            "maximum_recall_drop": 0.02,
            "maximum_combined_recall_drop": 0.02,
            "maximum_hit_at_3_drop": 0.02,
        },
        "label_status": "proposed",
        "label_completeness": "partial",
        "holdout_evaluated": False,
        "original_index_modified": False,
    }

    save_json(
        OUTPUT_DIR / "selection.json",
        selection,
    )

    heading("Protected Input Verification")

    for path, expected_hash in protected_hashes.items():

        require(
            digest(path) == expected_hash,
            f"Unchanged: {path.name}",
        )

    heading("Final Optimization Status")

    print(f"Selected variant: {selected_name}")
    print(f"Selected index: {selected_index_dir}")
    print("Development queries: 84")
    print("Holdout evaluated: NO")
    print("Knowledge base modified: NO")
    print("Original index modified: NO")
    print("Runtime retriever updated: NO")

    print(
        f"Execution time: "
        f"{time.perf_counter() - start:.4f} s"
    )

    print(f"\nResults: {OUTPUT_DIR}")
    print("\nEmbedding optimization completed successfully.")


if __name__ == "__main__":
    main()