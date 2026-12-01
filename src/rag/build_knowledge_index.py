import json
import hashlib

from pathlib import Path
from time import perf_counter
from datetime import datetime, timezone

import faiss
import numpy as np
import pandas as pd
import torch

from sentence_transformers import SentenceTransformer


ROOT = Path(__file__).resolve().parents[2]

DOCUMENTS_PATH = (
    ROOT
    / "knowledge_base"
    / "processed"
    / "knowledge_documents.json"
)

INDEX_DIR = ROOT / "indexes" / "knowledge"
RESULTS_DIR = ROOT / "results" / "rag"

MODEL_NAME = "BAAI/bge-base-en-v1.5"

QUERY_PREFIX = (
    "Represent this sentence for searching "
    "relevant passages: "
)

BATCH_SIZE = 8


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


def file_hash(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def main():

    start = perf_counter()

    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    torch.set_num_threads(4)
    faiss.omp_set_num_threads(4)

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
    print("KNOWLEDGE INDEX BUILDER")
    print("=" * 65)

    documents = load_json(DOCUMENTS_PATH)

    document_ids = [
        item["document_id"]
        for item in documents
    ]

    texts = [
        item["retrieval_text"]
        for item in documents
    ]

    print(f"Documents: {len(documents)}")
    print(f"Embedding model: {MODEL_NAME}")
    print("Device: CPU")
    print(f"Batch size: {BATCH_SIZE}")

    print("\nINPUT VALIDATION")

    check(
        "Expected document count",
        len(documents) == 44
    )

    check(
        "Unique document IDs",
        len(set(document_ids)) == len(documents)
    )

    check(
        "Non-empty retrieval texts",
        all(
            isinstance(text, str)
            and bool(text.strip())
            for text in texts
        )
    )

    if not all(item["passed"] for item in checks):
        raise RuntimeError("Input validation failed.")

    print("\n" + "=" * 65)
    print("EMBEDDING MODEL")
    print("=" * 65)

    load_start = perf_counter()

    model = SentenceTransformer(
        MODEL_NAME,
        device="cpu",
        trust_remote_code=False
    )

    model.eval()

    dimension = (
        model.get_sentence_embedding_dimension()
    )

    max_tokens = model.max_seq_length

    load_time = perf_counter() - load_start

    print(f"Embedding dimension: {dimension}")
    print(f"Maximum tokens: {max_tokens}")
    print(f"Model load time: {load_time:.3f}s")

    token_counts = [
        len(
            model.tokenizer.encode(
                text,
                add_special_tokens=True,
                truncation=False
            )
        )
        for text in texts
    ]

    check(
        "Expected embedding dimension",
        dimension == 768
    )

    check(
        "Expected maximum sequence length",
        max_tokens == 512
    )

    check(
        "No document truncation required",
        max(token_counts) <= max_tokens
    )

    if not all(item["passed"] for item in checks):
        raise RuntimeError("Model validation failed.")

    print("\n" + "=" * 65)
    print("DOCUMENT ENCODING")
    print("=" * 65)

    encode_start = perf_counter()

    embeddings = model.encode(
        texts,
        batch_size=BATCH_SIZE,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=True
    )

    embeddings = np.ascontiguousarray(
        embeddings,
        dtype=np.float32
    )

    encoding_time = perf_counter() - encode_start

    norms = np.linalg.norm(
        embeddings,
        axis=1
    )

    print(f"Embedding shape: {embeddings.shape}")
    print(f"Data type: {embeddings.dtype}")
    print(f"Minimum norm: {norms.min():.8f}")
    print(f"Maximum norm: {norms.max():.8f}")

    print(f"Encoding time: {encoding_time:.3f}s")

    print(
        f"Documents per second: "
        f"{len(documents) / encoding_time:.2f}"
    )

    check(
        "Expected embedding matrix shape",
        embeddings.shape == (44, 768)
    )

    check(
        "Float32 embeddings",
        embeddings.dtype == np.float32
    )

    check(
        "Finite embeddings",
        np.isfinite(embeddings).all()
    )

    check(
        "Normalized embeddings",
        np.allclose(norms, 1.0, atol=1e-5)
    )

    check(
        "Contiguous embedding matrix",
        embeddings.flags["C_CONTIGUOUS"]
    )

    if not all(item["passed"] for item in checks):
        raise RuntimeError("Embedding validation failed.")

    print("\n" + "=" * 65)
    print("FAISS INDEX CONSTRUCTION")
    print("=" * 65)

    index_start = perf_counter()

    index = faiss.IndexFlatIP(dimension)

    index.add(embeddings)

    index_time = perf_counter() - index_start

    print("Index type: IndexFlatIP")
    print("Similarity metric: Cosine similarity")
    print(f"Indexed vectors: {index.ntotal}")
    print(f"Index dimension: {index.d}")
    print(f"Index build time: {index_time:.6f}s")

    check(
        "Expected indexed vector count",
        index.ntotal == len(documents)
    )

    check(
        "Expected index dimension",
        index.d == dimension
    )

    check(
        "Inner product metric",
        index.metric_type == faiss.METRIC_INNER_PRODUCT
    )

    check(
        "Index ready for search",
        index.is_trained
    )

    print("\n" + "=" * 65)
    print("INDEX SELF-RETRIEVAL TEST")
    print("=" * 65)

    scores, positions = index.search(
        embeddings,
        1
    )

    expected_positions = np.arange(
        len(documents)
    )

    correct = int(
        np.sum(
            positions[:, 0] == expected_positions
        )
    )

    print(
        f"Correct self-retrieval: "
        f"{correct}/{len(documents)}"
    )

    print(
        f"Minimum self-similarity: "
        f"{scores.min():.8f}"
    )

    print(
        f"Maximum self-similarity: "
        f"{scores.max():.8f}"
    )

    check(
        "All documents retrieve themselves",
        np.array_equal(
            positions[:, 0],
            expected_positions
        )
    )

    check(
        "Self-similarity approximately one",
        np.allclose(
            scores,
            1.0,
            atol=1e-5
        )
    )

    if not all(item["passed"] for item in checks):
        raise RuntimeError("Index validation failed.")

    print("\n" + "=" * 65)
    print("METADATA AND CONFIGURATION")
    print("=" * 65)

    metadata = []

    for position, document in enumerate(documents):

        record = document.copy()

        record["vector_id"] = position
        record["token_count"] = token_counts[position]

        metadata.append(record)

    config = {
        "schema_version": "1.0",
        "created_at_utc": datetime.now(
            timezone.utc
        ).isoformat(),

        "embedding_model": MODEL_NAME,
        "embedding_dimension": dimension,
        "max_sequence_length": max_tokens,
        "normalize_embeddings": True,
        "query_prefix": QUERY_PREFIX,

        "index_type": "IndexFlatIP",
        "similarity_metric": "cosine_similarity",

        "document_count": len(documents),

        "source_based_count": sum(
            item["knowledge_type"] == "source_based"
            for item in documents
        ),

        "project_derived_count": sum(
            item["knowledge_type"] == "project_derived"
            for item in documents
        ),

        "chunking_applied": False,

        "documents_sha256": file_hash(
            DOCUMENTS_PATH
        ),

        "embedding_dtype": "float32",

        "index_file": "knowledge.faiss",
        "metadata_file": "metadata.json",

        "limitations": [
            "Similarity is not a fraud probability.",
            "Retrieval relevance requires evaluation.",
            "Project playbooks are not bank policies.",
            "Source guidance may postdate transactions.",
            "Full semantic source audit is not complete."
        ]
    }

    index_path = INDEX_DIR / "knowledge.faiss"
    metadata_path = INDEX_DIR / "metadata.json"
    config_path = INDEX_DIR / "config.json"

    faiss.write_index(
        index,
        str(index_path)
    )

    save_json(metadata, metadata_path)

    config["index_sha256"] = file_hash(index_path)

    config["metadata_sha256"] = file_hash(
        metadata_path
    )

    save_json(config, config_path)

    print("\n" + "=" * 65)
    print("PERSISTENCE VERIFICATION")
    print("=" * 65)

    restored_index = faiss.read_index(
        str(index_path)
    )

    restored_metadata = load_json(metadata_path)
    restored_config = load_json(config_path)

    check(
        "Restored index vector count",
        restored_index.ntotal == len(documents)
    )

    check(
        "Restored index dimension",
        restored_index.d == dimension
    )

    check(
        "Metadata JSON round-trip",
        restored_metadata == metadata
    )

    check(
        "Configuration JSON round-trip",
        restored_config == config
    )

    check(
        "Metadata vector alignment",
        all(
            item["vector_id"] == position
            and item["document_id"]
            == document_ids[position]

            for position, item
            in enumerate(restored_metadata)
        )
    )

    restored_scores, restored_positions = (
        restored_index.search(
            embeddings,
            1
        )
    )

    check(
        "Restored search positions match",
        np.array_equal(
            restored_positions,
            positions
        )
    )

    check(
        "Restored search scores match",
        np.allclose(
            restored_scores,
            scores,
            atol=1e-6
        )
    )

    verification = pd.DataFrame(checks)

    verification.to_csv(
        RESULTS_DIR
        / "knowledge_index_verification.csv",
        index=False
    )

    passed = sum(
        item["passed"]
        for item in checks
    )

    print("\n" + "=" * 65)
    print("INDEX BUILD SUMMARY")
    print("=" * 65)

    print(f"Source-based knowledge: {config['source_based_count']}")
    print(f"Investigation playbooks: {config['project_derived_count']}")
    print(f"Total indexed documents: {index.ntotal}")
    print(f"Embedding dimension: {dimension}")

    print(
        f"Checks passed: "
        f"{passed}/{len(checks)}"
    )

    print(f"Checks failed: {len(checks) - passed}")

    print("\nOUTPUT FILES")

    for path in [
        index_path,
        metadata_path,
        config_path
    ]:

        size_kib = path.stat().st_size / 1024

        print(
            f"{path.relative_to(ROOT)}"
            f" | {size_kib:.3f} KiB"
        )

    print(
        "results/rag/"
        "knowledge_index_verification.csv"
    )

    print(
        f"\nTotal execution time: "
        f"{perf_counter() - start:.3f}s"
    )

    if passed != len(checks):
        raise RuntimeError("Index verification failed.")

    print("Knowledge index construction completed.")


if __name__ == "__main__":
    main()