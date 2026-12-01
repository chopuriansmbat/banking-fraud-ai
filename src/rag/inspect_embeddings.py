import json
from pathlib import Path
from time import perf_counter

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

RESULTS_DIR = ROOT / "results" / "rag"

MODEL_NAME = "BAAI/bge-base-en-v1.5"

QUERY_PREFIX = (
    "Represent this sentence for searching "
    "relevant passages: "
)


def main():

    start = perf_counter()

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    torch.set_num_threads(4)

    print("=" * 65)
    print("EMBEDDING MODEL INSPECTION")
    print("=" * 65)

    print(f"Model: {MODEL_NAME}")
    print("Device: CPU")

    load_start = perf_counter()

    model = SentenceTransformer(
        MODEL_NAME,
        device="cpu",
        trust_remote_code=False
    )

    model.eval()

    load_time = perf_counter() - load_start

    dimension = model.get_sentence_embedding_dimension()
    max_tokens = model.max_seq_length

    parameter_count = sum(
        p.numel() for p in model.parameters()
    )

    print(f"Parameters: {parameter_count:,}")
    print(f"Embedding dimension: {dimension}")
    print(f"Maximum tokens: {max_tokens}")
    print(f"Model load time: {load_time:.3f}s")

    with DOCUMENTS_PATH.open(
        "r",
        encoding="utf-8-sig"
    ) as file:

        documents = json.load(file)

    print("\n" + "=" * 65)
    print("DOCUMENT TOKEN ANALYSIS")
    print("=" * 65)

    rows = []

    for document in documents:

        text = document["retrieval_text"]

        token_ids = model.tokenizer.encode(
            text,
            add_special_tokens=True,
            truncation=False
        )

        token_count = len(token_ids)

        rows.append({
            "document_id": document["document_id"],
            "knowledge_type": document["knowledge_type"],
            "topic": document["topic"],
            "characters": len(text),
            "tokens": token_count,
            "max_tokens": max_tokens,
            "requires_chunking": token_count > max_tokens
        })

    analysis = pd.DataFrame(rows)

    analysis.to_csv(
        RESULTS_DIR / "knowledge_token_analysis.csv",
        index=False
    )

    print(f"Documents: {len(analysis)}")

    print(
        f"Minimum tokens: "
        f"{analysis['tokens'].min()}"
    )

    print(
        f"Maximum tokens: "
        f"{analysis['tokens'].max()}"
    )

    print(
        f"Average tokens: "
        f"{analysis['tokens'].mean():.2f}"
    )

    print(
        f"Median tokens: "
        f"{analysis['tokens'].median():.2f}"
    )

    print(
        f"Total tokens: "
        f"{analysis['tokens'].sum():,}"
    )

    oversized = analysis[
        analysis["requires_chunking"]
    ]

    print(
        f"Documents requiring chunking: "
        f"{len(oversized)}"
    )

    print("\nLONGEST DOCUMENTS")

    print(
        analysis.nlargest(5, "tokens")[
            [
                "document_id",
                "topic",
                "tokens",
                "requires_chunking"
            ]
        ].to_string(index=False)
    )

    print("\n" + "=" * 65)
    print("EMBEDDING SMOKE TEST")
    print("=" * 65)

    passages = [
        (
            "Unusual card payment amounts and rapid "
            "transaction activity may require fraud "
            "investigation."
        ),
        (
            "Suspicious spending patterns should be "
            "reviewed using previous transaction history."
        ),
        (
            "Photosynthesis converts sunlight into "
            "chemical energy in plants."
        )
    ]

    query = (
        "How should suspicious card spending "
        "activity be investigated?"
    )

    encode_start = perf_counter()

    embeddings = model.encode(
        passages,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False
    )

    query_embedding = model.encode(
        [QUERY_PREFIX + query],
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False
    )

    encode_time = perf_counter() - encode_start

    similarities = (
        embeddings @ query_embedding[0]
    )

    norms = np.linalg.norm(
        embeddings,
        axis=1
    )

    print(f"Passage shape: {embeddings.shape}")
    print(f"Query shape: {query_embedding.shape}")
    print(f"Data type: {embeddings.dtype}")

    print(f"Vector norms: {norms}")

    print("\nQUERY SIMILARITIES")

    print(
        f"Relevant passage 1: "
        f"{similarities[0]:.6f}"
    )

    print(
        f"Relevant passage 2: "
        f"{similarities[1]:.6f}"
    )

    print(
        f"Unrelated passage: "
        f"{similarities[2]:.6f}"
    )

    print(f"Encoding time: {encode_time:.3f}s")

    print("\n" + "=" * 65)
    print("VERIFICATION")
    print("=" * 65)

    checks = {
        "Expected document count":
            len(documents) == 44,

        "Expected embedding dimension":
            dimension == 768,

        "Expected maximum sequence length":
            max_tokens == 512,

        "Valid document token counts":
            bool((analysis["tokens"] > 0).all()),

        "Valid passage embedding shape":
            embeddings.shape == (3, 768),

        "Valid query embedding shape":
            query_embedding.shape == (1, 768),

        "Finite passage embeddings":
            np.isfinite(embeddings).all(),

        "Finite query embedding":
            np.isfinite(query_embedding).all(),

        "Normalized passage vectors":
            np.allclose(norms, 1.0, atol=1e-5),

        "Normalized query vector":
            np.allclose(
                np.linalg.norm(query_embedding, axis=1),
                1.0,
                atol=1e-5
            ),

        "Relevant passages ranked above unrelated":
            min(similarities[:2]) > similarities[2]
    }

    verification = []

    for name, condition in checks.items():

        passed = bool(condition)

        status = "PASS" if passed else "FAIL"

        print(f"[{status}] {name}")

        verification.append({
            "check": name,
            "passed": passed
        })

    pd.DataFrame(verification).to_csv(
        RESULTS_DIR / "embedding_verification.csv",
        index=False
    )

    passed_count = sum(
        item["passed"]
        for item in verification
    )

    print("\n" + "=" * 65)
    print("INSPECTION SUMMARY")
    print("=" * 65)

    print(
        f"Checks passed: "
        f"{passed_count}/{len(checks)}"
    )

    print(
        f"Documents requiring chunking: "
        f"{len(oversized)}"
    )

    print("\nOUTPUT FILES")

    print(
        "results/rag/knowledge_token_analysis.csv"
    )

    print(
        "results/rag/embedding_verification.csv"
    )

    print(
        f"\nTotal execution time: "
        f"{perf_counter() - start:.3f}s"
    )

    if passed_count != len(checks):

        raise RuntimeError(
            "Embedding inspection failed."
        )

    print("Embedding inspection completed.")


if __name__ == "__main__":
    main()