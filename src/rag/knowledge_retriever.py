import json
import hashlib

from pathlib import Path
from time import perf_counter

import faiss
import numpy as np
import torch

from sentence_transformers import SentenceTransformer


ROOT = Path(__file__).resolve().parents[2]

DEFAULT_INDEX_DIR = (
    ROOT / "indexes" / "knowledge"
)


class KnowledgeRetriever:

    def __init__(self, index_dir=None):

        start = perf_counter()

        self.index_dir = (
            Path(index_dir)
            if index_dir is not None
            else DEFAULT_INDEX_DIR
        )

        torch.set_num_threads(4)
        faiss.omp_set_num_threads(4)

        self.config = self.load_json(
            self.index_dir / "config.json"
        )

        index_path = (
            self.index_dir
            / self.config["index_file"]
        )

        metadata_path = (
            self.index_dir
            / self.config["metadata_file"]
        )

        self.verify_hash(
            index_path,
            self.config["index_sha256"]
        )

        self.verify_hash(
            metadata_path,
            self.config["metadata_sha256"]
        )

        self.index = faiss.read_index(
            str(index_path)
        )

        self.metadata = self.load_json(
            metadata_path
        )

        self.model = SentenceTransformer(
            self.config["embedding_model"],
            device="cpu",
            trust_remote_code=False,
            local_files_only=True
        )

        self.model.eval()

        self.query_prefix = (
            self.config["query_prefix"]
        )

        self.dimension = (
            self.config["embedding_dimension"]
        )

        self.validate_database()

        self.load_time = perf_counter() - start

    @staticmethod
    def load_json(path):

        with path.open(
            "r",
            encoding="utf-8-sig"
        ) as file:

            return json.load(file)

    @staticmethod
    def verify_hash(path, expected_hash):

        actual_hash = hashlib.sha256(
            path.read_bytes()
        ).hexdigest()

        if actual_hash != expected_hash:

            raise RuntimeError(
                f"File integrity check failed: {path.name}"
            )

    def validate_database(self):

        checks = {
            "Expected index type":
                isinstance(
                    self.index,
                    faiss.IndexFlatIP
                ),

            "Index dimension":
                self.index.d == self.dimension,

            "Model dimension":
                self.model.get_embedding_dimension()
                == self.dimension,

            "Maximum sequence length":
                self.model.max_seq_length
                == self.config["max_sequence_length"],

            "Index vector count":
                self.index.ntotal
                == self.config["document_count"],

            "Metadata count":
                len(self.metadata)
                == self.index.ntotal,

            "Inner product metric":
                self.index.metric_type
                == faiss.METRIC_INNER_PRODUCT,

            "Index ready":
                self.index.is_trained,

            "Normalization enabled":
                self.config["normalize_embeddings"]
                is True,

            "Unique document IDs":
                len({
                    item["document_id"]
                    for item in self.metadata
                }) == len(self.metadata),

            "Vector ID alignment":
                all(
                    item["vector_id"] == position

                    for position, item
                    in enumerate(self.metadata)
                ),

            "Source-based document count":
                sum(
                    item["knowledge_type"]
                    == "source_based"

                    for item in self.metadata

                ) == self.config["source_based_count"],

            "Project-derived document count":
                sum(
                    item["knowledge_type"]
                    == "project_derived"

                    for item in self.metadata

                ) == self.config["project_derived_count"],

            "Valid document types":
                all(
                    item["knowledge_type"] in {
                        "source_based",
                        "project_derived"
                    }

                    for item in self.metadata
                )
        }

        failed = [
            name
            for name, passed in checks.items()
            if not passed
        ]

        if failed:

            raise RuntimeError(
                "Knowledge database validation failed: "
                + ", ".join(failed)
            )

        self.validation_checks = checks

    def encode_query(self, query):

        if (
            not isinstance(query, str)
            or not query.strip()
        ):

            raise ValueError(
                "Query must be a non-empty string."
            )

        prepared_query = (
            self.query_prefix + query.strip()
        )

        token_count = len(
            self.model.tokenizer.encode(
                prepared_query,
                add_special_tokens=True,
                truncation=False
            )
        )

        if token_count > self.model.max_seq_length:

            raise ValueError(
                "Query exceeds the model token limit."
            )

        vector = self.model.encode(
            [prepared_query],
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False
        )

        vector = np.ascontiguousarray(
            vector,
            dtype=np.float32
        )

        if vector.shape != (1, self.dimension):

            raise RuntimeError(
                "Invalid query embedding shape."
            )

        if not np.isfinite(vector).all():

            raise RuntimeError(
                "Query embedding contains invalid values."
            )

        if not np.allclose(
            np.linalg.norm(vector, axis=1),
            1.0,
            atol=1e-5
        ):

            raise RuntimeError(
                "Query embedding is not normalized."
            )

        return vector

    @staticmethod
    def validate_top_k(top_k):

        if (
            isinstance(top_k, bool)
            or not isinstance(top_k, int)
            or top_k <= 0
        ):

            raise ValueError(
                "top_k must be a positive integer."
            )

    def format_result(
        self,
        position,
        score,
        rank
    ):

        if not 0 <= position < len(self.metadata):

            raise RuntimeError(
                "Invalid vector position."
            )

        document = self.metadata[position]

        if not np.isfinite(score):

            raise RuntimeError(
                "Invalid similarity score."
            )

        result = {
            "rank": rank,
            "document_id": document["document_id"],
            "knowledge_type": document["knowledge_type"],
            "topic": document["topic"],
            "title": document["title"],
            "content": document["content"],
            "similarity_score": float(score),
            "keywords": document["keywords"],
            "limitations": document["limitations"]
        }

        if document["knowledge_type"] == "source_based":

            result.update({
                "source_id": document["source_id"],
                "source_url": document["source_url"],
                "source_pages": document["source_pages"],
                "article_number": document.get(
                    "article_number"
                ),
                "publication_date": document[
                    "publication_date"
                ],
                "applicability": document[
                    "applicability"
                ]
            })

        else:

            result.update({
                "trigger": document["trigger"],
                "relevant_fields": document[
                    "relevant_fields"
                ],
                "investigation_steps": document[
                    "investigation_steps"
                ]
            })

        return result

    def search_vector(
        self,
        vector,
        top_k=5,
        knowledge_type="all"
    ):

        self.validate_top_k(top_k)

        valid_types = {
            "all",
            "source_based",
            "project_derived"
        }

        if knowledge_type not in valid_types:

            raise ValueError(
                "Unknown knowledge type."
            )

        scores, positions = self.index.search(
            vector,
            self.index.ntotal
        )

        results = []

        for score, position in zip(
            scores[0],
            positions[0]
        ):

            position = int(position)

            if position == -1:
                continue

            document = self.metadata[position]

            if (
                knowledge_type != "all"
                and document["knowledge_type"]
                != knowledge_type
            ):

                continue

            result = self.format_result(
                position=position,
                score=score,
                rank=len(results) + 1
            )

            results.append(result)

            if len(results) == top_k:
                break

        return results

    def search(
        self,
        query,
        top_k=5,
        knowledge_type="all"
    ):

        vector = self.encode_query(query)

        return self.search_vector(
            vector,
            top_k=top_k,
            knowledge_type=knowledge_type
        )

    def retrieve(
        self,
        query,
        top_k_all=5,
        top_k_knowledge=3,
        top_k_playbooks=3
    ):

        start = perf_counter()

        for top_k in (
            top_k_all,
            top_k_knowledge,
            top_k_playbooks
        ):

            self.validate_top_k(top_k)

        vector = self.encode_query(query)

        all_results = self.search_vector(
            vector,
            top_k=top_k_all,
            knowledge_type="all"
        )

        source_results = self.search_vector(
            vector,
            top_k=top_k_knowledge,
            knowledge_type="source_based"
        )

        playbook_results = self.search_vector(
            vector,
            top_k=top_k_playbooks,
            knowledge_type="project_derived"
        )

        combined = (
            all_results
            + source_results
            + playbook_results
        )

        unique_ids = {
            item["document_id"]
            for item in combined
        }

        result = {
            "schema_version": "1.0",
            "query": query.strip(),

            "embedding_model":
                self.config["embedding_model"],

            "similarity_metric":
                "cosine_similarity",

            "knowledge_corpus": {
                "total_documents":
                    len(self.metadata),

                "source_based_documents":
                    self.config["source_based_count"],

                "project_derived_documents":
                    self.config["project_derived_count"]
            },

            "retrieved_knowledge": {
                "all": all_results,
                "source_based": source_results,
                "project_derived": playbook_results
            },

            "retrieval_summary": {
                "all_count": len(all_results),
                "source_based_count": len(source_results),
                "project_derived_count": len(playbook_results),

                "total_retrieved": len(combined),

                "unique_documents": len(unique_ids),

                "overlapping_results":
                    len(combined) - len(unique_ids),

                "retrieval_time_ms":
                    (perf_counter() - start) * 1000
            },

            "limitations": [
                "Similarity scores are not fraud probabilities.",
                "Retrieved guidance may not apply to every case.",
                "Project playbooks are not official bank policies.",
                "Source guidance may postdate historical transactions.",
                "Missing evidence must not be inferred as fact.",
                "Human review is required before adverse action."
            ]
        }

        return result

    @staticmethod
    def save(result, path):

        path = Path(path)

        path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        with path.open(
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                result,
                file,
                indent=4,
                ensure_ascii=False,
                allow_nan=False
            )