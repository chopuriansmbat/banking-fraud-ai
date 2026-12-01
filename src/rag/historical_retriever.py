import json
import math

from pathlib import Path
from time import perf_counter

import faiss
import joblib
import numpy as np
import pandas as pd

from src.rag.build_history import (
    RETRIEVAL_FEATURES,
    prepare_retrieval_features,
)


ROOT = Path(__file__).resolve().parents[2]

INDEX_DIR = ROOT / "indexes" / "historical"


def json_value(value):

    if isinstance(value, np.generic):
        value = value.item()

    if pd.isna(value):
        return None

    if isinstance(value, pd.Timestamp):
        return value.isoformat()

    if isinstance(value, float):
        if not math.isfinite(value):
            return None

    return value


class HistoricalRetriever:

    def __init__(self, index_dir=None):

        start_time = perf_counter()

        self.index_dir = (
            Path(index_dir)
            if index_dir is not None
            else INDEX_DIR
        )

        with (
            self.index_dir / "config.json"
        ).open(
            "r",
            encoding="utf-8",
        ) as file:

            self.config = json.load(file)

        self.dimension = int(
            self.config["vector_dimension"]
        )

        self.features = self.config[
            "retrieval_features"
        ]

        self.historical_end = pd.Timestamp(
            self.config["historical_end"]
        )

        self.cutoff_time = pd.Timestamp(
            self.config["cutoff_time"]
        )

        self.preprocessor = joblib.load(
            self.index_dir
            / "preprocessor.joblib"
        )

        self.metadata = pd.read_parquet(
            self.index_dir
            / "metadata.parquet"
        )

        self.metadata[
            "trans_date_trans_time"
        ] = pd.to_datetime(
            self.metadata[
                "trans_date_trans_time"
            ],
            errors="raise",
        )

        self.metadata = (
            self.metadata.set_index(
                "historical_id",
                verify_integrity=True,
            )
        )

        self.indexes = {}

        for name in [
            "all",
            "fraud",
            "legitimate",
        ]:

            self.indexes[name] = (
                faiss.read_index(
                    str(
                        self.index_dir
                        / f"{name}.faiss"
                    )
                )
            )

        faiss.omp_set_num_threads(4)

        self.validate_database()

        self.load_time = (
            perf_counter() - start_time
        )

    def validate_database(self):

        if self.features != RETRIEVAL_FEATURES:

            raise ValueError(
                "Retrieval feature mismatch"
            )

        labels = self.metadata[
            "historical_label"
        ].to_numpy()

        ids = self.metadata.index.to_numpy(
            dtype=np.int64
        )

        timestamps = self.metadata[
            "trans_date_trans_time"
        ]

        expected_ids = {
            "all": ids,
            "fraud": ids[labels == 1],
            "legitimate": ids[labels == 0],
        }

        checks = {
            "Metadata row count": (
                len(self.metadata)
                == self.config[
                    "historical_transactions"
                ]
            ),
            "Unique metadata IDs": (
                self.metadata.index.is_unique
            ),
            "Valid historical labels": (
                np.isin(labels, [0, 1]).all()
            ),
            "Valid timestamps": (
                timestamps.notna().all()
            ),
            "Chronological ordering": (
                timestamps.is_monotonic_increasing
            ),
            "Historical end alignment": (
                timestamps.max()
                == self.historical_end
            ),
            "Chronological cutoff": (
                self.historical_end
                < self.cutoff_time
            ),
            "Fraud count": (
                int((labels == 1).sum())
                == self.config[
                    "fraud_transactions"
                ]
            ),
            "Legitimate count": (
                int((labels == 0).sum())
                == self.config[
                    "legitimate_transactions"
                ]
            ),
        }

        for name, index in self.indexes.items():

            checks[f"{name}: dimension"] = (
                index.d == self.dimension
            )

            checks[f"{name}: count"] = (
                index.ntotal
                == len(expected_ids[name])
            )

            checks[f"{name}: ID alignment"] = (
                np.array_equal(
                    faiss.vector_to_array(
                        index.id_map
                    ),
                    expected_ids[name],
                )
            )

        failed = [
            name
            for name, passed in checks.items()
            if not passed
        ]

        if failed:

            raise ValueError(
                f"Database verification failed: "
                f"{failed}"
            )

        return {
            name: bool(passed)
            for name, passed in checks.items()
        }

    def prepare_query(self, data):

        if not isinstance(data, pd.DataFrame):

            raise TypeError(
                "Query must be a DataFrame"
            )

        if len(data) != 1:

            raise ValueError(
                "Exactly one transaction required"
            )

        if not data.columns.is_unique:

            raise ValueError(
                "Duplicate query columns"
            )

        prepared = prepare_retrieval_features(
            data
        )

        vector = self.preprocessor.transform(
            prepared
        )

        vector = np.ascontiguousarray(
            vector,
            dtype=np.float32,
        )

        if vector.shape != (1, self.dimension):

            raise ValueError(
                "Invalid query vector shape"
            )

        if not np.isfinite(vector).all():

            raise ValueError(
                "Non-finite query vector"
            )

        return vector

    def validate_query_time(
        self,
        transaction_time,
    ):

        query_time = pd.Timestamp(
            transaction_time
        )

        if pd.isna(query_time):

            raise ValueError(
                "Transaction timestamp is required"
            )

        if query_time.tzinfo is not None:

            raise ValueError(
                "Use the dataset timestamp convention"
            )

        if query_time < self.cutoff_time:

            raise ValueError(
                "Query predates the supported "
                "historical cutoff"
            )

        if query_time <= self.historical_end:

            raise ValueError(
                "Historical corpus must strictly "
                "precede the query"
            )

        return query_time

    def format_neighbor(
        self,
        historical_id,
        distance,
        rank,
        index_name,
        query_time,
    ):

        row = self.metadata.loc[
            historical_id
        ]

        historical_time = row[
            "trans_date_trans_time"
        ]

        if historical_time >= query_time:

            raise ValueError(
                "Temporal leakage detected"
            )

        label = int(
            row["historical_label"]
        )

        if index_name == "fraud" and label != 1:

            raise ValueError(
                "Fraud index label mismatch"
            )

        if (
            index_name == "legitimate"
            and label != 0
        ):

            raise ValueError(
                "Legitimate index label mismatch"
            )

        distance = float(distance)

        if (
            not math.isfinite(distance)
            or distance < 0
        ):

            raise ValueError(
                "Invalid retrieval distance"
            )

        features = {
            feature: json_value(
                row[feature]
            )
            for feature in self.features
        }

        return {
            "rank": int(rank),
            "historical_id": int(
                historical_id
            ),
            "transaction_time": (
                historical_time.isoformat()
            ),
            "historical_label": (
                "fraud"
                if label == 1
                else "legitimate"
            ),
            "squared_l2_distance": distance,
            "euclidean_distance": math.sqrt(
                distance
            ),
            "features": features,
        }

    def search(
        self,
        vector,
        index_name,
        top_k,
        query_time,
    ):

        if index_name not in self.indexes:

            raise ValueError(
                "Unknown historical index"
            )

        if (
            isinstance(top_k, bool)
            or not isinstance(top_k, int)
            or top_k < 1
        ):

            raise ValueError(
                "top_k must be a positive integer"
            )

        query_time = self.validate_query_time(
            query_time
        )

        index = self.indexes[index_name]

        k = min(
            top_k,
            index.ntotal,
        )

        if k == 0:
            return []

        distances, ids = index.search(
            vector,
            k,
        )

        neighbors = []

        for rank, (
            historical_id,
            distance,
        ) in enumerate(
            zip(
                ids[0],
                distances[0],
            ),
            start=1,
        ):

            if historical_id == -1:
                continue

            neighbor = self.format_neighbor(
                historical_id=historical_id,
                distance=distance,
                rank=rank,
                index_name=index_name,
                query_time=query_time,
            )

            neighbors.append(neighbor)

        return neighbors

    def retrieve(
        self,
        data,
        transaction_time,
        case_id="CASE-001",
        top_k_all=5,
        top_k_fraud=3,
        top_k_legitimate=3,
    ):

        start_time = perf_counter()

        query_time = self.validate_query_time(
            transaction_time
        )

        vector = self.prepare_query(data)

        if int(data.iloc[0]["hour"]) != query_time.hour:

            raise ValueError(
                "Query hour and timestamp mismatch"
            )

        all_neighbors = self.search(
            vector,
            "all",
            top_k_all,
            query_time,
        )

        fraud_neighbors = self.search(
            vector,
            "fraud",
            top_k_fraud,
            query_time,
        )

        legitimate_neighbors = self.search(
            vector,
            "legitimate",
            top_k_legitimate,
            query_time,
        )

        combined = (
            all_neighbors
            + fraud_neighbors
            + legitimate_neighbors
        )

        unique_ids = {
            neighbor["historical_id"]
            for neighbor in combined
        }

        evidence = {
            "schema_version": "1.0",
            "case_id": str(case_id),
            "query_time": (
                query_time.isoformat()
            ),
            "retrieval_method": (
                "Exact FAISS nearest neighbors"
            ),
            "distance_metric": (
                "squared_l2"
            ),
            "vector_dimension": (
                self.dimension
            ),
            "historical_corpus": {
                "transactions": (
                    len(self.metadata)
                ),
                "start": self.config[
                    "historical_start"
                ],
                "end": self.config[
                    "historical_end"
                ],
                "data_type": "synthetic",
            },
            "query_features": {
                feature: json_value(
                    data.iloc[0][feature]
                )
                for feature in self.features
            },
            "similar_cases": {
                "all": all_neighbors,
                "fraud": fraud_neighbors,
                "legitimate": (
                    legitimate_neighbors
                ),
            },
            "retrieval_summary": {
                "all_count": len(
                    all_neighbors
                ),
                "fraud_count": len(
                    fraud_neighbors
                ),
                "legitimate_count": len(
                    legitimate_neighbors
                ),
                "total_retrieved": len(
                    combined
                ),
                "unique_historical_cases": (
                    len(unique_ids)
                ),
                "overlapping_results": (
                    len(combined)
                    - len(unique_ids)
                ),
                "retrieval_time_ms": (
                    perf_counter()
                    - start_time
                ) * 1000,
            },
            "limitations": [
                "Historical labels are synthetic.",
                "Label adjudication timestamps "
                "are unavailable.",
                "Class-specific results are not "
                "representative samples.",
                "Similarity does not establish fraud.",
                "Distance is not a calibrated "
                "probability.",
                "The same case may appear in "
                "multiple retrieval groups.",
                "Queries must follow the historical "
                "corpus cutoff.",
            ],
        }

        json.dumps(
            evidence,
            allow_nan=False,
        )

        return evidence

    @staticmethod
    def save(evidence, output_path):

        output_path = Path(output_path)

        output_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        with output_path.open(
            "w",
            encoding="utf-8",
        ) as file:

            json.dump(
                evidence,
                file,
                indent=4,
                ensure_ascii=False,
                allow_nan=False,
            )

        return output_path