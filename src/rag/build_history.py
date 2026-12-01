import json
import gc

from pathlib import Path
from time import perf_counter

import faiss
import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    StandardScaler,
    OneHotEncoder,
)

from src.preprocessing.feature_engineering import (
    load_data,
    create_basic_features,
    create_behavioral_features,
)

from src.preprocessing.advanced_features import (
    create_advanced_features,
    validate_advanced_features,
)


ROOT = Path(__file__).resolve().parents[2]

INDEX_DIR = ROOT / "indexes" / "historical"

RESULTS_DIR = ROOT / "results" / "rag"


RETRIEVAL_FEATURES = [
    "amt",
    "hour",
    "category",
    "distance_km",
    "previous_tx_count",
    "previous_avg_amt",
    "previous_std_amt",
    "amount_ratio",
    "amount_zscore",
    "amount_to_max_ratio",
    "minutes_since_last_tx",
    "tx_count_last_1h",
    "tx_count_last_24h",
    "tx_count_last_7d",
    "amount_sum_last_1h",
    "amount_sum_last_24h",
    "amount_sum_last_7d",
    "category_amount_ratio",
    "is_new_merchant",
    "hour_frequency",
]


LOG_FEATURES = [
    "amt",
    "distance_km",
    "previous_tx_count",
    "previous_avg_amt",
    "previous_std_amt",
    "amount_ratio",
    "amount_to_max_ratio",
    "minutes_since_last_tx",
    "tx_count_last_1h",
    "tx_count_last_24h",
    "tx_count_last_7d",
    "amount_sum_last_1h",
    "amount_sum_last_24h",
    "amount_sum_last_7d",
    "category_amount_ratio",
]


LINEAR_FEATURES = [
    "amount_zscore",
    "hour_frequency",
]


def prepare_retrieval_features(data):

    missing = [
        feature
        for feature in RETRIEVAL_FEATURES
        if feature not in data.columns
    ]

    if missing:

        raise ValueError(
            f"Missing retrieval features: {missing}"
        )

    result = data[
        RETRIEVAL_FEATURES
    ].copy()

    for feature in LOG_FEATURES:

        values = pd.to_numeric(
            result[feature],
            errors="raise",
        ).astype("float64")

        if (values.dropna() < 0).any():

            raise ValueError(
                f"Negative values in {feature}"
            )

        result[feature] = np.log1p(values)

    for feature in LINEAR_FEATURES:

        result[feature] = pd.to_numeric(
            result[feature],
            errors="raise",
        ).astype("float64")

    hours = pd.to_numeric(
        result["hour"],
        errors="raise",
    )

    if (
        hours.isna().any()
        or not hours.between(0, 23).all()
        or not (hours % 1 == 0).all()
    ):

        raise ValueError("Invalid hour values")

    result["hour_sin"] = np.sin(
        2 * np.pi * hours / 24
    )

    result["hour_cos"] = np.cos(
        2 * np.pi * hours / 24
    )

    result["is_new_merchant"] = pd.to_numeric(
        result["is_new_merchant"],
        errors="raise",
    ).astype("float64")

    if not result["is_new_merchant"].isin(
        [0, 1]
    ).all():

        raise ValueError(
            "Invalid new merchant values"
        )

    if result["category"].isna().any():

        raise ValueError("Missing category")

    result["category"] = result[
        "category"
    ].astype(str)

    result = result.drop(
        columns=["hour"]
    )

    numeric = result.select_dtypes(
        include=[np.number]
    )

    if np.isinf(numeric.to_numpy()).any():

        raise ValueError(
            "Infinite retrieval features"
        )

    return result


def create_preprocessor():

    numeric_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(
                    strategy="median",
                    add_indicator=True,
                ),
            ),
            (
                "scaler",
                StandardScaler(),
            ),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            (
                "encoder",
                OneHotEncoder(
                    handle_unknown="error",
                    sparse_output=False,
                    dtype=np.float32,
                ),
            ),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numeric",
                numeric_pipeline,
                LOG_FEATURES + LINEAR_FEATURES,
            ),
            (
                "category",
                categorical_pipeline,
                ["category"],
            ),
            (
                "cyclical",
                "passthrough",
                ["hour_sin", "hour_cos"],
            ),
            (
                "binary",
                "passthrough",
                ["is_new_merchant"],
            ),
        ],
        remainder="drop",
        sparse_threshold=0,
    )

    return preprocessor


def load_historical_data():

    print("\nLoading historical dataset...")

    data = load_data("fraudTrain.csv")

    assert len(data) == 1296675

    assert data["trans_num"].is_unique

    assert data[
        "trans_date_trans_time"
    ].notna().all()

    assert data["is_fraud"].isin(
        [0, 1]
    ).all()

    data = data.sort_values(
        "trans_date_trans_time",
        kind="stable",
    ).reset_index(drop=True)

    cutoff_position = int(
        len(data) * 0.64
    )

    cutoff_time = data.iloc[
        cutoff_position
    ]["trans_date_trans_time"]

    history = data.loc[
        data["trans_date_trans_time"]
        < cutoff_time
    ].copy()

    history = history.reset_index(
        drop=True
    )

    del data

    gc.collect()

    assert len(history) == 829872

    assert int(
        history["is_fraud"].sum()
    ) == 4797

    assert history[
        "trans_date_trans_time"
    ].max() < cutoff_time

    print(
        f"[PASS] Historical transactions: "
        f"{len(history):,}"
    )

    print(
        f"[PASS] Historical fraud: "
        f"{history['is_fraud'].sum():,}"
    )

    print(
        f"[PASS] Historical cutoff: "
        f"{cutoff_time}"
    )

    return history, cutoff_time


def build_index(vectors, row_ids):

    dimension = vectors.shape[1]

    index = faiss.IndexIDMap2(
        faiss.IndexFlatL2(dimension)
    )

    vectors = np.ascontiguousarray(
        vectors,
        dtype=np.float32,
    )

    row_ids = np.ascontiguousarray(
        row_ids,
        dtype=np.int64,
    )

    index.add_with_ids(
        vectors,
        row_ids,
    )

    assert index.ntotal == len(row_ids)

    return index


def main():

    start_time = perf_counter()

    INDEX_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    faiss.omp_set_num_threads(8)

    print("=" * 65)
    print("HISTORICAL RETRIEVAL DATABASE")
    print("=" * 65)

    history, cutoff_time = (
        load_historical_data()
    )

    print("\nCreating historical features...")

    labels = history["is_fraud"].copy()

    history = history.drop(
        columns=["is_fraud"]
    )

    history = create_basic_features(
        history
    )

    history = create_behavioral_features(
        history
    )

    history = create_advanced_features(
        history
    )

    validate_advanced_features(history)

    assert len(history) == len(labels)

    assert history.index.equals(
        labels.index
    )

    print("\nPreparing retrieval features...")

    retrieval_data = (
        prepare_retrieval_features(
            history
        )
    )

    preprocessor = create_preprocessor()

    vectors = preprocessor.fit_transform(
        retrieval_data
    )

    vectors = np.ascontiguousarray(
        vectors,
        dtype=np.float32,
    )

    assert vectors.ndim == 2

    assert vectors.shape[0] == len(
        history
    )

    assert np.isfinite(vectors).all()

    print(
        f"[PASS] Vector shape: "
        f"{vectors.shape}"
    )

    print(
        f"[PASS] Vector memory: "
        f"{vectors.nbytes / 1024**2:.2f} MiB"
    )

    row_ids = np.arange(
        len(history),
        dtype=np.int64,
    )

    metadata = history[
        [
            "trans_date_trans_time",
            *RETRIEVAL_FEATURES,
        ]
    ].copy()

    metadata.insert(
        0,
        "historical_id",
        row_ids,
    )

    metadata["historical_label"] = (
        labels.to_numpy(
            dtype=np.int8
        )
    )

    fraud_mask = (
        labels.to_numpy() == 1
    )

    legitimate_mask = (
        labels.to_numpy() == 0
    )

    del history
    del retrieval_data

    gc.collect()

    print("\nBuilding FAISS indexes...")

    index_groups = {
        "all": np.ones(
            len(vectors),
            dtype=bool,
        ),
        "fraud": fraud_mask,
        "legitimate": legitimate_mask,
    }

    index_summary = []

    verification = []

    for name, mask in index_groups.items():

        selected_vectors = vectors[mask]

        selected_ids = row_ids[mask]

        index = build_index(
            selected_vectors,
            selected_ids,
        )

        index_path = (
            INDEX_DIR / f"{name}.faiss"
        )

        faiss.write_index(
            index,
            str(index_path),
        )

        expected_count = len(
            selected_ids
        )

        assert index.ntotal == expected_count

        del index

        restored_index = faiss.read_index(
            str(index_path)
        )

        assert (
            restored_index.ntotal
            == expected_count
        )

        assert (
            restored_index.d
            == vectors.shape[1]
        )

        stored_ids = faiss.vector_to_array(
            restored_index.id_map
        )

        assert np.array_equal(
            stored_ids,
            selected_ids,
        )

        sample_vectors = (
            selected_vectors[:10]
        )

        distances, neighbors = (
            restored_index.search(
                sample_vectors,
                1,
            )
        )

        assert np.isfinite(
            distances
        ).all()

        assert (distances >= 0).all()

        assert np.allclose(
            distances,
            0,
            atol=1e-3,
            rtol=0,
        )

        assert mask[
            neighbors.ravel()
        ].all()

        index_summary.append(
            {
                "Index": name,
                "Transactions": expected_count,
                "Dimensions": vectors.shape[1],
                "File_Size_MiB": (
                    index_path.stat().st_size
                    / 1024**2
                ),
            }
        )

        verification.extend(
            [
                {
                    "Check": (
                        f"{name}: index count"
                    ),
                    "Passed": True,
                },
                {
                    "Check": (
                        f"{name}: dimensions"
                    ),
                    "Passed": True,
                },
                {
                    "Check": (
                        f"{name}: ID mapping"
                    ),
                    "Passed": True,
                },
                {
                    "Check": (
                        f"{name}: nearest neighbor"
                    ),
                    "Passed": True,
                },
            ]
        )

        print(
            f"[PASS] {name}: "
            f"{expected_count:,} vectors"
        )

        del restored_index
        del selected_vectors
        del selected_ids

        gc.collect()

    print("\nSaving historical metadata...")

    metadata_path = (
        INDEX_DIR / "metadata.parquet"
    )

    metadata.to_parquet(
        metadata_path,
        index=False,
    )

    joblib.dump(
        preprocessor,
        INDEX_DIR / "preprocessor.joblib",
    )

    config = {
        "schema_version": "1.0",
        "data_source": "fraudTrain.csv",
        "data_type": "synthetic",
        "index_type": "IndexIDMap2(IndexFlatL2)",
        "distance_metric": "squared_l2",
        "training_fraction": 0.64,
        "historical_transactions": len(
            metadata
        ),
        "fraud_transactions": int(
            fraud_mask.sum()
        ),
        "legitimate_transactions": int(
            legitimate_mask.sum()
        ),
        "retrieval_features": RETRIEVAL_FEATURES,
        "log_features": LOG_FEATURES,
        "linear_features": LINEAR_FEATURES,
        "vector_dimension": vectors.shape[1],
        "historical_start": str(
            metadata[
                "trans_date_trans_time"
            ].min()
        ),
        "historical_end": str(
            metadata[
                "trans_date_trans_time"
            ].max()
        ),
        "cutoff_time": str(cutoff_time),
        "strict_prior_required": True,
        "independent_test_used": False,
        "label_used_in_distance": False,
        "label_availability_verified": False,
        "limitations": [
            "Historical labels are synthetic.",
            "Label adjudication timestamps are unavailable.",
            "Class-specific retrieval is not representative sampling.",
            "Similarity does not establish fraud.",
            "Distance is not a calibrated probability.",
        ],
    }

    with (
        INDEX_DIR / "config.json"
    ).open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            config,
            file,
            indent=4,
            allow_nan=False,
        )

    print("\nVerifying saved artifacts...")

    restored_metadata = pd.read_parquet(
        metadata_path
    )

    restored_preprocessor = joblib.load(
        INDEX_DIR / "preprocessor.joblib"
    )

    sample = metadata.iloc[:100]

    restored_vectors = (
        restored_preprocessor.transform(
            prepare_retrieval_features(
                sample
            )
        )
    )

    forbidden_columns = {
        "cc_num",
        "first",
        "last",
        "street",
        "dob",
        "gender",
        "age",
        "trans_num",
        "is_fraud",
    }

    checks = {
        "Historical row count": (
            len(metadata) == 829872
        ),
        "Historical fraud count": (
            int(fraud_mask.sum()) == 4797
        ),
        "Historical legitimate count": (
            int(legitimate_mask.sum())
            == 825075
        ),
        "Chronological cutoff": (
            metadata[
                "trans_date_trans_time"
            ].max() < cutoff_time
        ),
        "Unique historical IDs": (
            metadata[
                "historical_id"
            ].is_unique
        ),
        "Metadata ID alignment": (
            np.array_equal(
                metadata[
                    "historical_id"
                ].to_numpy(),
                row_ids,
            )
        ),
        "Sensitive column exclusion": (
            not forbidden_columns.intersection(
                metadata.columns
            )
        ),
        "Finite vectors": (
            np.isfinite(vectors).all()
        ),
        "Metadata round trip": (
            metadata.equals(
                restored_metadata
            )
        ),
        "Preprocessor round trip": (
            np.allclose(
                restored_vectors,
                vectors[:100],
                atol=1e-6,
                rtol=1e-6,
            )
        ),
    }

    for name, passed in checks.items():

        passed = bool(passed)

        verification.append(
            {
                "Check": name,
                "Passed": passed,
            }
        )

        print(
            f"[{'PASS' if passed else 'FAIL'}] "
            f"{name}"
        )

    summary_df = pd.DataFrame(
        index_summary
    )

    verification_df = pd.DataFrame(
        verification
    )

    summary_df.to_csv(
        RESULTS_DIR
        / "historical_index_summary.csv",
        index=False,
    )

    verification_df.to_csv(
        RESULTS_DIR
        / "historical_verification.csv",
        index=False,
    )

    print("\n" + "=" * 65)
    print("HISTORICAL INDEX SUMMARY")
    print("=" * 65)

    print(
        summary_df.to_string(
            index=False
        )
    )

    passed_count = int(
        verification_df["Passed"].sum()
    )

    total_checks = len(
        verification_df
    )

    print(
        f"\nVerification: "
        f"{passed_count}/{total_checks}"
    )

    assert verification_df[
        "Passed"
    ].all()

    print(
        f"Total execution time: "
        f"{perf_counter() - start_time:.2f} s"
    )

    print(
        "[PASS] Historical database "
        "created successfully"
    )


if __name__ == "__main__":

    main()