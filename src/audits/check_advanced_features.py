from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from src.preprocessing.feature_engineering import (
    load_data,
    create_basic_features,
    create_behavioral_features,
)

from src.preprocessing.advanced_features import (
    ADVANCED_FEATURES,
    create_advanced_features,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]

RESULTS_DIR = PROJECT_ROOT / "results" / "advanced_audit"

TIME_COLUMN = "trans_date_trans_time"

RANDOM_SAMPLE_SIZE = 1000
RANDOM_STATE = 42

RTOL = 1e-6
ATOL = 1e-6


BEHAVIORAL_FEATURES = [
    "previous_tx_count",
    "previous_avg_amt",
    "amount_ratio",
    "minutes_since_last_tx",
    "tx_count_last_1h",
    "tx_count_last_24h",
    "amount_sum_last_24h",
]


def safe_divide(numerator, denominator):

    if pd.isna(denominator) or denominator <= 0:
        return np.nan

    return numerator / denominator


def recalculate_features(df):

    # Remove previously calculated historical features.

    df = df.drop(
        columns=BEHAVIORAL_FEATURES + list(ADVANCED_FEATURES),
        errors="ignore",
    ).copy()

    # Recalculate historical features from available data.

    df = create_behavioral_features(df)

    df = create_advanced_features(df)

    return df


def independent_calculation(row, card_history):

    timestamp = row[TIME_COLUMN]
    amount = float(row["amt"])

    # Only strictly earlier transactions.

    history = card_history[
        card_history[TIME_COLUMN] < timestamp
    ]

    count = len(history)

    previous_mean = history["amt"].mean()
    previous_std = history["amt"].std(ddof=1)
    previous_max = history["amt"].max()

    category_history = history[
        history["category"] == row["category"]
    ]

    merchant_history = history[
        history["merchant"] == row["merchant"]
    ]

    hour_history = history[
        history["hour"] == row["hour"]
    ]

    category_count = len(category_history)
    category_mean = category_history["amt"].mean()

    merchant_count = len(merchant_history)
    hour_count = len(hour_history)

    last_1h = history[
        history[TIME_COLUMN]
        >= timestamp - pd.Timedelta(hours=1)
    ]

    last_7d = history[
        history[TIME_COLUMN]
        >= timestamp - pd.Timedelta(days=7)
    ]

    return {
        "previous_std_amt": previous_std,

        "amount_zscore": safe_divide(
            amount - previous_mean,
            previous_std,
        ),

        "previous_max_amt": previous_max,

        "amount_to_max_ratio": safe_divide(
            amount,
            previous_max,
        ),

        "previous_category_count": category_count,

        "category_frequency": safe_divide(
            category_count,
            count,
        ),

        "category_avg_amt": category_mean,

        "category_amount_ratio": safe_divide(
            amount,
            category_mean,
        ),

        "previous_merchant_count": merchant_count,

        "merchant_frequency": safe_divide(
            merchant_count,
            count,
        ),

        "is_new_merchant": int(
            merchant_count == 0
        ),

        "amount_sum_last_1h": last_1h["amt"].sum(),

        "amount_sum_last_7d": last_7d["amt"].sum(),

        "tx_count_last_7d": len(last_7d),

        "hour_frequency": safe_divide(
            hour_count,
            count,
        ),
    }


def audit_transactions(
    sample,
    card_groups,
    audit_name,
):

    print(f"\n=== {audit_name} ===")

    mismatches = []

    feature_errors = {
        feature: 0
        for feature in ADVANCED_FEATURES
    }

    total_checks = 0

    for index, row in sample.iterrows():

        card_history = card_groups[
            row["cc_num"]
        ]

        expected = independent_calculation(
            row,
            card_history,
        )

        for feature in ADVANCED_FEATURES:

            actual = float(row[feature])

            expected_value = float(
                expected[feature]
            )

            total_checks += 1

            match = np.isclose(
                actual,
                expected_value,
                rtol=RTOL,
                atol=ATOL,
                equal_nan=True,
            )

            if not match:

                feature_errors[feature] += 1

                mismatches.append({
                    "Audit": audit_name,
                    "Transaction_Index": index,
                    "Feature": feature,
                    "Expected": expected_value,
                    "Actual": actual,
                })

    print("Transactions:", len(sample))
    print("Total checks:", total_checks)
    print("Mismatches:", len(mismatches))

    for feature, errors in feature_errors.items():

        if total_checks == 0:
            status = "SKIPPED"
        else:
            status = "PASS" if errors == 0 else "FAIL"

        print(
            f"{status}: {feature}"
            f" | Errors: {errors}"
        )

    status = (
        "SKIPPED"
        if total_checks == 0
        else "PASS"
        if not mismatches
        else "FAIL"
    )

    return {
        "Audit": audit_name,
        "Transactions": len(sample),
        "Checks": total_checks,
        "Mismatches": len(mismatches),
        "Status": status,
    }, mismatches


def create_synthetic_data():

    start = pd.Timestamp(
        "2020-01-01 00:00:00"
    )

    offsets = [
        pd.Timedelta(seconds=0),
        pd.Timedelta(seconds=1),
        pd.Timedelta(days=6, hours=23),

        pd.Timedelta(
            days=6,
            hours=23,
            seconds=1,
        ),

        pd.Timedelta(days=7),
        pd.Timedelta(days=7),

        pd.Timedelta(
            days=7,
            seconds=1,
        ),

        pd.Timedelta(days=8),
    ]

    timestamps = [
        start + offset
        for offset in offsets
    ]

    df = pd.DataFrame({

        "cc_num": ["test_card"] * 8,

        TIME_COLUMN: timestamps,

        "amt": [
            10.0,
            20.0,
            30.0,
            40.0,
            50.0,
            60.0,
            70.0,
            80.0,
        ],

        "category": [
            "food",
            "food",
            "shopping",
            "food",
            "food",
            "food",
            "shopping",
            "food",
        ],

        "merchant": [
            "A", "A", "B", "A",
            "A", "A", "B", "A",
        ],

        "is_fraud": [
            0, 0, 0, 0,
            1, 0, 1, 0,
        ],
    })

    df["hour"] = df[TIME_COLUMN].dt.hour

    counts = []
    means = []

    for _, row in df.iterrows():

        history = df[
            df[TIME_COLUMN] < row[TIME_COLUMN]
        ]

        counts.append(len(history))
        means.append(history["amt"].mean())

    df["previous_tx_count"] = counts
    df["previous_avg_amt"] = means

    return df


def synthetic_boundary_audit():

    print("\n=== SYNTHETIC BOUNDARY AUDIT ===")

    raw = create_synthetic_data()

    result = create_advanced_features(raw)

    groups = {
        "test_card": raw,
    }

    summary, errors = audit_transactions(
        result,
        groups,
        "Synthetic Transaction Audit",
    )

    checks = {

        "Exact 1h boundary included": (
            np.isclose(
                result.loc[4, "amount_sum_last_1h"],
                70.0,
            )
        ),

        "Exact 7d boundary included": (
            np.isclose(
                result.loc[4, "amount_sum_last_7d"],
                100.0,
            )
        ),

        "Same timestamp excluded from 7d count": (
            result.loc[4, "tx_count_last_7d"] == 4
            and result.loc[5, "tx_count_last_7d"] == 4
        ),

        "Same timestamp excluded from merchant count": (
            result.loc[4, "previous_merchant_count"] == 3
            and result.loc[5, "previous_merchant_count"] == 3
        ),

        "Outside 1h boundary excluded": (
            np.isclose(
                result.loc[6, "amount_sum_last_1h"],
                150.0,
            )
        ),

        "Outside 7d boundary excluded": (
            np.isclose(
                result.loc[6, "amount_sum_last_7d"],
                200.0,
            )
        ),
    }

    for name, passed in checks.items():

        print(
            f"{'PASS' if passed else 'FAIL'}: {name}"
        )

        if not passed:

            errors.append({
                "Audit": "Explicit Boundary Checks",
                "Transaction_Index": None,
                "Feature": name,
                "Expected": True,
                "Actual": False,
            })

    failed = sum(
        not passed
        for passed in checks.values()
    )

    boundary_summary = {
        "Audit": "Explicit Boundary Checks",
        "Transactions": len(raw),
        "Checks": len(checks),
        "Mismatches": failed,
        "Status": "PASS" if failed == 0 else "FAIL",
    }

    return [summary, boundary_summary], errors


def compare_feature_frames(
    expected,
    actual,
    audit_name,
    features=None,
):

    print(f"\n=== {audit_name} ===")

    if features is None:
        features = ADVANCED_FEATURES

    assert expected.index.equals(actual.index), (
        "Transaction indices do not match"
    )

    errors = []

    for feature in features:

        matches = np.isclose(

            expected[feature].to_numpy(
                dtype=float
            ),

            actual[feature].to_numpy(
                dtype=float
            ),

            rtol=RTOL,
            atol=ATOL,
            equal_nan=True,
        )

        error_count = int(
            (~matches).sum()
        )

        print(
            f"{'PASS' if error_count == 0 else 'FAIL'}"
            f": {feature} | Errors: {error_count}"
        )

        for index in expected.index[~matches]:

            errors.append({

                "Audit": audit_name,

                "Transaction_Index": index,

                "Feature": feature,

                "Expected": expected.loc[
                    index,
                    feature,
                ],

                "Actual": actual.loc[
                    index,
                    feature,
                ],
            })

    total_checks = (
        len(expected) * len(features)
    )

    print("Transactions:", len(expected))
    print("Total checks:", total_checks)
    print("Mismatches:", len(errors))

    return {
        "Audit": audit_name,
        "Transactions": len(expected),
        "Checks": total_checks,
        "Mismatches": len(errors),
        "Status": "PASS" if not errors else "FAIL",
    }, errors



def verify_transaction_identity(expected, actual):

    expected = expected.copy()
    actual = actual.copy()

    assert len(expected) == len(actual), (
        "Transaction count changed"
    )

    assert expected["trans_num"].notna().all(), (
        "Missing expected transaction IDs"
    )

    assert actual["trans_num"].notna().all(), (
        "Missing actual transaction IDs"
    )

    assert expected["trans_num"].is_unique, (
        "Duplicate expected transaction IDs"
    )

    assert actual["trans_num"].is_unique, (
        "Duplicate actual transaction IDs"
    )

    expected_ids = expected["trans_num"].tolist()
    actual_ids = actual["trans_num"].tolist()

    assert set(expected_ids) == set(actual_ids), (
        "Transaction IDs changed"
    )

    # Align transactions using their unique IDs.

    actual = (
        actual
        .set_index("trans_num", drop=False)
        .loc[expected_ids]
        .copy()
    )

    # Restore original indices after ID alignment.

    actual.index = expected.index.copy()

    assert actual.index.equals(expected.index), (
        "Index alignment failed"
    )

    assert np.array_equal(
        expected["trans_num"].to_numpy(),
        actual["trans_num"].to_numpy(),
    ), "Transaction alignment failed"

    return actual


def future_independence_audit(base_df, full_df):

    print("\nPreparing future independence audit...")

    cards = (
        base_df["cc_num"]
        .drop_duplicates()
        .sample(
            n=10,
            random_state=RANDOM_STATE,
        )
    )

    subset = base_df[
        base_df["cc_num"].isin(cards)
    ].copy()

    cutoff = subset[TIME_COLUMN].sort_values().iloc[
        len(subset) // 2
    ]

    prefix = subset[
        subset[TIME_COLUMN] < cutoff
    ].copy()

    assert len(prefix) > 0
    assert len(prefix) < len(subset)

    print("Selected cards:", len(cards))
    print("Cutoff:", cutoff)

    print(
        "Retained transactions:",
        len(prefix),
    )

    print(
        "Removed future transactions:",
        len(subset) - len(prefix),
    )

    # FIX:
    # Remove existing behavioral features
    # before recalculating them.

    recalculated = recalculate_features(
        prefix
    )

    expected = full_df.loc[
        prefix.index
    ]

    recalculated = verify_transaction_identity(
        expected,
        recalculated,
    )

    print(
        "PASS: Original transaction identities preserved"
    )

    features_to_check = (
        BEHAVIORAL_FEATURES
        + list(ADVANCED_FEATURES)
    )

    return compare_feature_frames(
        expected,
        recalculated,
        "Future Independence Audit",
        features=features_to_check,
    )


def target_independence_audit(base_df, full_df):

    print("\nPreparing target independence audit...")

    cards = (
        base_df["cc_num"]
        .drop_duplicates()
        .sample(
            n=10,
            random_state=RANDOM_STATE + 1,
        )
    )

    subset = base_df[
        base_df["cc_num"].isin(cards)
    ].copy()

    print("Selected cards:", len(cards))
    print("Selected transactions:", len(subset))

    expected = full_df.loc[
        subset.index
    ]

    # Completely remove the target column.

    subset = subset.drop(
        columns=["is_fraud"]
    )

    assert "is_fraud" not in subset.columns

    print("PASS: Target column removed")

    # Recalculate both behavioral
    # and advanced features without labels.

    recalculated = recalculate_features(
        subset
    )

    assert "is_fraud" not in recalculated.columns

    recalculated = verify_transaction_identity(
        expected,
        recalculated,
    )

    print(
        "PASS: Original transaction identities preserved"
    )

    features_to_check = (
        BEHAVIORAL_FEATURES
        + list(ADVANCED_FEATURES)
    )

    return compare_feature_frames(
        expected,
        recalculated,
        "Target Independence Audit",
        features=features_to_check,
    )


def main():

    start = perf_counter()

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("=== ADVANCED FEATURE LEAKAGE AUDIT ===")

    print("\nLoading training dataset...")

    base_df = load_data(
        "fraudTrain.csv"
    )

    base_df = create_basic_features(
        base_df
    )

    base_df = create_behavioral_features(
        base_df
    )

    df = create_advanced_features(
        base_df
    )

    print("\nDataset shape:", df.shape)

    history_columns = [
        TIME_COLUMN,
        "amt",
        "category",
        "merchant",
        "hour",
    ]

    card_groups = {
        card: group[history_columns]

        for card, group in df.groupby(
            "cc_num",
            sort=False,
        )
    }

    summaries = []
    all_errors = []

    samples = {

        "Random Transaction Audit": df.sample(
            n=RANDOM_SAMPLE_SIZE,
            random_state=RANDOM_STATE,
        ),

        "First Transaction Audit": df[
            df["previous_tx_count"] == 0
        ],

        "Same Timestamp Audit": df[
            df.duplicated(
                subset=[
                    "cc_num",
                    TIME_COLUMN,
                ],
                keep=False,
            )
        ].head(200),
    }

    extreme_indices = set()

    for feature in [

        "amount_zscore",

        "amount_to_max_ratio",

        "category_amount_ratio",

        "previous_std_amt",
    ]:

        extreme_indices.update(
            df[feature].nlargest(10).index
        )

        extreme_indices.update(
            df[feature].nsmallest(10).index
        )

    samples["Extreme Value Audit"] = df.loc[
        sorted(extreme_indices)
    ]

    for audit_name, sample in samples.items():

        summary, errors = audit_transactions(
            sample,
            card_groups,
            audit_name,
        )

        summaries.append(summary)
        all_errors.extend(errors)

    synthetic_summaries, errors = (
        synthetic_boundary_audit()
    )

    summaries.extend(
        synthetic_summaries
    )

    all_errors.extend(errors)

    summary, errors = future_independence_audit(
        base_df,
        df,
    )

    summaries.append(summary)
    all_errors.extend(errors)

    summary, errors = target_independence_audit(
        base_df,
        df,
    )

    summaries.append(summary)
    all_errors.extend(errors)

    report = pd.DataFrame(
        summaries
    )

    print("\n=== FINAL AUDIT REPORT ===")

    print(
        report.to_string(index=False)
    )

    report.to_csv(

        RESULTS_DIR / "audit_summary.csv",

        index=False,
    )

    pd.DataFrame(

        all_errors,

        columns=[
            "Audit",
            "Transaction_Index",
            "Feature",
            "Expected",
            "Actual",
        ],

    ).to_csv(

        RESULTS_DIR / "mismatches.csv",

        index=False,
    )

    total_checks = int(
        report["Checks"].sum()
    )

    total_errors = int(
        report["Mismatches"].sum()
    )

    passed_audits = int(
        (report["Status"] == "PASS").sum()
    )

    failed_audits = int(
        (report["Status"] == "FAIL").sum()
    )

    skipped_audits = int(
        (report["Status"] == "SKIPPED").sum()
    )

    print("\n=== AUDIT STATISTICS ===")

    print("Total audits:", len(report))

    print("Passed audits:", passed_audits)

    print("Failed audits:", failed_audits)

    print("Skipped audits:", skipped_audits)

    print("Total checks:", total_checks)

    print("Total mismatches:", total_errors)

    print("\nOutput directory:", RESULTS_DIR)

    elapsed = perf_counter() - start

    print(
        f"Execution time: {elapsed:.2f} seconds"
    )

    if total_errors != 0 or failed_audits != 0:

        raise AssertionError(
            "Advanced feature audit failed"
        )

    if skipped_audits > 0:

        print(
            "\nWARNING: Some audits were skipped"
        )

    print(
        "\nSUCCESS: All executed advanced feature "
        "audit checks passed"
    )


if __name__ == "__main__":
    main()
