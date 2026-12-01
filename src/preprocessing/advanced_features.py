from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from src.preprocessing.feature_engineering import (
    load_data,
    create_basic_features,
    create_behavioral_features,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]

RESULTS_DIR = (
    PROJECT_ROOT / "results" / "advanced_features"
)

TIME_COLUMN = "trans_date_trans_time"

ADVANCED_FEATURES = [
    "previous_std_amt",
    "amount_zscore",
    "previous_max_amt",
    "amount_to_max_ratio",
    "previous_category_count",
    "category_frequency",
    "category_avg_amt",
    "category_amount_ratio",
    "previous_merchant_count",
    "merchant_frequency",
    "is_new_merchant",
    "amount_sum_last_1h",
    "amount_sum_last_7d",
    "tx_count_last_7d",
    "hour_frequency",
]


def safe_ratio(numerator, denominator):

    numerator = np.asarray(
        numerator,
        dtype=np.float64,
    )

    denominator = np.asarray(
        denominator,
        dtype=np.float64,
    )

    result = np.full(
        numerator.shape,
        np.nan,
        dtype=np.float64,
    )

    np.divide(
        numerator,
        denominator,
        out=result,
        where=(
            np.isfinite(denominator)
            & (denominator > 0)
        ),
    )

    return result


def create_amount_and_velocity_features(df):

    print("\nCreating amount and velocity features...")

    n = len(df)

    previous_std = np.full(n, np.nan)
    previous_max = np.full(n, np.nan)

    amount_sum_1h = np.zeros(n)
    amount_sum_7d = np.zeros(n)

    count_7d = np.zeros(
        n,
        dtype=np.int32,
    )

    timestamps = (
        df[TIME_COLUMN]
        .to_numpy(dtype="datetime64[s]")
        .astype(np.int64)
    )

    amounts = df["amt"].to_numpy(
        dtype=np.float64
    )

    card_groups = df.groupby(
        "cc_num",
        sort=False,
        observed=True,
    ).indices

    for positions in card_groups.values():

        positions = np.asarray(positions)

        times = timestamps[positions]
        values = amounts[positions]

        # Strictly earlier transactions only.

        end = np.searchsorted(
            times,
            times,
            side="left",
        )

        cumulative_sum = np.concatenate([
            [0.0],
            np.cumsum(
                values,
                dtype=np.float64,
            ),
        ])

        cumulative_square_sum = np.concatenate([
            [0.0],
            np.cumsum(
                values ** 2,
                dtype=np.float64,
            ),
        ])

        # Historical sample standard deviation.

        valid_std = end >= 2

        counts = end[valid_std]

        sums = cumulative_sum[
            end[valid_std]
        ]

        square_sums = cumulative_square_sum[
            end[valid_std]
        ]

        variance = (
            square_sums
            - (sums ** 2 / counts)
        ) / (counts - 1)

        variance = np.maximum(
            variance,
            0,
        )

        previous_std[
            positions[valid_std]
        ] = np.sqrt(variance)

        # Historical maximum amount.

        running_max = np.maximum.accumulate(
            values
        )

        valid_max = end > 0

        previous_max[
            positions[valid_max]
        ] = running_max[
            end[valid_max] - 1
        ]

        # Previous one-hour window.

        start_1h = np.searchsorted(
            times,
            times - 3600,
            side="left",
        )

        amount_sum_1h[positions] = (
            cumulative_sum[end]
            - cumulative_sum[start_1h]
        )

        # Previous seven-day window.

        start_7d = np.searchsorted(
            times,
            times - 7 * 24 * 3600,
            side="left",
        )

        amount_sum_7d[positions] = (
            cumulative_sum[end]
            - cumulative_sum[start_7d]
        )

        count_7d[positions] = (
            end - start_7d
        )

    df["previous_std_amt"] = previous_std

    df["previous_max_amt"] = previous_max

    df["amount_zscore"] = safe_ratio(
        df["amt"].to_numpy()
        - df["previous_avg_amt"].to_numpy(),
        previous_std,
    )

    df["amount_to_max_ratio"] = safe_ratio(
        amounts,
        previous_max,
    )

    df["amount_sum_last_1h"] = amount_sum_1h

    df["amount_sum_last_7d"] = amount_sum_7d

    df["tx_count_last_7d"] = count_7d

    print("PASS: Amount and velocity features created")

    return df


def calculate_group_history(
    df,
    group_columns,
    calculate_amount_mean=False,
):

    n = len(df)

    previous_count = np.zeros(
        n,
        dtype=np.int32,
    )

    previous_mean = (
        np.full(n, np.nan)
        if calculate_amount_mean
        else None
    )

    timestamps = (
        df[TIME_COLUMN]
        .to_numpy(dtype="datetime64[s]")
        .astype(np.int64)
    )

    amounts = df["amt"].to_numpy(
        dtype=np.float64
    )

    groups = df.groupby(
        group_columns,
        sort=False,
        observed=True,
        dropna=False,
    ).indices

    for positions in groups.values():

        positions = np.asarray(positions)

        times = timestamps[positions]

        end = np.searchsorted(
            times,
            times,
            side="left",
        )

        previous_count[positions] = end

        if calculate_amount_mean:

            values = amounts[positions]

            cumulative_sum = np.concatenate([
                [0.0],
                np.cumsum(
                    values,
                    dtype=np.float64,
                ),
            ])

            valid = end > 0

            previous_mean[
                positions[valid]
            ] = (
                cumulative_sum[end[valid]]
                / end[valid]
            )

    return previous_count, previous_mean


def create_category_features(df):

    print("\nCreating category behavior features...")

    counts, means = calculate_group_history(
        df,
        ["cc_num", "category"],
        calculate_amount_mean=True,
    )

    df["previous_category_count"] = counts

    df["category_avg_amt"] = means

    df["category_frequency"] = safe_ratio(
        counts,
        df["previous_tx_count"],
    )

    df["category_amount_ratio"] = safe_ratio(
        df["amt"],
        means,
    )

    print("PASS: Category features created")

    return df


def create_merchant_features(df):

    print("\nCreating merchant behavior features...")

    counts, _ = calculate_group_history(
        df,
        ["cc_num", "merchant"],
    )

    df["previous_merchant_count"] = counts

    df["merchant_frequency"] = safe_ratio(
        counts,
        df["previous_tx_count"],
    )

    df["is_new_merchant"] = (
        counts == 0
    ).astype(np.int8)

    print("PASS: Merchant features created")

    return df


def create_hour_features(df):

    print("\nCreating time behavior features...")

    counts, _ = calculate_group_history(
        df,
        ["cc_num", "hour"],
    )

    df["hour_frequency"] = safe_ratio(
        counts,
        df["previous_tx_count"],
    )

    print("PASS: Time behavior features created")

    return df


def create_advanced_features(df):

    start_time = perf_counter()

    df = df.copy()

    required_columns = [
        "cc_num",
        "category",
        "merchant",
        "amt",
        "hour",
        TIME_COLUMN,
        "previous_tx_count",
        "previous_avg_amt",
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:

        raise ValueError(
            f"Missing columns: {missing_columns}"
        )

    if not df.index.is_unique:

        raise ValueError(
            "Transaction indices must be unique"
        )

    df[TIME_COLUMN] = pd.to_datetime(
        df[TIME_COLUMN],
        errors="raise",
    )

    if df[TIME_COLUMN].isna().any():

        raise ValueError(
            "Missing transaction timestamps"
        )

    if df["cc_num"].isna().any():

        raise ValueError(
            "Missing card identifiers"
        )

    if not np.isfinite(
        df["amt"].to_numpy(dtype=float)
    ).all():

        raise ValueError(
            "Invalid transaction amounts"
        )

    if (df["amt"] < 0).any():

        raise ValueError(
            "Negative transaction amounts"
        )

    original_index = df.index.copy()

    df = df.sort_values(
        ["cc_num", TIME_COLUMN],
        kind="stable",
    )

    df = create_amount_and_velocity_features(df)

    df = create_category_features(df)

    df = create_merchant_features(df)

    df = create_hour_features(df)

    # Restore original transaction order.

    df = df.loc[original_index]

    elapsed = perf_counter() - start_time

    print("\n=== ADVANCED FEATURES CREATED ===")

    print(
        "New features:",
        len(ADVANCED_FEATURES),
    )

    print(
        f"Processing time: {elapsed:.2f} seconds"
    )

    return df


def validate_advanced_features(df):

    print("\n=== FEATURE VALIDATION ===")

    checks = {}

    checks["All 15 features exist"] = all(
        feature in df.columns
        for feature in ADVANCED_FEATURES
    )

    checks["Unique transaction indices"] = (
        df.index.is_unique
    )

    values = df[
        ADVANCED_FEATURES
    ].to_numpy(dtype=float)

    checks["No infinite values"] = (
        not np.isinf(values).any()
    )

    non_negative_features = [
        "previous_std_amt",
        "previous_max_amt",
        "amount_to_max_ratio",
        "previous_category_count",
        "category_avg_amt",
        "category_amount_ratio",
        "previous_merchant_count",
        "amount_sum_last_1h",
        "amount_sum_last_7d",
        "tx_count_last_7d",
    ]

    checks["Non-negative features valid"] = all(
        (
            df[feature].dropna() >= -1e-8
        ).all()
        for feature in non_negative_features
    )

    frequency_features = [
        "category_frequency",
        "merchant_frequency",
        "hour_frequency",
    ]

    checks["Frequency values between 0 and 1"] = all(
        df[feature].dropna().between(0, 1).all()
        for feature in frequency_features
    )

    checks["Category count <= total history"] = (
        df["previous_category_count"]
        <= df["previous_tx_count"]
    ).all()

    checks["Merchant count <= total history"] = (
        df["previous_merchant_count"]
        <= df["previous_tx_count"]
    ).all()

    checks["7d count <= total history"] = (
        df["tx_count_last_7d"]
        <= df["previous_tx_count"]
    ).all()

    checks["7d count >= 24h count"] = (
        df["tx_count_last_7d"]
        >= df["tx_count_last_24h"]
    ).all()

    checks["7d amount >= 24h amount"] = (
        df["amount_sum_last_7d"] + 1e-6
        >= df["amount_sum_last_24h"]
    ).all()

    checks["24h amount >= 1h amount"] = (
        df["amount_sum_last_24h"] + 1e-6
        >= df["amount_sum_last_1h"]
    ).all()

    checks["New merchant flag is consistent"] = (
        df["is_new_merchant"]
        == (df["previous_merchant_count"] == 0)
    ).all()

    first = df[
        df["previous_tx_count"] == 0
    ]

    checks["First transaction category count is zero"] = (
        first["previous_category_count"] == 0
    ).all()

    checks["First transaction merchant count is zero"] = (
        first["previous_merchant_count"] == 0
    ).all()

    checks["First transaction 7d count is zero"] = (
        first["tx_count_last_7d"] == 0
    ).all()

    checks["First transaction history statistics missing"] = (
        first[[
            "previous_std_amt",
            "previous_max_amt",
            "amount_zscore",
            "amount_to_max_ratio",
            "category_avg_amt",
            "category_amount_ratio",
            "category_frequency",
            "merchant_frequency",
            "hour_frequency",
        ]].isna().all().all()
    )

    passed = 0

    for name, result in checks.items():

        if result:

            print(f"PASS: {name}")
            passed += 1

        else:

            print(f"FAIL: {name}")

    print(
        f"\nPassed checks: {passed}/{len(checks)}"
    )

    if passed != len(checks):

        raise AssertionError(
            "Advanced feature validation failed"
        )

    print(
        "\nSUCCESS: Advanced feature validation passed"
    )


def save_feature_summary(df):

    print("\n=== ADVANCED FEATURE SUMMARY ===")

    rows = []

    for feature in ADVANCED_FEATURES:

        values = df[feature]

        rows.append({
            "Feature": feature,
            "Non_Missing": values.count(),
            "Missing": values.isna().sum(),
            "Missing_Percent": (
                values.isna().mean() * 100
            ),
            "Mean": values.mean(),
            "Median": values.median(),
            "Std": values.std(),
            "Min": values.min(),
            "P95": values.quantile(0.95),
            "P99": values.quantile(0.99),
            "Max": values.max(),
        })

    summary = pd.DataFrame(rows)

    print(
        summary.round(6).to_string(index=False)
    )

    summary.to_csv(
        RESULTS_DIR / "feature_summary.csv",
        index=False,
    )

    # Descriptive analysis only.
    # Fraud labels are not used in feature creation.

    comparison = (
        df.groupby("is_fraud")[
            ADVANCED_FEATURES
        ]
        .agg(["mean", "median"])
        .T
    )

    comparison.columns = [
        "Legitimate",
        "Fraud",
    ]

    print("\n=== FRAUD VS LEGITIMATE ===")

    print(
        comparison.round(6).to_string()
    )

    comparison.to_csv(
        RESULTS_DIR / "fraud_comparison.csv"
    )


def main():

    start_time = perf_counter()

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("=== ADVANCED FEATURE ENGINEERING ===")

    print("\nLoading training dataset...")

    df = load_data("fraudTrain.csv")

    original_rows = len(df)

    print("Original shape:", df.shape)

    print("\nCreating existing basic features...")

    df = create_basic_features(df)

    print("\nCreating existing behavioral features...")

    df = create_behavioral_features(df)

    print(
        "\nShape before advanced features:",
        df.shape,
    )

    original_index = df.index.copy()

    df = create_advanced_features(df)

    assert len(df) == original_rows

    assert df.index.equals(original_index)

    print("\nFinal shape:", df.shape)

    print("PASS: Original row count preserved")
    print("PASS: Original transaction order preserved")

    validate_advanced_features(df)

    save_feature_summary(df)

    print("\n=== SAMPLE ADVANCED FEATURES ===")

    sample = df.sample(
        n=5,
        random_state=42,
    )

    print(
        sample[
            ["amt"] + ADVANCED_FEATURES
        ].round(4).to_string(index=False)
    )

    print("\n=== RESULTS SAVED ===")

    for path in sorted(RESULTS_DIR.iterdir()):

        print(path.name)

    print("\nOutput directory:", RESULTS_DIR)

    elapsed = perf_counter() - start_time

    print(
        f"\nTotal execution time: {elapsed:.2f} seconds"
    )

    print(
        "\nSUCCESS: Advanced feature engineering completed"
    )


if __name__ == "__main__":
    main()
