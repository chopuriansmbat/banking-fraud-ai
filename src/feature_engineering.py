from pathlib import Path

import numpy as np
import pandas as pd


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"


def load_data(filename):
    """Load transactions and convert timestamps."""

    path = DATA_DIR / filename

    df = pd.read_csv(
        path,
        dtype={"cc_num": "string", "zip": "string"}
    )

    df["trans_date_trans_time"] = pd.to_datetime(
        df["trans_date_trans_time"]
    )

    df["dob"] = pd.to_datetime(df["dob"])

    return df


def create_basic_features(df):
    """Create features using only current transaction data."""

    df = df.copy()

    transaction_time = df["trans_date_trans_time"]

    # Time-based features
    df["hour"] = transaction_time.dt.hour
    df["day_of_week"] = transaction_time.dt.day_of_week
    df["month"] = transaction_time.dt.month
    df["is_weekend"] = (
        df["day_of_week"] >= 5
    ).astype(int)

    # Cardholder age at transaction date
    birthday_passed = (
        (transaction_time.dt.month > df["dob"].dt.month)
        | (
            (transaction_time.dt.month == df["dob"].dt.month)
            & (transaction_time.dt.day >= df["dob"].dt.day)
        )
    )

    df["age"] = (
        transaction_time.dt.year
        - df["dob"].dt.year
        - (~birthday_passed).astype(int)
    )

    # Home-to-merchant distance (Haversine)
    lat1 = np.radians(df["lat"])
    lon1 = np.radians(df["long"])
    lat2 = np.radians(df["merch_lat"])
    lon2 = np.radians(df["merch_long"])

    dlat = lat2 - lat1
    dlon = lon2 - lon1

    a = (
        np.sin(dlat / 2) ** 2
        + np.cos(lat1)
        * np.cos(lat2)
        * np.sin(dlon / 2) ** 2
    )

    a = np.clip(a, 0, 1)

    df["distance_km"] = (
        2 * 6371 * np.arcsin(np.sqrt(a))
    )

    return df


def create_behavioral_features(df):
    """Calculate card history using strictly earlier transactions."""

    df = df.copy()

    # Preserve original row order
    df["_original_order"] = np.arange(len(df))

    # Sort transactions chronologically
    df = df.sort_values(
        ["trans_date_trans_time", "_original_order"]
    ).reset_index(drop=True)

    # Group transactions by card and timestamp
    timestamp_groups = df.groupby(
        ["cc_num", "trans_date_trans_time"],
        sort=False
    )

    df["_group_count"] = timestamp_groups["amt"].transform("size")
    df["_group_amount"] = timestamp_groups["amt"].transform("sum")

    # Keep one row per card and timestamp
    history = df.drop_duplicates(
        subset=["cc_num", "trans_date_trans_time"]
    ).copy()

    history = history.sort_values(
        ["cc_num", "trans_date_trans_time"]
    )

    card_groups = history.groupby("cc_num", sort=False)


    # Time since the previous transaction
    history["_previous_tx_time"] = (
        card_groups["trans_date_trans_time"].shift(1)
    )

    history["minutes_since_last_tx"] = (
        (
            history["trans_date_trans_time"]
            - history["_previous_tx_time"]
        ).dt.total_seconds() / 60
    )


    # Transaction velocity features
    history["tx_count_last_1h"] = 0
    history["tx_count_last_24h"] = 0
    history["amount_sum_last_24h"] = 0.0

    # Process each card separately
    for card, group in history.groupby("cc_num", sort=False):

        times = group["trans_date_trans_time"].to_numpy(
            dtype="datetime64[ns]"
        )

        counts = group["_group_count"].to_numpy()
        amounts = group["_group_amount"].to_numpy()

        # Start of the 1-hour and 24-hour windows
        start_1h = np.searchsorted(
            times,
            times - np.timedelta64(1, "h"),
            side="left"
        )

        start_24h = np.searchsorted(
            times,
            times - np.timedelta64(24, "h"),
            side="left"
        )

        # Cumulative totals, with a leading zero
        cumulative_counts = np.concatenate(
            ([0], np.cumsum(counts))
        )

        cumulative_amounts = np.concatenate(
            ([0.0], np.cumsum(amounts))
        )

        positions = np.arange(len(group))

        count_1h = (
            cumulative_counts[positions]
            - cumulative_counts[start_1h]
        )

        count_24h = (
            cumulative_counts[positions]
            - cumulative_counts[start_24h]
        )

        amount_24h = (
            cumulative_amounts[positions]
            - cumulative_amounts[start_24h]
        )

        history.loc[group.index, "tx_count_last_1h"] = count_1h
        history.loc[group.index, "tx_count_last_24h"] = count_24h
        history.loc[group.index, "amount_sum_last_24h"] = amount_24h


    # Historical count, excluding current timestamp
    history["previous_tx_count"] = (
        card_groups["_group_count"].cumsum()
        - history["_group_count"]
    )

    # Historical amount, excluding current timestamp
    history["_previous_amount_sum"] = (
        card_groups["_group_amount"].cumsum()
        - history["_group_amount"]
    )

    # Historical average
    history["previous_avg_amt"] = (
        history["_previous_amount_sum"]
        / history["previous_tx_count"].replace(0, np.nan)
    )

    # Merge historical values back to all transactions
    df = df.merge(
        history[
            [
                "cc_num",
                "trans_date_trans_time",
                "previous_tx_count",
                "previous_avg_amt",
                "minutes_since_last_tx",
                "tx_count_last_1h",
                "tx_count_last_24h",
                "amount_sum_last_24h"
            ]
        ],
        on=["cc_num", "trans_date_trans_time"],
        how="left",
        validate="many_to_one"
    )

    # Current amount relative to previous average
    df["amount_ratio"] = (
        df["amt"]
        / df["previous_avg_amt"].replace(0, np.nan)
    )

    # Restore original order
    df = df.sort_values("_original_order")

    df = df.drop(
        columns=[
            "_original_order",
            "_group_count",
            "_group_amount"
        ]
    ).reset_index(drop=True)

    return df



if __name__ == "__main__":

    df = load_data("fraudTrain.csv")

    # Step 1: Basic features
    df = create_basic_features(df)

    # Step 2: Behavioral features
    df = create_behavioral_features(df)

    new_features = [
        "hour",
        "day_of_week",
        "month",
        "is_weekend",
        "age",
        "distance_km",
        "previous_tx_count",
        "previous_avg_amt",
        "amount_ratio",
        "minutes_since_last_tx",
        "tx_count_last_1h",
        "tx_count_last_24h",
        "amount_sum_last_24h"
    ]

    print("\n=== DATASET SHAPE ===")
    print(df.shape)

    print("\n=== NEW FEATURES ===")
    print(df[new_features].head(10).to_string(index=False))

    print("\n=== MISSING VALUES ===")
    print(df[new_features].isna().sum())

    print("\n=== FEATURE SUMMARY ===")
    print(df[new_features].describe().round(2))

    print("\n=== FIRST TRANSACTION CHECK ===")
    first_transactions = df[df["previous_tx_count"] == 0]

    print("First transactions:", len(first_transactions))
    print(
        first_transactions[
            ["previous_tx_count", "previous_avg_amt", "amount_ratio"]
        ].head(10).to_string(index=False)
    )

    # Validate behavioral feature calculations
    print("\n=== BEHAVIORAL FEATURE VALIDATION ===")

    # Select the first card
    sample_card = df["cc_num"].iloc[0]

    # Get the first 5 transactions of that card
    sample = (
        df[df["cc_num"] == sample_card]
        .sort_values("trans_date_trans_time")
        .head(5)
    )

    columns = [
    "trans_date_trans_time",
    "amt",
    "previous_tx_count",
    "previous_avg_amt",
    "amount_ratio",
    "minutes_since_last_tx"
]

    print(sample[columns].to_string(index=False))


    print("\n=== FINAL FEATURE VALIDATION ===")

    print("Total rows:", len(df))
    print("Unique cards:", df["cc_num"].nunique())

    print(
        "Negative 1h counts:",
        (df["tx_count_last_1h"] < 0).sum()
    )

    print(
        "Negative 24h counts:",
        (df["tx_count_last_24h"] < 0).sum()
    )

    print(
        "1h count greater than 24h count:",
        (
            df["tx_count_last_1h"]
            > df["tx_count_last_24h"]
        ).sum()
    )

    print(
        "Negative 24h amounts:",
        (df["amount_sum_last_24h"] < -1e-6).sum()
    )

    print(
        "Negative time differences:",
        (df["minutes_since_last_tx"] < 0).sum()
    )

    print(
        "Missing history for first transactions:",
        df.loc[
            df["previous_tx_count"] == 0,
            "minutes_since_last_tx"
        ].isna().sum()
    )
