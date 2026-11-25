import numpy as np
import pandas as pd

from src.preprocessing.prepare_model_data import (
    prepare_data,
    select_features
)


def check_leakage():

    train_df, val_df = prepare_data()

    df = pd.concat(
        [train_df, val_df],
        ignore_index=True
    )

    time_col = "trans_date_trans_time"

    df[time_col] = pd.to_datetime(df[time_col])

    print("\n=== CHECK 1: CHRONOLOGICAL SPLIT ===")

    train_end = pd.to_datetime(
        train_df[time_col]
    ).max()

    val_start = pd.to_datetime(
        val_df[time_col]
    ).min()

    print("Train end:", train_end)
    print("Validation start:", val_start)

    assert train_end < val_start

    print("PASS: No chronological overlap")

    print("\n=== CHECK 2: TRANSACTION OVERLAP ===")

    train_ids = set(train_df["trans_num"])
    val_ids = set(val_df["trans_num"])

    overlap = train_ids.intersection(val_ids)

    print("Overlapping transactions:", len(overlap))

    assert len(overlap) == 0

    print("PASS: No transaction ID overlap")

    print("\n=== CHECK 3: MODEL FEATURES ===")

    X_train, X_val, y_train, y_val = select_features(
        train_df, val_df
    )

    print("Features:", X_train.columns.tolist())

    forbidden = {
        "is_fraud",
        "trans_num",
        "cc_num"
    }

    found = forbidden.intersection(X_train.columns)

    assert len(found) == 0

    print("PASS: Target and listed IDs excluded")

    print("\n=== CHECK 4: HISTORICAL FEATURES ===")

    card_groups = {
        card: group.sort_values(time_col)
        for card, group in df.groupby("cc_num")
    }

    sample = df.sample(
        n=1000,
        random_state=42
    )

    features = [
        "previous_tx_count",
        "previous_avg_amt",
        "amount_ratio",
        "minutes_since_last_tx",
        "tx_count_last_1h",
        "tx_count_last_24h",
        "amount_sum_last_24h"
    ]

    errors = {
        feature: 0
        for feature in features
    }

    for _, row in sample.iterrows():

        current_time = row[time_col]

        card_history = card_groups[row["cc_num"]]

        history = card_history[
            card_history[time_col] < current_time
        ]

        last_1h = history[
            history[time_col] >=
            current_time - pd.Timedelta(hours=1)
        ]

        last_24h = history[
            history[time_col] >=
            current_time - pd.Timedelta(hours=24)
        ]

        previous_avg = history["amt"].mean()

        minutes_since_last = np.nan

        if not history.empty:

            minutes_since_last = (
                current_time - history[time_col].max()
            ).total_seconds() / 60

        expected = {
            "previous_tx_count": len(history),

            "previous_avg_amt": previous_avg,

            "amount_ratio": (
                row["amt"] / previous_avg
                if pd.notna(previous_avg)
                and previous_avg != 0
                else np.nan
            ),

            "minutes_since_last_tx": minutes_since_last,

            "tx_count_last_1h": len(last_1h),

            "tx_count_last_24h": len(last_24h),

            "amount_sum_last_24h": last_24h["amt"].sum()
        }

        for feature, expected_value in expected.items():

            actual_value = row[feature]

            if not np.isclose(
                actual_value,
                expected_value,
                rtol=1e-6,
                atol=1e-6,
                equal_nan=True
            ):

                errors[feature] += 1

                if errors[feature] == 1:

                    print(f"\nMismatch: {feature}")
                    print("Transaction:", row["trans_num"])
                    print("Expected:", expected_value)
                    print("Actual:", actual_value)

    print("\n=== LEAKAGE AUDIT RESULTS ===")

    for feature, count in errors.items():

        status = "PASS" if count == 0 else "CHECK"

        print(
            f"{status}: {feature} | "
            f"Mismatches: {count}/1000"
        )

    print("\nTotal feature checks:", len(features) * 1000)
    print("Total mismatches:", sum(errors.values()))


if __name__ == "__main__":
    check_leakage()
