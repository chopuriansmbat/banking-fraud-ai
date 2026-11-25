import numpy as np
import pandas as pd

from src.preprocessing.feature_engineering import (
    load_data,
    create_basic_features,
    create_behavioral_features
)


def audit_features():

    print("\n=== LOADING DATA ===")

    df = load_data("fraudTrain.csv")
    df = create_basic_features(df)
    df = create_behavioral_features(df)

    # Select a card with many transactions
    card = df["cc_num"].value_counts().idxmax()

    card_df = df[
        df["cc_num"] == card
    ].sort_values(
        "trans_date_trans_time",
        kind="stable"
    ).reset_index(drop=True)

    print("\n=== CARD HISTORY ===")
    print("Transactions:", len(card_df))

    # First transaction should have no history
    first = card_df.iloc[0]

    print("\n=== FIRST TRANSACTION CHECK ===")
    print("Previous count:", first["previous_tx_count"])
    print("Previous average:", first["previous_avg_amt"])
    print("Previous 24h amount:", first["amount_sum_last_24h"])

    assert first["previous_tx_count"] == 0
    assert pd.isna(first["previous_avg_amt"])
    assert np.isclose(
        first["amount_sum_last_24h"], 0
    )

    # Verify the second transaction's history
    second = card_df.iloc[1]

    print("\n=== SECOND TRANSACTION CHECK ===")
    print("Previous count:", second["previous_tx_count"])
    print("Previous average:", second["previous_avg_amt"])

    assert second["previous_tx_count"] == 1
    assert np.isclose(
        second["previous_avg_amt"],
        first["amt"]
    )

    # Verify historical sums for a later transaction
    current = card_df.iloc[100]

    current_time = current["trans_date_trans_time"]

    past = card_df[
        card_df["trans_date_trans_time"] < current_time
    ]

    past_24h = past[
        past["trans_date_trans_time"]
        >= current_time - pd.Timedelta(hours=24)
    ]

    expected_sum = past_24h["amt"].sum()

    print("\n=== 24H HISTORY CHECK ===")
    print("Expected:", round(expected_sum, 2))
    print(
        "Calculated:",
        round(current["amount_sum_last_24h"], 2)
    )

    assert np.isclose(
        expected_sum,
        current["amount_sum_last_24h"]
    )

    print("\n=== AUDIT RESULT ===")
    print("All selected checks passed!")


if __name__ == "__main__":
    audit_features()
