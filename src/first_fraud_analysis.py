from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ==========================================
# ADVANCED EDA - FIRST VS SUBSEQUENT FRAUD
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "fraudTrain.csv"
OUTPUT_DIR = BASE_DIR / "results" / "figures"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(
    DATA_PATH,
    usecols=[
        "trans_date_trans_time",
        "cc_num",
        "trans_num",
        "amt",
        "is_fraud"
    ],
    dtype={"cc_num": "string"}
)

df["trans_date_trans_time"] = pd.to_datetime(
    df["trans_date_trans_time"]
)

df = df.sort_values(
    ["cc_num", "trans_date_trans_time", "trans_num"],
    kind="mergesort"
).reset_index(drop=True)

# ==========================================
# 1. CLASSIFY FRAUD SEQUENCES
# ==========================================

df["previous_is_fraud"] = (
    df.groupby("cc_num")["is_fraud"].shift(1)
)

df["previous_time"] = (
    df.groupby("cc_num")[
        "trans_date_trans_time"
    ].shift(1)
)

# Flag transactions sharing the previous timestamp.
# Their true ordering may be unknown.
df["same_timestamp_as_previous"] = (
    df["trans_date_trans_time"] == df["previous_time"]
)

df["fraud_group"] = "Legitimate"

first_fraud_mask = (
    (df["is_fraud"] == 1)
    & (df["previous_is_fraud"] != 1).fillna(True)
)

subsequent_fraud_mask = (
    (df["is_fraud"] == 1)
    & (df["previous_is_fraud"] == 1).fillna(False)
)

df.loc[first_fraud_mask, "fraud_group"] = "First Fraud"
df.loc[subsequent_fraud_mask, "fraud_group"] = "Subsequent Fraud"

print("\n=== FRAUD GROUP COUNTS ===")
print(df["fraud_group"].value_counts().to_string())

print("\n=== SAME-TIMESTAMP CHECK ===")
print(
    "Transactions sharing previous timestamp:",
    int(df["same_timestamp_as_previous"].sum())
)

print(
    "Fraud transactions sharing previous timestamp:",
    int(
        (
            df["same_timestamp_as_previous"]
            & (df["is_fraud"] == 1)
        ).sum()
    )
)

# ==========================================
# 2. CALCULATE STRICTLY HISTORICAL FEATURES
# ==========================================

# Aggregate transactions occurring at the same time.
events = (
    df.groupby(
        ["cc_num", "trans_date_trans_time"],
        sort=False,
        as_index=False
    )
    .agg(
        event_tx_count=("amt", "size"),
        event_amount_sum=("amt", "sum")
    )
)

events = events.sort_values(
    ["cc_num", "trans_date_trans_time"],
    kind="mergesort"
).reset_index(drop=True)

feature_parts = []

for card, group in events.groupby("cc_num", sort=False):
    group = group.copy()

    times = group["trans_date_trans_time"].to_numpy(
        dtype="datetime64[ns]"
    )

    amounts = group["event_amount_sum"].to_numpy(
        dtype=float
    )

    counts = group["event_tx_count"].to_numpy(
        dtype=np.int64
    )

    n = len(group)
    indices = np.arange(n)

    cumulative_counts = np.concatenate([
        [0], np.cumsum(counts)
    ])

    cumulative_amounts = np.concatenate([
        [0.0], np.cumsum(amounts)
    ])

    left_1h = np.searchsorted(
        times,
        times - np.timedelta64(1, "h"),
        side="left"
    )

    left_24h = np.searchsorted(
        times,
        times - np.timedelta64(24, "h"),
        side="left"
    )

    group["tx_count_last_1h"] = (
        cumulative_counts[indices]
        - cumulative_counts[left_1h]
    )

    group["amount_sum_last_24h"] = (
        cumulative_amounts[indices]
        - cumulative_amounts[left_24h]
    )

    group["minutes_since_last_tx"] = (
        group["trans_date_trans_time"]
        .diff()
        .dt.total_seconds() / 60
    )

    feature_parts.append(
        group[
            [
                "cc_num",
                "trans_date_trans_time",
                "minutes_since_last_tx",
                "tx_count_last_1h",
                "amount_sum_last_24h"
            ]
        ]
    )

features = pd.concat(
    feature_parts,
    ignore_index=True
)

df = df.merge(
    features,
    on=["cc_num", "trans_date_trans_time"],
    how="left",
    validate="many_to_one"
)

assert len(df) == 1296675

# ==========================================
# 3. GROUP COMPARISON
# ==========================================

feature_columns = [
    "amt",
    "minutes_since_last_tx",
    "tx_count_last_1h",
    "amount_sum_last_24h"
]

group_order = [
    "Legitimate",
    "First Fraud",
    "Subsequent Fraud"
]

print("\n=== MEDIAN FEATURE COMPARISON ===")

median_table = (
    df.groupby("fraud_group")[feature_columns]
    .median()
    .reindex(group_order)
)

print(median_table.round(2).to_string())

print("\n=== MEAN FEATURE COMPARISON ===")

mean_table = (
    df.groupby("fraud_group")[feature_columns]
    .mean()
    .reindex(group_order)
)

print(mean_table.round(2).to_string())

# ==========================================
# 4. FIRST FRAUD VELOCITY DISTRIBUTION
# ==========================================

velocity_bins = [-1, 0, 1, 2, 3, 5, np.inf]

velocity_labels = [
    "0",
    "1",
    "2",
    "3",
    "4-5",
    "6+"
]

df["velocity_group"] = pd.cut(
    df["tx_count_last_1h"],
    bins=velocity_bins,
    labels=velocity_labels
)

velocity_comparison = pd.crosstab(
    df["fraud_group"],
    df["velocity_group"],
    normalize="index"
).reindex(group_order).fillna(0) * 100

print("\n=== VELOCITY DISTRIBUTION BY FRAUD GROUP (%) ===")
print(velocity_comparison.round(2).to_string())

# ==========================================
# 5. FIRST FRAUD VS SUBSEQUENT FRAUD CHART
# ==========================================

chart_features = [
    "amt",
    "minutes_since_last_tx",
    "tx_count_last_1h",
    "amount_sum_last_24h"
]

for feature in chart_features:
    values = median_table[feature]

    fig, ax = plt.subplots(figsize=(10, 5))

    ax.bar(
        values.index,
        values.values,
        color=["steelblue", "darkorange", "seagreen"]
    )

    ax.set_title(f"Median {feature} by Transaction Group")
    ax.set_ylabel(feature)
    ax.grid(axis="y", alpha=0.3)

    plt.xticks(rotation=15)
    plt.tight_layout()

    filename = f"first_fraud_{feature}.png"

    plt.savefig(
        OUTPUT_DIR / filename,
        dpi=300
    )

    plt.show()

# ==========================================
# 6. SAVE TABLES
# ==========================================

median_table.to_csv(
    OUTPUT_DIR / "first_fraud_medians.csv"
)

mean_table.to_csv(
    OUTPUT_DIR / "first_fraud_means.csv"
)

velocity_comparison.to_csv(
    OUTPUT_DIR / "first_fraud_velocity_distribution.csv"
)

print("\nFirst fraud analysis completed.")
