
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ==========================================
# ADVANCED EDA - TRANSACTION VELOCITY
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "fraudTrain.csv"
OUTPUT_DIR = BASE_DIR / "results" / "figures"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# 1. Load required columns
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

# 2. Aggregate same-card, same-time transactions
# They must not be treated as each other's history.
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

# 3. Calculate historical features for each card
results = []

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

    # Cumulative arrays for fast historical calculations
    cumulative_counts = np.concatenate([
        [0], np.cumsum(counts)
    ])

    cumulative_amounts = np.concatenate([
        [0.0], np.cumsum(amounts)
    ])

    # First event inside the previous 1h and 24h windows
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

    indices = np.arange(n)

    # Previous transactions only; current timestamp excluded
    group["tx_count_last_1h"] = (
        cumulative_counts[indices]
        - cumulative_counts[left_1h]
    )

    group["tx_count_last_24h"] = (
        cumulative_counts[indices]
        - cumulative_counts[left_24h]
    )

    group["amount_sum_last_24h"] = (
        cumulative_amounts[indices]
        - cumulative_amounts[left_24h]
    )

    # Time since the previous distinct event
    group["minutes_since_last_tx"] = (
        group["trans_date_trans_time"]
        .diff()
        .dt.total_seconds() / 60
    )

    results.append(group[
        [
            "cc_num",
            "trans_date_trans_time",
            "minutes_since_last_tx",
            "tx_count_last_1h",
            "tx_count_last_24h",
            "amount_sum_last_24h"
        ]
    ])

velocity_features = pd.concat(
    results,
    ignore_index=True
)

# 4. Attach historical features to original transactions
df = df.merge(
    velocity_features,
    on=["cc_num", "trans_date_trans_time"],
    how="left",
    validate="many_to_one"
)

assert len(df) == 1296675, "Unexpected row count"

# 5. General statistics
print("\n=== VELOCITY FEATURE STATISTICS ===")

features = [
    "minutes_since_last_tx",
    "tx_count_last_1h",
    "tx_count_last_24h",
    "amount_sum_last_24h"
]

for feature in features:
    print(f"\n--- {feature} ---")

    stats = (
        df.groupby("is_fraud")[feature]
        .describe(percentiles=[0.5, 0.9, 0.95, 0.99])
    )

    print(stats.round(3).to_string())

# 6. Fraud rate by time since previous transaction
time_bins = [0, 5, 15, 60, 360, 1440, np.inf]

time_labels = [
    "0-5 min",
    "5-15 min",
    "15-60 min",
    "1-6 h",
    "6-24 h",
    "24 h+"
]

df["time_gap_group"] = pd.cut(
    df["minutes_since_last_tx"],
    bins=time_bins,
    labels=time_labels,
    include_lowest=True
)

time_stats = (
    df.groupby("time_gap_group", observed=True)["is_fraud"]
    .agg(
        transactions="count",
        fraud_count="sum",
        fraud_rate="mean"
    )
)

time_stats["fraud_rate_pct"] = (
    time_stats["fraud_rate"] * 100
)

print("\n=== FRAUD BY TIME SINCE LAST TRANSACTION ===")
print(
    time_stats[
        ["transactions", "fraud_count", "fraud_rate_pct"]
    ].round(4).to_string()
)

# 7. Fraud rate by transaction count in previous hour
velocity_bins = [-1, 0, 1, 2, 3, 5, 10, np.inf]

velocity_labels = [
    "0",
    "1",
    "2",
    "3",
    "4-5",
    "6-10",
    "11+"
]

df["velocity_group"] = pd.cut(
    df["tx_count_last_1h"],
    bins=velocity_bins,
    labels=velocity_labels
)

velocity_stats = (
    df.groupby("velocity_group", observed=True)["is_fraud"]
    .agg(
        transactions="count",
        fraud_count="sum",
        fraud_rate="mean"
    )
)

velocity_stats["fraud_rate_pct"] = (
    velocity_stats["fraud_rate"] * 100
)

print("\n=== FRAUD BY TRANSACTIONS IN PREVIOUS HOUR ===")
print(
    velocity_stats[
        ["transactions", "fraud_count", "fraud_rate_pct"]
    ].round(4).to_string()
)

# 8. Save plots
def plot_fraud_rate(stats, title, filename):
    fig, ax = plt.subplots(figsize=(11, 6))

    ax.bar(
        stats.index.astype(str),
        stats["fraud_rate_pct"],
        color="steelblue"
    )

    ax.set_title(title)
    ax.set_xlabel("Group")
    ax.set_ylabel("Fraud Rate (%)")
    ax.grid(axis="y", alpha=0.3)

    plt.xticks(rotation=25)
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / filename,
        dpi=300
    )

    plt.show()


plot_fraud_rate(
    time_stats,
    "Fraud Rate by Time Since Previous Transaction",
    "fraud_by_time_gap.png"
)

plot_fraud_rate(
    velocity_stats,
    "Fraud Rate by Transactions in Previous Hour",
    "fraud_by_velocity_1h.png"
)

# 9. Save summary tables
time_stats.to_csv(
    OUTPUT_DIR / "fraud_by_time_gap.csv"
)

velocity_stats.to_csv(
    OUTPUT_DIR / "fraud_by_velocity_1h.csv"
)

print("\nVelocity analysis completed.")
