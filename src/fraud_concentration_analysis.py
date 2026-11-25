
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ==========================================
# ADVANCED EDA - FRAUD CONCENTRATION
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
        "merchant",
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

total_fraud = int(df["is_fraud"].sum())

print("\n=== DATASET SUMMARY ===")
print("Total transactions:", len(df))
print("Total fraud:", total_fraud)

# ==========================================
# 1. CARD FRAUD CONCENTRATION
# ==========================================

card_stats = (
    df.groupby("cc_num")
    .agg(
        transactions=("is_fraud", "size"),
        fraud_count=("is_fraud", "sum")
    )
)

card_stats["fraud_rate_pct"] = (
    100 * card_stats["fraud_count"]
    / card_stats["transactions"]
)

fraud_cards = card_stats[
    card_stats["fraud_count"] > 0
].sort_values("fraud_count", ascending=False)

print("\n=== CARD FRAUD CONCENTRATION ===")
print("Total unique cards:", len(card_stats))
print("Cards with fraud:", len(fraud_cards))
print(
    "Cards without fraud:",
    len(card_stats) - len(fraud_cards)
)

print("\nTop 10 cards by fraud count:")
print(
    fraud_cards.head(10).to_string()
)

for n in [5, 10, 20, 50]:
    share = (
        fraud_cards["fraud_count"].head(n).sum()
        / total_fraud * 100
    )
    print(f"Top {n} cards fraud share: {share:.2f}%")

# ==========================================
# 2. MERCHANT FRAUD CONCENTRATION
# ==========================================

merchant_stats = (
    df.groupby("merchant")
    .agg(
        transactions=("is_fraud", "size"),
        fraud_count=("is_fraud", "sum")
    )
)

merchant_stats["fraud_rate_pct"] = (
    100 * merchant_stats["fraud_count"]
    / merchant_stats["transactions"]
)

fraud_merchants = merchant_stats[
    merchant_stats["fraud_count"] > 0
].sort_values("fraud_count", ascending=False)

print("\n=== MERCHANT FRAUD CONCENTRATION ===")
print("Total merchants:", len(merchant_stats))
print("Merchants with fraud:", len(fraud_merchants))

print("\nTop 10 merchants by fraud count:")
print(
    fraud_merchants.head(10).to_string()
)

for n in [5, 10, 20, 50]:
    share = (
        fraud_merchants["fraud_count"].head(n).sum()
        / total_fraud * 100
    )
    print(f"Top {n} merchants fraud share: {share:.2f}%")

# ==========================================
# 3. FRAUD SEQUENCE ANALYSIS
# ==========================================

# Previous transaction for the same card
df["previous_is_fraud"] = (
    df.groupby("cc_num")["is_fraud"].shift(1)
)

df["previous_tx_time"] = (
    df.groupby("cc_num")[
        "trans_date_trans_time"
    ].shift(1)
)

df["minutes_since_previous_tx"] = (
    (
        df["trans_date_trans_time"]
        - df["previous_tx_time"]
    ).dt.total_seconds() / 60
)

# For EDA only: labels must not become model features
fraud_df = df[df["is_fraud"] == 1].copy()

fraud_df["previous_was_fraud"] = (
    fraud_df["previous_is_fraud"] == 1
)

fraud_df["previous_fraud_within_1h"] = (
    fraud_df["previous_was_fraud"]
    & (fraud_df["minutes_since_previous_tx"] <= 60)
)

fraud_df["previous_fraud_within_24h"] = (
    fraud_df["previous_was_fraud"]
    & (fraud_df["minutes_since_previous_tx"] <= 1440)
)

print("\n=== FRAUD SEQUENCE ANALYSIS ===")

print(
    "Fraud transactions:",
    len(fraud_df)
)

print(
    "Previous transaction was fraud:",
    int(fraud_df["previous_was_fraud"].sum())
)

print(
    "Previous transaction was fraud (%):",
    round(
        fraud_df["previous_was_fraud"].mean() * 100,
        2
    )
)

print(
    "Previous transaction was fraud within 1h:",
    int(fraud_df["previous_fraud_within_1h"].sum())
)

print(
    "Previous transaction was fraud within 24h:",
    int(fraud_df["previous_fraud_within_24h"].sum())
)

# ==========================================
# 4. CONSECUTIVE FRAUD RUN LENGTHS
# ==========================================

# New run starts when card changes or fraud label changes
new_run = (
    df["cc_num"].ne(df["cc_num"].shift())
    | df["is_fraud"].ne(df["is_fraud"].shift())
).fillna(True)

df["run_id"] = new_run.cumsum()

fraud_runs = (
    df[df["is_fraud"] == 1]
    .groupby("run_id")
    .size()
)

print("\n=== CONSECUTIVE FRAUD RUNS ===")
print("Number of fraud runs:", len(fraud_runs))
print("Mean run length:", round(fraud_runs.mean(), 2))
print("Median run length:", fraud_runs.median())
print("Max run length:", fraud_runs.max())

print("\nRun length distribution:")
print(
    fraud_runs.value_counts()
    .sort_index()
    .head(20)
    .to_string()
)

# ==========================================
# 5. PLOTS
# ==========================================

top_cards = fraud_cards.head(20)

plt.figure(figsize=(12, 6))
plt.bar(
    range(len(top_cards)),
    top_cards["fraud_count"],
    color="steelblue"
)
plt.title("Top 20 Cards by Fraud Transaction Count")
plt.xlabel("Card Rank")
plt.ylabel("Fraud Transactions")
plt.xticks(
    range(len(top_cards)),
    range(1, len(top_cards) + 1)
)
plt.tight_layout()
plt.savefig(
    OUTPUT_DIR / "fraud_concentration_cards.png",
    dpi=300
)
plt.show()

top_merchants = fraud_merchants.head(20)

plt.figure(figsize=(12, 6))
plt.bar(
    range(len(top_merchants)),
    top_merchants["fraud_count"],
    color="darkorange"
)
plt.title("Top 20 Merchants by Fraud Transaction Count")
plt.xlabel("Merchant Rank")
plt.ylabel("Fraud Transactions")
plt.xticks(
    range(len(top_merchants)),
    range(1, len(top_merchants) + 1)
)
plt.tight_layout()
plt.savefig(
    OUTPUT_DIR / "fraud_concentration_merchants.png",
    dpi=300
)
plt.show()

run_distribution = fraud_runs.value_counts().sort_index()

plt.figure(figsize=(11, 6))
plt.bar(
    run_distribution.index,
    run_distribution.values,
    color="seagreen"
)
plt.title("Distribution of Consecutive Fraud Run Lengths")
plt.xlabel("Consecutive Fraud Transactions")
plt.ylabel("Number of Runs")
plt.xlim(0, min(25, fraud_runs.max() + 1))
plt.tight_layout()
plt.savefig(
    OUTPUT_DIR / "fraud_run_lengths.png",
    dpi=300
)
plt.show()

print("\nFraud concentration analysis completed.")
