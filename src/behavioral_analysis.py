from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ==========================================
# ADVANCED EDA
# CARDHOLDER BEHAVIORAL ANALYSIS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "fraudTrain.csv"
OUTPUT_DIR = BASE_DIR / "results" / "figures"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# 1. Load necessary columns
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

# 2. Sort transactions chronologically
df = df.sort_values(
    ["trans_date_trans_time", "trans_num"],
    kind="mergesort"
).reset_index(drop=True)

# 3. Calculate cardholder's previous spending history
card_groups = df.groupby("cc_num", sort=False)["amt"]

df["previous_tx_count"] = card_groups.cumcount()

# Previous cumulative sum, excluding current transaction
previous_sum = (
    df.groupby("cc_num", sort=False)["amt"].cumsum()
    - df["amt"]
)

# Previous cumulative sum of squares
df["amt_squared"] = df["amt"] ** 2

previous_sum_sq = (
    df.groupby("cc_num", sort=False)["amt_squared"].cumsum()
    - df["amt_squared"]
)

# Mean of previous transactions
df["previous_avg_amt"] = (
    previous_sum
    / df["previous_tx_count"].replace(0, np.nan)
)

# Sample standard deviation of previous amounts
previous_variance = (
    previous_sum_sq
    - previous_sum ** 2
    / df["previous_tx_count"].replace(0, np.nan)
) / (df["previous_tx_count"] - 1).where(
    df["previous_tx_count"] > 1
)

df["previous_std_amt"] = np.sqrt(
    previous_variance.clip(lower=0)
)

# 4. Behavioral deviation features
df["amount_ratio"] = (
    df["amt"]
    / df["previous_avg_amt"].replace(0, np.nan)
)

df["amount_diff"] = (
    df["amt"] - df["previous_avg_amt"]
)

# 5. Analyze only transactions with enough history
MIN_HISTORY = 5

analysis_df = df.loc[
    df["previous_tx_count"] >= MIN_HISTORY
].copy()

print("\n=== BEHAVIORAL DATA COVERAGE ===")
print("Total transactions:", len(df))
print("Transactions with sufficient history:", len(analysis_df))
print(
    "Coverage (%):",
    round(100 * len(analysis_df) / len(df), 2)
)

print("\n=== AMOUNT RATIO STATISTICS ===")

print(
    analysis_df.groupby("is_fraud")["amount_ratio"]
    .describe(percentiles=[0.5, 0.75, 0.9, 0.95, 0.99])
    .round(3)
    .to_string()
)

# 6. Fraud rate by behavioral deviation
ratio_bins = [0, 0.5, 1, 2, 5, 10, 20, np.inf]

ratio_labels = [
    "0-0.5x",
    "0.5-1x",
    "1-2x",
    "2-5x",
    "5-10x",
    "10-20x",
    "20x+"
]

analysis_df["ratio_group"] = pd.cut(
    analysis_df["amount_ratio"],
    bins=ratio_bins,
    labels=ratio_labels,
    include_lowest=True
)

ratio_stats = (
    analysis_df.groupby("ratio_group", observed=True)["is_fraud"]
    .agg(
        transactions="count",
        fraud_count="sum",
        fraud_rate="mean"
    )
)

ratio_stats["fraud_rate_pct"] = (
    ratio_stats["fraud_rate"] * 100
)

print("\n=== FRAUD BY AMOUNT RATIO ===")

print(
    ratio_stats[
        ["transactions", "fraud_count", "fraud_rate_pct"]
    ].round(4).to_string()
)

# 7. Plot fraud rate by amount ratio
plt.figure(figsize=(11, 6))

plt.bar(
    ratio_stats.index.astype(str),
    ratio_stats["fraud_rate_pct"],
    color="indianred"
)

plt.title("Fraud Rate by Cardholder Amount Ratio")
plt.xlabel("Current Amount / Previous Average Amount")
plt.ylabel("Fraud Rate (%)")
plt.grid(axis="y", alpha=0.3)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "fraud_by_amount_ratio.png",
    dpi=300
)

plt.show()

# 8. Plot ratio distributions
plt.figure(figsize=(11, 6))

for fraud_value, label, color in [
    (0, "Legitimate", "steelblue"),
    (1, "Fraud", "indianred")
]:
    subset = analysis_df.loc[
        analysis_df["is_fraud"] == fraud_value,
        "amount_ratio"
    ]

    # Clip only for visualization
    subset = subset.clip(upper=20)

    plt.hist(
        subset,
        bins=60,
        density=True,
        alpha=0.5,
        label=label,
        color=color
    )

plt.title("Cardholder Amount Ratio Distribution")
plt.xlabel("Amount Ratio (Clipped at 20x)")
plt.ylabel("Density")
plt.legend()
plt.grid(alpha=0.3)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "amount_ratio_distribution.png",
    dpi=300
)

plt.show()

print("\nCharts saved successfully.")


# ==========================================
# BEHAVIORAL ANALYSIS - PART 2
# AMOUNT X AMOUNT RATIO
# ==========================================

# 1. Define transaction amount groups
amount_bins = [0, 50, 200, 500, 1000, np.inf]

amount_labels = [
    "$0-50",
    "$50-200",
    "$200-500",
    "$500-1000",
    "$1000+"
]

analysis_df["amount_group"] = pd.cut(
    analysis_df["amt"],
    bins=amount_bins,
    labels=amount_labels,
    include_lowest=True
)

# Reuse ratio_group created in Part 1

# 2. Calculate fraud rate for each combination
interaction_stats = (
    analysis_df.groupby(
        ["amount_group", "ratio_group"],
        observed=True
    )["is_fraud"]
    .agg(
        transactions="count",
        fraud_count="sum",
        fraud_rate="mean"
    )
)

interaction_stats["fraud_rate_pct"] = (
    interaction_stats["fraud_rate"] * 100
)

print("\n=== AMOUNT X AMOUNT RATIO ===")

print(
    interaction_stats[
        ["transactions", "fraud_count", "fraud_rate_pct"]
    ].round(4).to_string()
)

# 3. Create fraud rate matrix
fraud_matrix = (
    interaction_stats["fraud_rate_pct"]
    .unstack("ratio_group")
    .reindex(
        index=amount_labels,
        columns=ratio_labels
    )
)

# 4. Create transaction count matrix
count_matrix = (
    interaction_stats["transactions"]
    .unstack("ratio_group")
    .reindex(
        index=amount_labels,
        columns=ratio_labels
    )
)

# 5. Display matrices
print("\n=== FRAUD RATE MATRIX (%) ===")
print(fraud_matrix.round(2).to_string())

print("\n=== TRANSACTION COUNT MATRIX ===")
print(count_matrix.to_string())

# 6. Plot heatmap
fig, ax = plt.subplots(figsize=(13, 7))

heatmap_values = fraud_matrix.to_numpy(dtype=float)

im = ax.imshow(
    np.ma.masked_invalid(heatmap_values),
    cmap="YlOrRd",
    aspect="auto",
    vmin=0,
    vmax=100
)

ax.set_xticks(range(len(ratio_labels)))
ax.set_xticklabels(ratio_labels, rotation=35, ha="right")

ax.set_yticks(range(len(amount_labels)))
ax.set_yticklabels(amount_labels)

ax.set_xlabel("Amount Ratio")
ax.set_ylabel("Transaction Amount")
ax.set_title("Fraud Rate: Amount x Historical Amount Ratio")

# Add fraud rate and sample count to each cell
for i in range(len(amount_labels)):
    for j in range(len(ratio_labels)):

        rate = fraud_matrix.iloc[i, j]
        count = count_matrix.iloc[i, j]

        if pd.isna(rate) or pd.isna(count):
            continue

        text_color = "white" if rate >= 60 else "black"

        ax.text(
            j, i,
            f"{rate:.1f}%\nn={int(count):,}",
            ha="center",
            va="center",
            fontsize=8,
            color=text_color
        )

cbar = fig.colorbar(im, ax=ax)
cbar.set_label("Fraud Rate (%)")

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "amount_ratio_interaction_heatmap.png",
    dpi=300
)

plt.show()

print("\nInteraction analysis completed.")
