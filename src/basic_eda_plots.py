from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load training dataset
df = pd.read_csv("data/fraudTrain.csv")

output_dir = Path("results/figures")
output_dir.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid")

# ----------------------------------
# GRAPH 1: Amount by Category Boxplot
# ----------------------------------

plt.figure(figsize=(13, 8))

sns.boxplot(
    data=df,
    x="amt",
    y="category",
    hue="is_fraud",
    showfliers=False
)

plt.xscale("symlog", linthresh=10)
plt.title("Transaction Amount by Category and Fraud Class")
plt.xlabel("Transaction Amount (USD, symlog scale)")
plt.ylabel("Merchant Category")
plt.tight_layout()

plt.savefig(
    output_dir / "amount_category_boxplot.png",
    dpi=200
)
plt.show()
plt.close()

# ----------------------------------
# GRAPH 2: Category x Amount Heatmap
# ----------------------------------

bins = [0, 20, 50, 100, 250, 500, 1000, float("inf")]
labels = [
    "0-20", "20-50", "50-100", "100-250",
    "250-500", "500-1000", "1000+"
]

df["amount_bin"] = pd.cut(
    df["amt"],
    bins=bins,
    labels=labels,
    include_lowest=True
)

grouped = (
    df.groupby(
        ["category", "amount_bin"],
        observed=True
    )["is_fraud"]
    .agg(["mean", "count"])
)

fraud_rate = (
    (grouped["mean"] * 100)
    .unstack("amount_bin")
    .reindex(columns=labels)
)

counts = (
    grouped["count"]
    .unstack("amount_bin")
    .reindex(columns=labels)
)

# Mask cells with fewer than 30 transactions
fraud_rate = fraud_rate.mask(counts < 30)

plt.figure(figsize=(13, 8))

sns.heatmap(
    fraud_rate,
    annot=True,
    fmt=".1f",
    cmap="YlOrRd",
    cbar_kws={"label": "Fraud Rate (%)"}
)

plt.title("Fraud Rate by Category and Amount Range")
plt.xlabel("Transaction Amount Range (USD)")
plt.ylabel("Merchant Category")
plt.tight_layout()

plt.savefig(
    output_dir / "category_amount_heatmap.png",
    dpi=200
)
plt.show()
plt.close()

print("\nBoth charts saved successfully!")
