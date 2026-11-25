from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# 1. Create folder for figures
output_dir = Path("results/figures")
output_dir.mkdir(parents=True, exist_ok=True)

# 2. Load training data
df = pd.read_csv("data/fraudTrain.csv")

# 3. Set chart style
sns.set_theme(style="whitegrid")

# GRAPH 1: Fraud Distribution
counts = df["is_fraud"].value_counts().sort_index()

plt.figure(figsize=(8, 5))
ax = sns.barplot(
    x=["Legitimate", "Fraud"],
    y=counts.values
)

for i, count in enumerate(counts.values):
    ax.text(
        i, count,
        f"{count:,}",
        ha="center",
        va="bottom"
    )

plt.title("Transaction Class Distribution")
plt.ylabel("Number of Transactions")
plt.xlabel("Transaction Type")
plt.tight_layout()
plt.savefig(output_dir / "fraud_distribution.png", dpi=200)
plt.show()
plt.close()

# GRAPH 2: Transaction Amount Distribution
plt.figure(figsize=(9, 5))

sns.histplot(
    data=df,
    x="amt",
    hue="is_fraud",
    bins=60,
    log_scale=True,
    stat="density",
    common_norm=False,
    element="step"
)

plt.title("Transaction Amount Distribution")
plt.xlabel("Transaction Amount (USD, log scale)")
plt.ylabel("Density")
plt.tight_layout()
plt.savefig(output_dir / "amount_distribution.png", dpi=200)
plt.show()
plt.close()

# GRAPH 3: Fraud Rate by Category
category_fraud = (
    df.groupby("category")["is_fraud"]
    .agg(["mean", "count"])
    .sort_values("mean", ascending=False)
)

category_fraud["fraud_rate"] = category_fraud["mean"] * 100

plt.figure(figsize=(11, 6))

sns.barplot(
    x=category_fraud["fraud_rate"],
    y=category_fraud.index
)

plt.title("Fraud Rate by Merchant Category")
plt.xlabel("Fraud Rate (%)")
plt.ylabel("Merchant Category")
plt.tight_layout()
plt.savefig(output_dir / "fraud_by_category.png", dpi=200)
plt.show()
plt.close()

print("\nAll three charts saved to:", output_dir)
