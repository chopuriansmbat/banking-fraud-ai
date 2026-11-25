from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load train data
df = pd.read_csv("data/fraudTrain.csv")

output_dir = Path("results/figures")
output_dir.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid")

# Histogram 1: misc_pos fraud transactions
misc_fraud = df[
    (df["category"] == "misc_pos")
    & (df["is_fraud"] == 1)
]

plt.figure(figsize=(10, 5))

sns.histplot(
    data=misc_fraud,
    x="amt",
    bins=40,
    color="coral"
)

plt.title("Fraud Amount Distribution - misc_pos")
plt.xlabel("Transaction Amount (USD)")
plt.ylabel("Number of Fraud Transactions")
plt.tight_layout()

plt.savefig(
    output_dir / "misc_pos_fraud_histogram.png",
    dpi=200
)
plt.show()
plt.close()

# Histogram 2: Amount comparison by fraud class
plt.figure(figsize=(10, 5))

sns.histplot(
    data=df,
    x="amt",
    hue="is_fraud",
    bins=50,
    binrange=(0, 1500),
    stat="density",
    common_norm=False,
    element="step"
)

plt.title("Fraud vs Legitimate Amount Distribution")
plt.xlabel("Transaction Amount (USD)")
plt.ylabel("Density")
plt.xlim(0, 1500)
plt.tight_layout()

plt.savefig(
    output_dir / "fraud_vs_legitimate_histogram.png",
    dpi=200
)
plt.show()
plt.close()

print("Both histograms saved successfully!")
