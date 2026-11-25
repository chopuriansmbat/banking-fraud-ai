from pathlib import Path

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# ==========================================
# ADVANCED EDA
# FEATURE DISTRIBUTION - CITY POPULATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "fraudTrain.csv"
OUTPUT_DIR = BASE_DIR / "results" / "figures"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# 1. Load required columns
df = pd.read_csv(
    DATA_PATH,
    usecols=["city_pop", "is_fraud"]
)

print("Dataset shape:", df.shape)

# 2. Basic population statistics
print("\n=== CITY POPULATION STATISTICS ===")

print(
    df.groupby("is_fraud")["city_pop"]
    .describe()
    .round(2)
    .to_string()
)

# 3. Log transformation for visualization
df["log_city_pop"] = np.log10(df["city_pop"] + 1)

# 4. Compare distributions
plt.figure(figsize=(11, 6))

plt.hist(
    df.loc[df["is_fraud"] == 0, "log_city_pop"],
    bins=50,
    density=True,
    alpha=0.5,
    label="Legitimate",
    color="steelblue"
)

plt.hist(
    df.loc[df["is_fraud"] == 1, "log_city_pop"],
    bins=50,
    density=True,
    alpha=0.5,
    label="Fraud",
    color="indianred"
)

plt.title("City Population Distribution by Fraud Class")
plt.xlabel("Log10(City Population + 1)")
plt.ylabel("Density")
plt.legend()
plt.grid(alpha=0.3)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "city_population_distribution.png",
    dpi=300
)

plt.show()

# 5. Define population groups
bins = [0, 1000, 10000, 50000, 100000, 500000, np.inf]

labels = [
    "0-1K",
    "1K-10K",
    "10K-50K",
    "50K-100K",
    "100K-500K",
    "500K+"
]

df["population_group"] = pd.cut(
    df["city_pop"],
    bins=bins,
    labels=labels,
    include_lowest=True
)

# 6. Fraud statistics by population group
population_stats = (
    df.groupby("population_group", observed=True)["is_fraud"]
    .agg(
        transactions="count",
        fraud_count="sum",
        fraud_rate="mean"
    )
)

population_stats["fraud_rate_pct"] = (
    population_stats["fraud_rate"] * 100
)

print("\n=== FRAUD BY CITY POPULATION ===")

print(
    population_stats[
        ["transactions", "fraud_count", "fraud_rate_pct"]
    ].round(4).to_string()
)

# 7. Fraud rate chart
plt.figure(figsize=(11, 6))

plt.bar(
    population_stats.index.astype(str),
    population_stats["fraud_rate_pct"],
    color="indianred"
)

plt.title("Fraud Rate by City Population")
plt.xlabel("City Population Group")
plt.ylabel("Fraud Rate (%)")
plt.grid(axis="y", alpha=0.3)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "fraud_by_city_population.png",
    dpi=300
)

plt.show()

print("\nCharts saved successfully.")
