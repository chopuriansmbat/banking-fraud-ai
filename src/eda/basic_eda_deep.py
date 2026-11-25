import pandas as pd

# Load training data
df = pd.read_csv("data/fraudTrain.csv")

# Separate legitimate and fraudulent transactions
legitimate = df[df["is_fraud"] == 0]
fraud = df[df["is_fraud"] == 1]

print("\n=== TRANSACTION AMOUNT STATISTICS ===")

# Descriptive statistics for each class
stats = df.groupby("is_fraud")["amt"].describe(
    percentiles=[0.25, 0.50, 0.75, 0.90, 0.95, 0.99]
)

print(stats.to_string())

# Compare mean and median
print("\n=== MEAN AND MEDIAN COMPARISON ===")

comparison = df.groupby("is_fraud")["amt"].agg(
    count="count",
    mean="mean",
    median="median",
    std="std",
    min="min",
    max="max"
)

print(comparison.round(2).to_string())

# Compare average transaction amounts
legitimate_mean = legitimate["amt"].mean()
fraud_mean = fraud["amt"].mean()

ratio = fraud_mean / legitimate_mean

print(
    f"\nFraud / Legitimate mean amount ratio: {ratio:.2f}x"
)


# Category-level transaction amount analysis

category_amount = (
    df.groupby(["category", "is_fraud"])["amt"]
    .agg(
        count="count",
        mean="mean",
        median="median",
        std="std"
    )
    .round(2)
)

print("\n=== AMOUNT BY CATEGORY AND FRAUD CLASS ===")
print(category_amount.to_string())

# Fraud rate and transaction counts by category
category_stats = (
    df.groupby("category")["is_fraud"]
    .agg(
        transactions="count",
        fraud_count="sum",
        fraud_rate="mean"
    )
)

category_stats["fraud_rate"] *= 100

category_stats = category_stats.sort_values(
    "fraud_rate",
    ascending=False
)

print("\n=== CATEGORY FRAUD STATISTICS ===")
print(category_stats.round(3).to_string())
