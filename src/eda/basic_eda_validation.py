import pandas as pd

train = pd.read_csv("data/fraudTrain.csv")
test = pd.read_csv("data/fraudTest.csv")

# 1. Cardinality analysis
print("\n=== UNIQUE VALUES PER COLUMN ===")

unique_values = pd.DataFrame({
    "train_unique": train.nunique(),
    "test_unique": test.nunique()
})

unique_values["train_unique_pct"] = (
    unique_values["train_unique"] / len(train) * 100
)

print(unique_values.sort_values(
    "train_unique",
    ascending=False
).round(2).to_string())

# 2. Constant and near-constant features
print("\n=== CONSTANT / NEAR-CONSTANT FEATURES ===")

for column in train.columns:
    most_common_share = (
        train[column].value_counts(
            normalize=True,
            dropna=False
        ).iloc[0]
    )

    if most_common_share >= 0.99:
        print(
            f"{column}: "
            f"{most_common_share * 100:.2f}% "
            "same value"
        )

# 3. Train/Test category consistency
print("\n=== TRAIN / TEST CATEGORY CONSISTENCY ===")

categorical_columns = [
    "category",
    "merchant",
    "gender",
    "state",
    "job"
]

for column in categorical_columns:
    train_values = set(train[column].dropna().unique())
    test_values = set(test[column].dropna().unique())

    unseen = test_values - train_values

    print(f"\nColumn: {column}")
    print("Train unique:", len(train_values))
    print("Test unique:", len(test_values))
    print("Unseen in train:", len(unseen))

    if unseen:
        print("Examples:", list(sorted(unseen))[:10])



# 4. Train/Test amount distribution comparison

print("\n=== TRAIN / TEST AMOUNT COMPARISON ===")

comparison = pd.DataFrame({
    "train": train["amt"].describe(
        percentiles=[0.25, 0.5, 0.75, 0.95, 0.99]
    ),
    "test": test["amt"].describe(
        percentiles=[0.25, 0.5, 0.75, 0.95, 0.99]
    )
})

print(comparison.round(2).to_string())

# Compare category proportions
print("\n=== CATEGORY DISTRIBUTION COMPARISON ===")

train_category = train["category"].value_counts(
    normalize=True
) * 100

test_category = test["category"].value_counts(
    normalize=True
) * 100

category_comparison = pd.DataFrame({
    "train_pct": train_category,
    "test_pct": test_category
})

category_comparison["difference_pp"] = (
    category_comparison["test_pct"]
    - category_comparison["train_pct"]
)

print(
    category_comparison.sort_values(
        "difference_pp",
        key=abs,
        ascending=False
    ).round(3).to_string()
)



# 5. Final dataset integrity checks

print("\n=== FINAL DATASET INTEGRITY ===")

# Transaction IDs across train and test
overlap = set(train["trans_num"]) & set(test["trans_num"])

print("Overlapping transaction IDs:", len(overlap))

# Chronological separation
train_dates = pd.to_datetime(train["trans_date_trans_time"])
test_dates = pd.to_datetime(test["trans_date_trans_time"])

print("Train last transaction:", train_dates.max())
print("Test first transaction:", test_dates.min())

print(
    "Chronological separation:",
    train_dates.max() < test_dates.min()
)

# Target values
print("Train target values:", sorted(train["is_fraud"].unique()))
print("Test target values:", sorted(test["is_fraud"].unique()))

# Compare timestamp columns
unix_dates = pd.to_datetime(
    train["unix_time"],
    unit="s",
    utc=True
).dt.tz_localize(None)

time_difference = (
    train_dates - unix_dates
).dt.total_seconds()

print(
    "Timestamp difference (seconds):",
    time_difference.describe().to_string()
)

print(
    "Unique timestamp offsets:",
    time_difference.nunique()
)


print("\n=== TIMESTAMP OFFSET INVESTIGATION ===")

timestamp_check = pd.DataFrame({
    "transaction_date": train_dates,
    "unix_date": unix_dates,
    "offset_seconds": time_difference
})

print("\nOFFSET COUNTS:")
print(
    timestamp_check["offset_seconds"]
    .value_counts()
    .to_string()
)

print("\nSAMPLE ROWS PER OFFSET:")

for offset, group in timestamp_check.groupby("offset_seconds"):
    print(f"\nOffset: {offset} seconds")
    print(group.head(3).to_string(index=False))

print("\nOFFSET DATE RANGES:")

print(
    timestamp_check.groupby("offset_seconds")[
        "transaction_date"
    ].agg(["min", "max", "count"]).to_string()
)


