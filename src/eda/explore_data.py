import pandas as pd

# 1. Read the datasets
train = pd.read_csv("data/fraudTrain.csv")
test = pd.read_csv("data/fraudTest.csv")

# 2. Check dataset dimensions
print("TRAIN SHAPE:", train.shape)
print("TEST SHAPE:", test.shape)

# 3. Display first five transactions
print("\nFIRST 5 TRANSACTIONS:")
print(train.head().to_string())

# 4. Display column names
print("\nCOLUMN NAMES:")
print(train.columns.tolist())

# 5. Check fraud distribution
print("\nFRAUD DISTRIBUTION:")
print(train["is_fraud"].value_counts())

# 6. Check fraud percentage
fraud_rate = train["is_fraud"].mean() * 100
print(f"\nFRAUD RATE: {fraud_rate:.4f}%")

# 7. Check missing values
print("\nMISSING VALUES:")
print(train.isnull().sum().to_string())


# 8. Convert transaction dates to datetime
train["trans_date_trans_time"] = pd.to_datetime(
    train["trans_date_trans_time"]
)
test["trans_date_trans_time"] = pd.to_datetime(
    test["trans_date_trans_time"]
)

# 9. Check time ranges
print("\nTRAIN DATE RANGE:")
print(train["trans_date_trans_time"].min())
print(train["trans_date_trans_time"].max())

print("\nTEST DATE RANGE:")
print(test["trans_date_trans_time"].min())
print(test["trans_date_trans_time"].max())

# 10. Check test fraud distribution
print("\nTEST FRAUD DISTRIBUTION:")
print(test["is_fraud"].value_counts())
print(f"TEST FRAUD RATE: {test['is_fraud'].mean() * 100:.4f}%")

# 11. Check unique customers
print("\nUNIQUE CARDS:")
print("Train:", train["cc_num"].nunique())
print("Test:", test["cc_num"].nunique())

# 12. Check duplicate transaction IDs
print("\nDUPLICATE TRANSACTIONS:")
print("Train:", train["trans_num"].duplicated().sum())
print("Test:", test["trans_num"].duplicated().sum())

