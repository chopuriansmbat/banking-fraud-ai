import pandas as pd

train = pd.read_csv("data/fraudTrain.csv")
test = pd.read_csv("data/fraudTest.csv")

for name, df in [("TRAIN", train), ("TEST", test)]:
    print(f"\n========== {name} ==========")

    print("Rows:", len(df))
    print("Missing values:", df.isna().sum().sum())
    print("Duplicate rows:", df.duplicated().sum())
    print("Duplicate transaction IDs:", df["trans_num"].duplicated().sum())

    print("Zero or negative amounts:", (df["amt"] <= 0).sum())

    invalid_coordinates = (
        ~df["lat"].between(-90, 90)
        | ~df["merch_lat"].between(-90, 90)
        | ~df["long"].between(-180, 180)
        | ~df["merch_long"].between(-180, 180)
    )

    print("Invalid coordinates:", invalid_coordinates.sum())

    transaction_date = pd.to_datetime(
        df["trans_date_trans_time"],
        errors="coerce"
    )

    birth_date = pd.to_datetime(
        df["dob"],
        errors="coerce"
    )

    age = (
        transaction_date.dt.year - birth_date.dt.year
        - (
            (transaction_date.dt.month < birth_date.dt.month)
            | (
                (transaction_date.dt.month == birth_date.dt.month)
                & (transaction_date.dt.day < birth_date.dt.day)
            )
        ).astype(int)
    )

    print("Invalid transaction dates:", transaction_date.isna().sum())
    print("Invalid birth dates:", birth_date.isna().sum())
    print("Ages below 18 or above 100:", ((age < 18) | (age > 100)).sum())

    print("\nColumn data types:")
    print(df.dtypes.to_string())


# Detailed age analysis (training data only)

dates = pd.to_datetime(train["trans_date_trans_time"])
births = pd.to_datetime(train["dob"])

age = (
    dates.dt.year - births.dt.year
    - (
        (dates.dt.month < births.dt.month)
        | (
            (dates.dt.month == births.dt.month)
            & (dates.dt.day < births.dt.day)
        )
    ).astype(int)
)

train_age = train.assign(age=age)

print("\n=== AGE ANALYSIS ===")

print("Minimum age:", age.min())
print("Maximum age:", age.max())
print("Median age:", age.median())

print("Transactions with age < 18:", (age < 18).sum())
print("Transactions with age > 100:", (age > 100).sum())

print(
    "Unique cards with flagged ages:",
    train_age.loc[
        (age < 18) | (age > 100),
        "cc_num"
    ].nunique()
)

print("\nAGE DISTRIBUTION:")
print(
    age.describe(
        percentiles=[0.01, 0.25, 0.50, 0.75, 0.99]
    ).to_string()
)


print("\n=== UNDER 18 AGE DISTRIBUTION ===")

under_18 = train_age[train_age["age"] < 18]

age_summary = under_18.groupby("age").agg(
    transactions=("trans_num", "count"),
    unique_cards=("cc_num", "nunique"),
    fraud_count=("is_fraud", "sum")
)

age_summary["fraud_rate_pct"] = (
    age_summary["fraud_count"]
    / age_summary["transactions"]
    * 100
)

print(age_summary.round(3).to_string())


import os
import matplotlib.pyplot as plt

# Create output directory
os.makedirs("results/figures", exist_ok=True)

# Plot 1: Transactions by Age
plt.figure(figsize=(9, 5))

plt.bar(
    age_summary.index,
    age_summary["transactions"],
    color="steelblue"
)

plt.title("Transactions by Age (Under 18)")
plt.xlabel("Age")
plt.ylabel("Number of Transactions")
plt.xticks(age_summary.index)
plt.grid(axis="y", alpha=0.3)

plt.tight_layout()
plt.savefig(
    "results/figures/under18_transactions.png",
    dpi=300
)
plt.show()

# Plot 2: Fraud Rate by Age
plt.figure(figsize=(9, 5))

plt.bar(
    age_summary.index,
    age_summary["fraud_rate_pct"],
    color="indianred"
)

plt.title("Fraud Rate by Age (Under 18)")
plt.xlabel("Age")
plt.ylabel("Fraud Rate (%)")
plt.xticks(age_summary.index)
plt.grid(axis="y", alpha=0.3)

plt.tight_layout()
plt.savefig(
    "results/figures/under18_fraud_rate.png",
    dpi=300
)
plt.show()


# ==========================================
# FRAUD DISTRIBUTION AMONG 17-YEAR-OLD CARDS
# ==========================================

age_17 = train_age[train_age["age"] == 17].copy()

card_summary = (
    age_17.groupby("cc_num")
    .agg(
        transactions=("trans_num", "count"),
        fraud_count=("is_fraud", "sum")
    )
    .sort_values("fraud_count", ascending=False)
)

card_summary["fraud_rate_pct"] = (
    card_summary["fraud_count"]
    / card_summary["transactions"]
    * 100
)

# Use anonymous labels instead of displaying card numbers
card_summary["card_label"] = [
    f"Card {i + 1}" for i in range(len(card_summary))
]

print("\n=== AGE 17: FRAUD BY CARD ===")

print(
    card_summary[
        ["card_label", "transactions",
         "fraud_count", "fraud_rate_pct"]
    ].round(3).to_string(index=False)
)

print("\nTotal fraud:", card_summary["fraud_count"].sum())

print(
    "Cards with fraud:",
    (card_summary["fraud_count"] > 0).sum()
)

print(
    "Fraud in top 2 cards:",
    card_summary["fraud_count"].head(2).sum()
)


# ==========================================
# PLOT: FRAUD COUNT BY CARD (AGE 17)
# ==========================================

plt.figure(figsize=(10, 5))

plt.bar(
    card_summary["card_label"],
    card_summary["fraud_count"],
    color="indianred"
)

plt.title("Fraud Transactions by Card (Age 17)")
plt.xlabel("Anonymized Card")
plt.ylabel("Number of Fraud Transactions")
plt.grid(axis="y", alpha=0.3)

plt.tight_layout()

plt.savefig(
    "results/figures/age17_fraud_by_card.png",
    dpi=300
)

plt.show()
