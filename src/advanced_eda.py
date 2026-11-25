from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

# ==========================================
# ADVANCED EDA - TIME ANALYSIS
# PART 1: FRAUD BY HOUR
# ==========================================

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "fraudTrain.csv"
OUTPUT_DIR = BASE_DIR / "results" / "figures"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# 1. Load only the columns needed
df = pd.read_csv(
    DATA_PATH,
    usecols=["trans_date_trans_time", "is_fraud"],
    parse_dates=["trans_date_trans_time"]
)

print("Dataset shape:", df.shape)

# 2. Extract transaction hour
df["hour"] = df["trans_date_trans_time"].dt.hour

# 3. Calculate statistics for each hour
hourly_stats = (
    df.groupby("hour")["is_fraud"]
    .agg(
        transactions="count",
        fraud_count="sum",
        fraud_rate="mean"
    )
)

hourly_stats["fraud_rate_pct"] = (
    hourly_stats["fraud_rate"] * 100
)

print("\n=== FRAUD BY HOUR ===")
print(
    hourly_stats[
        ["transactions", "fraud_count", "fraud_rate_pct"]
    ].round(4).to_string()
)

# 4. Find the hours with highest and lowest fraud rates
highest_hour = hourly_stats["fraud_rate_pct"].idxmax()
lowest_hour = hourly_stats["fraud_rate_pct"].idxmin()

print("\nHighest fraud rate hour:", highest_hour)
print("Lowest fraud rate hour:", lowest_hour)

# 5. Create fraud rate chart
plt.figure(figsize=(12, 6))

plt.plot(
    hourly_stats.index,
    hourly_stats["fraud_rate_pct"],
    marker="o",
    linewidth=2,
    color="indianred"
)

plt.title("Fraud Rate by Transaction Hour")
plt.xlabel("Hour of Day")
plt.ylabel("Fraud Rate (%)")
plt.xticks(range(24))
plt.grid(alpha=0.3)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "fraud_by_hour.png",
    dpi=300
)

plt.show()

# 6. Create transaction volume chart
plt.figure(figsize=(12, 6))

plt.bar(
    hourly_stats.index,
    hourly_stats["transactions"],
    color="steelblue"
)

plt.title("Transaction Volume by Hour")
plt.xlabel("Hour of Day")
plt.ylabel("Number of Transactions")
plt.xticks(range(24))
plt.grid(axis="y", alpha=0.3)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "transactions_by_hour.png",
    dpi=300
)

plt.show()

print("\nCharts saved successfully.")



# ==========================================
# TIME ANALYSIS - PART 2
# FRAUD BY DAY OF WEEK
# ==========================================

# 0 = Monday, 6 = Sunday
df["day_of_week"] = (
    df["trans_date_trans_time"].dt.dayofweek
)

day_names = [
    "Monday", "Tuesday", "Wednesday",
    "Thursday", "Friday", "Saturday", "Sunday"
]

# Calculate daily statistics
daily_stats = (
    df.groupby("day_of_week")["is_fraud"]
    .agg(
        transactions="count",
        fraud_count="sum",
        fraud_rate="mean"
    )
)

daily_stats["fraud_rate_pct"] = (
    daily_stats["fraud_rate"] * 100
)

daily_stats.index = day_names

print("\n=== FRAUD BY DAY OF WEEK ===")

print(
    daily_stats[
        ["transactions", "fraud_count", "fraud_rate_pct"]
    ].round(4).to_string()
)

# Plot fraud rate by day
plt.figure(figsize=(11, 6))

plt.bar(
    daily_stats.index,
    daily_stats["fraud_rate_pct"],
    color="indianred"
)

plt.title("Fraud Rate by Day of Week")
plt.xlabel("Day of Week")
plt.ylabel("Fraud Rate (%)")
plt.xticks(rotation=30)
plt.grid(axis="y", alpha=0.3)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "fraud_by_day_of_week.png",
    dpi=300
)

plt.show()

# Plot transaction volume by day
plt.figure(figsize=(11, 6))

plt.bar(
    daily_stats.index,
    daily_stats["transactions"],
    color="steelblue"
)

plt.title("Transaction Volume by Day of Week")
plt.xlabel("Day of Week")
plt.ylabel("Number of Transactions")
plt.xticks(rotation=30)
plt.grid(axis="y", alpha=0.3)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "transactions_by_day_of_week.png",
    dpi=300
)

plt.show()



# ==========================================
# TIME ANALYSIS - PART 3
# MONTHLY FRAUD TREND
# ==========================================

# Extract year-month
df["year_month"] = (
    df["trans_date_trans_time"]
    .dt.to_period("M")
)

monthly_stats = (
    df.groupby("year_month")["is_fraud"]
    .agg(
        transactions="count",
        fraud_count="sum",
        fraud_rate="mean"
    )
)

monthly_stats["fraud_rate_pct"] = (
    monthly_stats["fraud_rate"] * 100
)

print("\n=== MONTHLY FRAUD TREND ===")

print(
    monthly_stats[
        ["transactions", "fraud_count", "fraud_rate_pct"]
    ].round(4).to_string()
)

# Create monthly fraud rate chart
plt.figure(figsize=(13, 6))

plt.plot(
    monthly_stats.index.astype(str),
    monthly_stats["fraud_rate_pct"],
    marker="o",
    linewidth=2,
    color="indianred"
)

plt.title("Monthly Fraud Rate Trend")
plt.xlabel("Year-Month")
plt.ylabel("Fraud Rate (%)")
plt.xticks(rotation=45)
plt.grid(alpha=0.3)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "monthly_fraud_rate.png",
    dpi=300
)

plt.show()

# Create monthly transaction volume chart
plt.figure(figsize=(13, 6))

plt.bar(
    monthly_stats.index.astype(str),
    monthly_stats["transactions"],
    color="steelblue"
)

plt.title("Monthly Transaction Volume")
plt.xlabel("Year-Month")
plt.ylabel("Number of Transactions")
plt.xticks(rotation=45)
plt.grid(axis="y", alpha=0.3)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "monthly_transaction_volume.png",
    dpi=300
)

plt.show()


