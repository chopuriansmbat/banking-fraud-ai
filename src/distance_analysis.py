from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ==========================================
# ADVANCED EDA - DISTANCE ANALYSIS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "fraudTrain.csv"
OUTPUT_DIR = BASE_DIR / "results" / "figures"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# 1. Load required columns
df = pd.read_csv(
    DATA_PATH,
    usecols=[
        "lat", "long",
        "merch_lat", "merch_long",
        "is_fraud"
    ]
)

# 2. Haversine distance calculation
def haversine_distance(lat1, lon1, lat2, lon2):
    earth_radius = 6371.0

    lat1 = np.radians(lat1)
    lon1 = np.radians(lon1)
    lat2 = np.radians(lat2)
    lon2 = np.radians(lon2)

    dlat = lat2 - lat1
    dlon = lon2 - lon1

    a = (
        np.sin(dlat / 2) ** 2
        + np.cos(lat1) * np.cos(lat2)
        * np.sin(dlon / 2) ** 2
    )

    a = np.clip(a, 0, 1)

    return (
        2 * earth_radius
        * np.arcsin(np.sqrt(a))
    )


# 3. Calculate distance
df["distance_km"] = haversine_distance(
    df["lat"],
    df["long"],
    df["merch_lat"],
    df["merch_long"]
)

# 4. Distance statistics
print("\n=== DISTANCE STATISTICS ===")

print(
    df.groupby("is_fraud")["distance_km"]
    .describe(percentiles=[0.25, 0.5, 0.75, 0.95, 0.99])
    .round(2)
    .to_string()
)

# 5. Compare distance distributions
plt.figure(figsize=(11, 6))

for fraud_value, label, color in [
    (0, "Legitimate", "steelblue"),
    (1, "Fraud", "indianred")
]:
    subset = df.loc[
        df["is_fraud"] == fraud_value,
        "distance_km"
    ]

    plt.hist(
        subset,
        bins=60,
        density=True,
        alpha=0.5,
        label=label,
        color=color
    )

plt.title("Home-to-Merchant Distance Distribution")
plt.xlabel("Distance (km)")
plt.ylabel("Density")
plt.legend()
plt.grid(alpha=0.3)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "distance_distribution.png",
    dpi=300
)

plt.show()

# 6. Distance groups
bins = [0, 25, 50, 100, 150, 200, 500, np.inf]

labels = [
    "0-25", "25-50", "50-100",
    "100-150", "150-200",
    "200-500", "500+"
]

df["distance_group"] = pd.cut(
    df["distance_km"],
    bins=bins,
    labels=labels,
    include_lowest=True
)

distance_stats = (
    df.groupby("distance_group", observed=True)["is_fraud"]
    .agg(
        transactions="count",
        fraud_count="sum",
        fraud_rate="mean"
    )
)

distance_stats["fraud_rate_pct"] = (
    distance_stats["fraud_rate"] * 100
)

print("\n=== FRAUD BY DISTANCE ===")

print(
    distance_stats[
        ["transactions", "fraud_count", "fraud_rate_pct"]
    ].round(4).to_string()
)

# 7. Fraud rate chart
plt.figure(figsize=(11, 6))

plt.bar(
    distance_stats.index.astype(str),
    distance_stats["fraud_rate_pct"],
    color="indianred"
)

plt.title("Fraud Rate by Home-to-Merchant Distance")
plt.xlabel("Distance Group (km)")
plt.ylabel("Fraud Rate (%)")
plt.grid(axis="y", alpha=0.3)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "fraud_by_distance.png",
    dpi=300
)

plt.show()

print("\nCharts saved successfully.")
