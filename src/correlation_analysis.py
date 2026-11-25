from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ==========================================
# ADVANCED EDA - CORRELATION ANALYSIS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "fraudTrain.csv"
OUTPUT_DIR = BASE_DIR / "results" / "figures"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# 1. Load required columns
df = pd.read_csv(
    DATA_PATH,
    usecols=[
        "trans_date_trans_time",
        "trans_num",
        "cc_num",
        "amt",
        "city_pop",
        "lat",
        "long",
        "merch_lat",
        "merch_long",
        "is_fraud"
    ],
    dtype={"cc_num": "string"}
)

df["trans_date_trans_time"] = pd.to_datetime(
    df["trans_date_trans_time"]
)

# 2. Sort transactions chronologically
df = df.sort_values(
    ["trans_date_trans_time", "trans_num"],
    kind="mergesort"
).reset_index(drop=True)

# 3. Time features
df["hour"] = df["trans_date_trans_time"].dt.hour
df["day_of_week"] = df["trans_date_trans_time"].dt.day_of_week

# 4. Haversine distance
def haversine_distance(lat1, lon1, lat2, lon2):
    radius = 6371.0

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

    return 2 * radius * np.arcsin(np.sqrt(a))


df["distance_km"] = haversine_distance(
    df["lat"],
    df["long"],
    df["merch_lat"],
    df["merch_long"]
)

# 5. Historical behavioral features
card_groups = df.groupby("cc_num", sort=False)["amt"]

df["previous_tx_count"] = card_groups.cumcount()

previous_sum = (
    card_groups.cumsum() - df["amt"]
)

df["previous_avg_amt"] = (
    previous_sum
    / df["previous_tx_count"].replace(0, np.nan)
)

df["amount_ratio"] = (
    df["amt"]
    / df["previous_avg_amt"].replace(0, np.nan)
)

# 6. Select features
features = [
    "amt",
    "city_pop",
    "distance_km",
    "hour",
    "day_of_week",
    "previous_tx_count",
    "previous_avg_amt",
    "amount_ratio",
    "is_fraud"
]

corr_df = df[features].copy()

# 7. Calculate correlations
pearson_corr = corr_df.corr(method="pearson")
spearman_corr = corr_df.corr(method="spearman")

print("\n=== PEARSON CORRELATION WITH FRAUD ===")
print(
    pearson_corr["is_fraud"]
    .sort_values(ascending=False)
    .round(4)
    .to_string()
)

print("\n=== SPEARMAN CORRELATION WITH FRAUD ===")
print(
    spearman_corr["is_fraud"]
    .sort_values(ascending=False)
    .round(4)
    .to_string()
)

# 8. Heatmap function
def save_heatmap(matrix, title, filename):
    fig, ax = plt.subplots(figsize=(11, 9))

    im = ax.imshow(
        matrix.to_numpy(),
        cmap="coolwarm",
        vmin=-1,
        vmax=1
    )

    ax.set_xticks(range(len(matrix.columns)))
    ax.set_xticklabels(
        matrix.columns,
        rotation=45,
        ha="right"
    )

    ax.set_yticks(range(len(matrix.index)))
    ax.set_yticklabels(matrix.index)

    for i in range(len(matrix.index)):
        for j in range(len(matrix.columns)):
            value = matrix.iloc[i, j]

            ax.text(
                j, i,
                f"{value:.2f}",
                ha="center",
                va="center",
                fontsize=8
            )

    ax.set_title(title)

    fig.colorbar(
        im,
        ax=ax,
        label="Correlation Coefficient"
    )

    plt.tight_layout()
    plt.savefig(
        OUTPUT_DIR / filename,
        dpi=300
    )
    plt.show()


# 9. Save heatmaps
save_heatmap(
    pearson_corr,
    "Pearson Correlation Matrix",
    "pearson_correlation_heatmap.png"
)

save_heatmap(
    spearman_corr,
    "Spearman Correlation Matrix",
    "spearman_correlation_heatmap.png"
)

# 10. Save correlation matrices
pearson_corr.to_csv(
    OUTPUT_DIR / "pearson_correlation.csv"
)

spearman_corr.to_csv(
    OUTPUT_DIR / "spearman_correlation.csv"
)

print("\nCorrelation analysis completed.")
