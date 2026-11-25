import os
import numpy as np
import matplotlib.pyplot as plt

# Actual validation results
metrics = ["PR-AUC", "ROC-AUC", "Precision", "Recall", "F1"]

logistic = [0.4044, 0.9806, 0.2032, 0.9018, 0.3317]
xgboost = [0.9834, 0.9998, 0.8330, 0.9727, 0.8974]

false_positives = [5439, 300]

# Create figure
fig, axes = plt.subplots(1, 2, figsize=(15, 6))

fig.suptitle(
    "Fraud Detection: Logistic Regression vs XGBoost",
    fontsize=17,
    fontweight="bold"
)

# Chart 1: Performance metrics
x = np.arange(len(metrics))
width = 0.35

bars1 = axes[0].bar(
    x - width / 2,
    logistic,
    width,
    label="Logistic Regression",
    color="#F4A261"
)

bars2 = axes[0].bar(
    x + width / 2,
    xgboost,
    width,
    label="XGBoost",
    color="#2878B5"
)

axes[0].set_title("Model Performance")
axes[0].set_ylabel("Score")
axes[0].set_xticks(x)
axes[0].set_xticklabels(metrics, rotation=20)
axes[0].set_ylim(0, 1.15)
axes[0].legend()
axes[0].grid(axis="y", alpha=0.2)

for bars in [bars1, bars2]:
    for bar in bars:
        height = bar.get_height()
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            height + 0.02,
            f"{height:.3f}",
            ha="center",
            fontsize=9
        )

# Chart 2: False positives
models = ["Logistic Regression", "XGBoost"]

bars = axes[1].bar(
    models,
    false_positives,
    color=["#F4A261", "#2878B5"],
    width=0.5
)

axes[1].set_title("False Positives (Lower is Better)")
axes[1].set_ylabel("Number of False Alerts")
axes[1].set_ylim(0, 6500)
axes[1].grid(axis="y", alpha=0.2)

for bar in bars:
    height = bar.get_height()
    axes[1].text(
        bar.get_x() + bar.get_width() / 2,
        height + 100,
        f"{int(height):,}",
        ha="center",
        fontsize=12,
        fontweight="bold"
    )

reduction = (
    (false_positives[0] - false_positives[1])
    / false_positives[0]
) * 100

axes[1].text(
    0.5,
    0.85,
    f"{reduction:.1f}% fewer false alerts",
    transform=axes[1].transAxes,
    ha="center",
    fontsize=12,
    fontweight="bold"
)

fig.text(
    0.5,
    0.02,
    "Validation: 259,335 transactions | Decision threshold: 0.5",
    ha="center",
    fontsize=10
)

plt.tight_layout(rect=[0, 0.05, 1, 0.94])

os.makedirs("results", exist_ok=True)

plt.savefig(
    "results/model_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("\nChart saved: results/model_comparison.png")
