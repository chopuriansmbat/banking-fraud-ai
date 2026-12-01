from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from src.explainability.shap_engine import ShapEngine

from src.preprocessing.prepare_model_data import (
    prepare_data,
    select_features,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]

RESULTS_DIR = (
    PROJECT_ROOT / "results" / "shap" / "errors"
)

GROUPS = ["TP", "TN", "FP", "FN"]

COLORS = {
    "TP": "#16865B",
    "TN": "#3478B8",
    "FP": "#E29B39",
    "FN": "#D95362",
}


def safe_divide(numerator, denominator):

    return (
        numerator / denominator
        if denominator > 0
        else np.nan
    )


def save_table(df, filename):

    df.to_csv(
        RESULTS_DIR / f"{filename}.csv",
        index=False,
    )

    print(f"\n=== {filename.upper()} ===")

    print(
        df.round(6).to_string(index=False)
    )


def save_figure(fig, filename):

    fig.tight_layout()

    fig.savefig(
        RESULTS_DIR / f"{filename}.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)


def create_analysis_data(engine):

    train_df, val_df = prepare_data()

    X_train, X_val, y_train, y_val = (
        select_features(
            train_df,
            val_df,
        )
    )

    X_val = engine.prepare_features(X_val)

    print("\nPredicting validation transactions...")

    scores = engine.model.predict_proba(
        X_val,
        iteration_range=engine.iteration_range,
    )[:, 1]

    predictions = (
        scores >= engine.threshold
    ).astype(int)

    actual = y_val.to_numpy()

    df = X_val.copy()

    df["actual_class"] = actual
    df["predicted_class"] = predictions
    df["risk_score"] = scores

    df["group"] = np.select(
        [
            (actual == 1) & (predictions == 1),
            (actual == 0) & (predictions == 0),
            (actual == 0) & (predictions == 1),
            (actual == 1) & (predictions == 0),
        ],
        GROUPS,
        default="Unknown",
    )

    df["threshold_distance"] = (
        df["risk_score"] - engine.threshold
    )

    df.index.name = "validation_index"

    assert len(df) == len(y_val)
    assert X_val.index.equals(y_val.index)
    assert df.index.is_unique
    assert not df["group"].eq("Unknown").any()

    expected_counts = {
        "TP": int(engine.config["validation_metrics"]["TP"]),
        "TN": int(engine.config["validation_metrics"]["TN"]),
        "FP": int(engine.config["validation_metrics"]["FP"]),
        "FN": int(engine.config["validation_metrics"]["FN"]),
    }

    actual_counts = df["group"].value_counts().to_dict()

    if actual_counts != expected_counts:
        raise ValueError(
            "Confusion matrix differs from saved model config"
        )

    print("\n=== CONFUSION MATRIX ===")

    print(df["group"].value_counts())

    print("\nPASS: Saved model metrics reproduced")

    return df


def financial_analysis(df):

    rows = []

    for group in GROUPS:

        subset = df[df["group"] == group]

        rows.append({
            "Group": group,
            "Transactions": len(subset),
            "Total_Amount": subset["amt"].sum(),
            "Mean_Amount": subset["amt"].mean(),
            "Median_Amount": subset["amt"].median(),
            "Min_Amount": subset["amt"].min(),
            "Max_Amount": subset["amt"].max(),
        })

    summary = pd.DataFrame(rows)

    save_table(
        summary,
        "financial_summary",
    )

    amounts = summary.set_index("Group")[
        "Total_Amount"
    ]

    detected_amount = amounts["TP"]
    missed_amount = amounts["FN"]

    total_fraud_amount = (
        detected_amount + missed_amount
    )

    amount_recall = safe_divide(
        detected_amount,
        total_fraud_amount,
    )

    count_recall = safe_divide(
        (df["group"] == "TP").sum(),
        df["actual_class"].sum(),
    )

    metrics = pd.DataFrame([{
        "Total_Fraud_Amount": total_fraud_amount,
        "Detected_Fraud_Amount": detected_amount,
        "Missed_Fraud_Amount": missed_amount,
        "False_Alert_Amount": amounts["FP"],
        "Count_Recall": count_recall,
        "Amount_Weighted_Recall": amount_recall,
        "Missed_Amount_Rate": safe_divide(
            missed_amount,
            total_fraud_amount,
        ),
    }])

    save_table(
        metrics,
        "financial_metrics",
    )

    fig, ax = plt.subplots(figsize=(9, 6))

    bars = ax.bar(
        ["Detected Fraud", "Missed Fraud"],
        [detected_amount, missed_amount],
        color=[COLORS["TP"], COLORS["FN"]],
    )

    ax.bar_label(
        bars,
        labels=[
            f"${detected_amount:,.2f}",
            f"${missed_amount:,.2f}",
        ],
        padding=4,
    )

    ax.set_ylabel("Transaction Amount ($)")
    ax.set_title("Fraud Transaction Amount Coverage")
    ax.margins(y=0.15)

    save_figure(fig, "fraud_amount_coverage")


def feature_comparison(df, features):

    rows = []

    for feature in features:

        for group in GROUPS:

            values = df.loc[
                df["group"] == group,
                feature,
            ]

            rows.append({
                "Feature": feature,
                "Group": group,
                "Count": values.count(),
                "Missing": values.isna().sum(),
                "Mean": values.mean(),
                "Median": values.median(),
                "Std": values.std(),
                "P25": values.quantile(0.25),
                "P75": values.quantile(0.75),
                "P95": values.quantile(0.95),
            })

    summary = pd.DataFrame(rows)

    save_table(
        summary,
        "feature_comparison",
    )

    for feature in features:

        values = [
            df.loc[
                df["group"] == group,
                feature,
            ].dropna().to_numpy()
            for group in GROUPS
        ]

        fig, ax = plt.subplots(
            figsize=(9, 6)
        )

        boxes = ax.boxplot(
            values,
            tick_labels=GROUPS,
            patch_artist=True,
            showfliers=False,
        )

        for patch, group in zip(
            boxes["boxes"],
            GROUPS,
        ):
            patch.set_facecolor(
                COLORS[group]
            )
            patch.set_alpha(0.65)

        ax.set_title(
            f"{feature} by Prediction Group"
        )

        ax.set_ylabel(feature)

        ax.grid(
            axis="y",
            alpha=0.2,
        )

        save_figure(
            fig,
            f"comparison_{feature}",
        )


def grouped_error_analysis(df, column):

    rows = []

    for value, subset in df.groupby(
        column,
        observed=True,
        dropna=False,
    ):

        counts = subset["group"].value_counts()

        tp = int(counts.get("TP", 0))
        tn = int(counts.get("TN", 0))
        fp = int(counts.get("FP", 0))
        fn = int(counts.get("FN", 0))

        rows.append({
            "Group": value,
            "Transactions": len(subset),
            "Actual_Fraud": tp + fn,
            "Actual_Legitimate": tn + fp,
            "TP": tp,
            "TN": tn,
            "FP": fp,
            "FN": fn,
            "Fraud_Rate": safe_divide(
                tp + fn,
                len(subset),
            ),
            "Recall": safe_divide(
                tp,
                tp + fn,
            ),
            "Precision": safe_divide(
                tp,
                tp + fp,
            ),
            "FPR": safe_divide(
                fp,
                tn + fp,
            ),
            "FNR": safe_divide(
                fn,
                tp + fn,
            ),
            "Missed_Fraud_Amount": subset.loc[
                subset["group"] == "FN",
                "amt",
            ].sum(),
        })

    summary = pd.DataFrame(rows)

    save_table(
        summary,
        f"errors_by_{column}",
    )

    labels = summary["Group"].astype(str)

    x = np.arange(len(summary))

    fig, ax = plt.subplots(
        figsize=(12, 6)
    )

    ax.bar(
        x - 0.2,
        summary["FP"],
        width=0.4,
        color=COLORS["FP"],
        label="False Positive",
    )

    ax.bar(
        x + 0.2,
        summary["FN"],
        width=0.4,
        color=COLORS["FN"],
        label="False Negative",
    )

    ax.set_xticks(x)

    ax.set_xticklabels(
        labels,
        rotation=45,
        ha="right",
    )

    ax.set_ylabel("Number of Errors")
    ax.set_title(f"Prediction Errors by {column}")
    ax.legend()

    save_figure(
        fig,
        f"errors_by_{column}",
    )

    # Separate rate-based plots because
    # FPR and FNR have different denominators.

    for metric in ["FPR", "FNR"]:

        fig, ax = plt.subplots(
            figsize=(12, 6)
        )

        ax.bar(
            x,
            summary[metric] * 100,
            color=(
                COLORS["FP"]
                if metric == "FPR"
                else COLORS["FN"]
            ),
        )

        ax.set_xticks(x)

        ax.set_xticklabels(
            labels,
            rotation=45,
            ha="right",
        )

        ax.set_ylabel(f"{metric} (%)")
        ax.set_title(f"{metric} by {column}")

        save_figure(
            fig,
            f"{metric.lower()}_by_{column}",
        )

    return summary


def threshold_analysis(df, threshold):

    errors = df[
        df["group"].isin(["FP", "FN"])
    ].copy()

    errors["absolute_distance"] = (
        errors["threshold_distance"].abs()
    )

    errors["distance_band"] = pd.cut(
        errors["absolute_distance"],
        bins=[
            -np.inf,
            0.01,
            0.05,
            0.10,
            0.25,
            np.inf,
        ],
        labels=[
            "0-1 pp",
            "1-5 pp",
            "5-10 pp",
            "10-25 pp",
            "Above 25 pp",
        ],
    )

    summary = pd.crosstab(
        errors["distance_band"],
        errors["group"],
        dropna=False,
    ).reset_index()

    save_table(
        summary,
        "threshold_error_bands",
    )

    rows = []

    for group in ["FP", "FN"]:

        subset = errors[
            errors["group"] == group
        ]

        rows.append({
            "Group": group,
            "Errors": len(subset),
            "Min_Score": subset["risk_score"].min(),
            "Mean_Score": subset["risk_score"].mean(),
            "Median_Score": subset["risk_score"].median(),
            "Max_Score": subset["risk_score"].max(),
            "Within_1pp": (
                subset["absolute_distance"] <= 0.01
            ).sum(),
            "Within_5pp": (
                subset["absolute_distance"] <= 0.05
            ).sum(),
            "Beyond_10pp": (
                subset["absolute_distance"] > 0.10
            ).sum(),
        })

    save_table(
        pd.DataFrame(rows),
        "threshold_error_summary",
    )

    fig, ax = plt.subplots(
        figsize=(11, 6)
    )

    for group in ["FP", "FN"]:

        subset = errors[
            errors["group"] == group
        ]

        ax.hist(
            subset["risk_score"],
            bins=np.linspace(0, 1, 31),
            alpha=0.65,
            color=COLORS[group],
            label=group,
        )

    ax.axvline(
        threshold,
        color="black",
        linestyle="--",
        label=f"Threshold = {threshold:.4f}",
    )

    ax.set_xlabel("Model Risk Score")
    ax.set_ylabel("Number of Errors")
    ax.set_title("Risk Score Distribution of Errors")
    ax.legend()

    save_figure(
        fig,
        "error_score_distribution",
    )

    return errors


def shap_error_analysis(engine, errors):

    X_errors = errors[
        engine.features
    ].copy()

    results = engine.explain(X_errors)

    engine.verify(results)

    shap_df = pd.DataFrame(
        results["shap_values"],
        columns=engine.features,
        index=errors.index,
    )

    shap_df.index.name = "validation_index"

    rows = []

    for group in ["FP", "FN"]:

        indices = errors.index[
            errors["group"] == group
        ]

        group_shap = shap_df.loc[indices]

        for feature in engine.features:

            values = group_shap[feature]

            rows.append({
                "Group": group,
                "Feature": feature,
                "Mean_SHAP": values.mean(),
                "Mean_Absolute_SHAP": values.abs().mean(),
                "Positive_SHAP_Rate": (values > 0).mean(),
                "Negative_SHAP_Rate": (values < 0).mean(),
            })

    summary = pd.DataFrame(rows)

    summary = summary.sort_values(
        ["Group", "Mean_Absolute_SHAP"],
        ascending=[True, False],
    )

    save_table(
        summary,
        "error_shap_summary",
    )

    for group in ["FP", "FN"]:

        subset = summary[
            summary["Group"] == group
        ].sort_values("Mean_SHAP")

        fig, ax = plt.subplots(
            figsize=(10, 8)
        )

        colors = [
            "#E84B64" if value > 0
            else "#3478B8"
            for value in subset["Mean_SHAP"]
        ]

        ax.barh(
            subset["Feature"],
            subset["Mean_SHAP"],
            color=colors,
        )

        ax.axvline(
            0,
            color="black",
            linewidth=0.8,
        )

        ax.set_xlabel("Mean SHAP Contribution")
        ax.set_title(f"SHAP Error Analysis - {group}")

        save_figure(
            fig,
            f"shap_error_{group}",
        )

    combined = errors.join(
        shap_df.add_prefix("SHAP_")
    )

    # Identify strongest positive and
    # strongest negative contribution.

    combined["Top_Positive_Feature"] = (
        shap_df.idxmax(axis=1)
        .where(shap_df.max(axis=1) > 0)
    )

    combined["Top_Positive_SHAP"] = (
        shap_df.max(axis=1)
        .where(shap_df.max(axis=1) > 0)
    )

    combined["Top_Negative_Feature"] = (
        shap_df.idxmin(axis=1)
        .where(shap_df.min(axis=1) < 0)
    )

    combined["Top_Negative_SHAP"] = (
        shap_df.min(axis=1)
        .where(shap_df.min(axis=1) < 0)
    )

    combined.to_csv(
        RESULTS_DIR / "all_errors_with_shap.csv"
    )

    for group in ["FP", "FN"]:

        subset = combined[
            combined["group"] == group
        ]

        subset.to_csv(
            RESULTS_DIR / f"{group}_transactions.csv"
        )

        print(f"\n=== {group}: TOP POSITIVE FEATURES ===")

        print(
            subset["Top_Positive_Feature"]
            .value_counts(dropna=False)
            .to_string()
        )

        print(f"\n=== {group}: TOP NEGATIVE FEATURES ===")

        print(
            subset["Top_Negative_Feature"]
            .value_counts(dropna=False)
            .to_string()
        )

    return combined


def main():

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("=== COMPLETE ERROR ANALYSIS ===")

    engine = ShapEngine()

    df = create_analysis_data(engine)

    # 1. Financial impact

    financial_analysis(df)

    # 2. Numeric feature comparisons

    feature_comparison(
        df,
        [
            "amt",
            "amount_sum_last_24h",
            "amount_ratio",
            "previous_avg_amt",
            "previous_tx_count",
            "minutes_since_last_tx",
            "tx_count_last_1h",
            "tx_count_last_24h",
            "distance_km",
            "age",
        ],
    )

    # 3. Transaction amount groups

    df["amount_group"] = pd.cut(
        df["amt"],
        bins=[
            -np.inf,
            10,
            25,
            50,
            100,
            250,
            500,
            1000,
            np.inf,
        ],
        labels=[
            "Up to $10",
            "$10-25",
            "$25-50",
            "$50-100",
            "$100-250",
            "$250-500",
            "$500-1000",
            "Above $1000",
        ],
    )

    # 4. Demographic groups

    df["age_group"] = pd.cut(
        df["age"],
        bins=[
            -np.inf,
            17,
            24,
            34,
            44,
            54,
            64,
            np.inf,
        ],
        labels=[
            "Under 18",
            "18-24",
            "25-34",
            "35-44",
            "45-54",
            "55-64",
            "65+",
        ],
    )

    # 5. Group-level error rates

    for column in [
        "category",
        "hour",
        "amount_group",
        "gender",
        "age_group",
    ]:

        grouped_error_analysis(
            df,
            column,
        )

    # 6. Threshold analysis

    errors = threshold_analysis(
        df,
        engine.threshold,
    )

    # 7. SHAP explanations of all errors

    combined = shap_error_analysis(
        engine,
        errors,
    )

    # 8. Highest-value missed fraud

    largest_fn = combined[
        combined["group"] == "FN"
    ].nlargest(10, "amt")

    columns = [
        "amt",
        "category",
        "hour",
        "risk_score",
        "amount_sum_last_24h",
        "amount_ratio",
        "Top_Positive_Feature",
        "Top_Positive_SHAP",
        "Top_Negative_Feature",
        "Top_Negative_SHAP",
    ]

    save_table(
        largest_fn[columns].reset_index(),
        "largest_missed_fraud",
    )

    # 9. Highest-score false positives

    highest_fp = combined[
        combined["group"] == "FP"
    ].nlargest(10, "risk_score")

    save_table(
        highest_fp[columns].reset_index(),
        "highest_score_false_positives",
    )

    # 10. Final verification

    assert len(combined) == 151
    assert (combined["group"] == "FP").sum() == 78
    assert (combined["group"] == "FN").sum() == 73

    assert combined.index.is_unique

    print("\n=== FINAL VERIFICATION ===")

    print("PASS: All 151 errors analyzed")
    print("PASS: All 78 false positives included")
    print("PASS: All 73 false negatives included")
    print("PASS: No duplicate error indices")

    print("\n=== RESULTS SAVED ===")

    files = sorted(RESULTS_DIR.iterdir())

    for path in files:
        print(path.name)

    print("\nTotal files:", len(files))
    print("Output directory:", RESULTS_DIR)

    print(
        "\nSUCCESS: Complete error analysis completed"
    )


if __name__ == "__main__":
    main()
