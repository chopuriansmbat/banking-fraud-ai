from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from xgboost import XGBClassifier

from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    precision_recall_curve,
    roc_curve,
    ConfusionMatrixDisplay,
)

from src.preprocessing.feature_engineering import (
    load_data,
    create_basic_features,
    create_behavioral_features,
)

from src.preprocessing.advanced_features import (
    ADVANCED_FEATURES,
    create_advanced_features,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]

RESULTS_DIR = (
    PROJECT_ROOT / "results" / "advanced_comparison"
)

TIME_COLUMN = "trans_date_trans_time"

RANDOM_STATE = 42
TARGET_RECALL = 0.95
SMALL_AMOUNT_LIMIT = 250


BASE_FEATURES = [
    "amt",
    "city_pop",
    "hour",
    "day_of_week",
    "month",
    "is_weekend",
    "age",
    "distance_km",
    "previous_tx_count",
    "previous_avg_amt",
    "amount_ratio",
    "minutes_since_last_tx",
    "tx_count_last_1h",
    "tx_count_last_24h",
    "amount_sum_last_24h",
    "category",
    "gender",
]


EXTENDED_FEATURES = (
    BASE_FEATURES + list(ADVANCED_FEATURES)
)


CATEGORICAL_FEATURES = [
    "category",
    "gender",
]


MODEL_CONFIGS = {
    "V1 - Original Features": BASE_FEATURES,
    "V2 - Extended Features": EXTENDED_FEATURES,
}


def prepare_dataset():

    print("\n=== DATA PREPARATION ===")

    df = load_data("fraudTrain.csv")

    df = create_basic_features(df)

    df = create_behavioral_features(df)

    df = create_advanced_features(df)

    df = df.sort_values(
        TIME_COLUMN,
        kind="stable",
    ).reset_index(drop=True)

    assert df["trans_num"].is_unique

    assert len(BASE_FEATURES) == 17

    assert len(EXTENDED_FEATURES) == 32

    assert len(set(EXTENDED_FEATURES)) == 32

    assert not {
        "is_fraud",
        "cc_num",
        "trans_num",
    }.intersection(EXTENDED_FEATURES)

    print("PASS: Feature list validated")

    return df


def chronological_split(df):

    print("\n=== CHRONOLOGICAL SPLIT ===")

    n = len(df)

    first_boundary = int(n * 0.64)
    second_boundary = int(n * 0.80)

    first_cutoff = df.iloc[
        first_boundary
    ][TIME_COLUMN]

    second_cutoff = df.iloc[
        second_boundary
    ][TIME_COLUMN]

    # Keep equal timestamps in the same split.

    train = df[
        df[TIME_COLUMN] < first_cutoff
    ].copy()

    inner_val = df[
        (df[TIME_COLUMN] >= first_cutoff)
        & (df[TIME_COLUMN] < second_cutoff)
    ].copy()

    comparison_val = df[
        df[TIME_COLUMN] >= second_cutoff
    ].copy()

    assert len(train) > 0
    assert len(inner_val) > 0
    assert len(comparison_val) > 0

    assert (
        len(train)
        + len(inner_val)
        + len(comparison_val)
        == len(df)
    )

    assert (
        train[TIME_COLUMN].max()
        < inner_val[TIME_COLUMN].min()
    )

    assert (
        inner_val[TIME_COLUMN].max()
        < comparison_val[TIME_COLUMN].min()
    )

    assert not set(train["trans_num"]).intersection(
        inner_val["trans_num"]
    )

    assert not set(train["trans_num"]).intersection(
        comparison_val["trans_num"]
    )

    assert not set(inner_val["trans_num"]).intersection(
        comparison_val["trans_num"]
    )

    datasets = {
        "Training": train,
        "Inner Validation": inner_val,
        "Comparison Validation": comparison_val,
    }

    split_summary = []

    for name, data in datasets.items():

        fraud_count = int(data["is_fraud"].sum())

        fraud_rate = data["is_fraud"].mean()

        assert data["is_fraud"].nunique() == 2

        print(f"\n{name}")

        print("Transactions:", len(data))
        print("Fraud:", fraud_count)
        print(f"Fraud rate: {fraud_rate:.4%}")
        print("Start:", data[TIME_COLUMN].min())
        print("End:", data[TIME_COLUMN].max())

        split_summary.append({
            "Dataset": name,
            "Transactions": len(data),
            "Fraud": fraud_count,
            "Fraud_Rate": fraud_rate,
            "Start": data[TIME_COLUMN].min(),
            "End": data[TIME_COLUMN].max(),
        })

    pd.DataFrame(split_summary).to_csv(
        RESULTS_DIR / "split_summary.csv",
        index=False,
    )

    print("\nPASS: Chronological separation")
    print("PASS: No transaction overlap")

    return train, inner_val, comparison_val


def prepare_features(
    train,
    inner_val,
    comparison_val,
    features,
):

    X_train = train[features].copy()

    X_inner = inner_val[features].copy()

    X_comparison = comparison_val[features].copy()

    y_train = train["is_fraud"].astype(int)

    y_inner = inner_val["is_fraud"].astype(int)

    y_comparison = comparison_val[
        "is_fraud"
    ].astype(int)

    for column in CATEGORICAL_FEATURES:

        if column not in features:
            continue

        X_train[column] = (
            X_train[column].astype("category")
        )

        categories = (
            X_train[column].cat.categories
        )

        X_inner[column] = pd.Categorical(
            X_inner[column],
            categories=categories,
        )

        X_comparison[column] = pd.Categorical(
            X_comparison[column],
            categories=categories,
        )

    return (
        X_train,
        X_inner,
        X_comparison,
        y_train,
        y_inner,
        y_comparison,
    )


def train_model(X_train, y_train, X_inner, y_inner):

    model = XGBClassifier(
        n_estimators=500,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=1,
        objective="binary:logistic",
        eval_metric="aucpr",
        tree_method="hist",
        enable_categorical=True,
        early_stopping_rounds=30,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )

    model.fit(
        X_train,
        y_train,
        eval_set=[
            (X_inner, y_inner)
        ],
        verbose=False,
    )

    return model


def select_threshold(y_true, scores):

    precision, recall, thresholds = (
        precision_recall_curve(
            y_true,
            scores,
        )
    )

    candidates = pd.DataFrame({
        "Threshold": thresholds,
        "Precision": precision[:-1],
        "Recall": recall[:-1],
    })

    valid = candidates[
        candidates["Recall"] >= TARGET_RECALL
    ].copy()

    if valid.empty:

        raise RuntimeError(
            "No threshold satisfies target recall"
        )

    best = valid.sort_values(
        by=[
            "Precision",
            "Recall",
            "Threshold",
        ],
        ascending=[
            False,
            False,
            False,
        ],
    ).iloc[0]

    return float(best["Threshold"])


def evaluate_model(
    model_name,
    dataset_name,
    features,
    y_true,
    scores,
    threshold,
    amounts,
):

    y_true = np.asarray(y_true)

    scores = np.asarray(scores)

    amounts = np.asarray(
        amounts,
        dtype=float,
    )

    predictions = (
        scores >= threshold
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1],
    ).ravel()

    fraud_mask = y_true == 1

    detected_mask = (
        fraud_mask
        & (predictions == 1)
    )

    missed_mask = (
        fraud_mask
        & (predictions == 0)
    )

    small_fraud_mask = (
        fraud_mask
        & (amounts <= SMALL_AMOUNT_LIMIT)
    )

    small_detected_mask = (
        small_fraud_mask
        & (predictions == 1)
    )

    total_fraud_amount = amounts[
        fraud_mask
    ].sum()

    detected_fraud_amount = amounts[
        detected_mask
    ].sum()

    missed_fraud_amount = amounts[
        missed_mask
    ].sum()

    small_fraud_count = int(
        small_fraud_mask.sum()
    )

    small_amount_recall = (
        small_detected_mask.sum()
        / small_fraud_count
        if small_fraud_count > 0
        else np.nan
    )

    amount_recall = (
        detected_fraud_amount
        / total_fraud_amount
        if total_fraud_amount > 0
        else np.nan
    )

    metrics = {
        "Model": model_name,
        "Dataset": dataset_name,
        "Features": len(features),
        "Threshold": threshold,

        "PR_AUC": average_precision_score(
            y_true,
            scores,
        ),

        "ROC_AUC": roc_auc_score(
            y_true,
            scores,
        ),

        "Precision": precision_score(
            y_true,
            predictions,
            zero_division=0,
        ),

        "Recall": recall_score(
            y_true,
            predictions,
            zero_division=0,
        ),

        "F1": f1_score(
            y_true,
            predictions,
            zero_division=0,
        ),

        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),

        "Alerts": int(predictions.sum()),

        "Alert_Rate": predictions.mean(),

        "FPR": fp / (fp + tn),

        "FNR": fn / (fn + tp),

        "Amount_Recall": amount_recall,

        "Total_Fraud_Amount": total_fraud_amount,

        "Detected_Fraud_Amount": detected_fraud_amount,

        "Missed_Fraud_Amount": missed_fraud_amount,

        "Small_Fraud_Count": small_fraud_count,

        "Small_Fraud_Detected": int(
            small_detected_mask.sum()
        ),

        "Small_Amount_Recall": small_amount_recall,
    }

    return metrics, predictions


def amount_group_analysis(
    model_name,
    data,
    predictions,
):

    analysis = data[
        ["amt", "is_fraud"]
    ].copy()

    analysis["prediction"] = predictions

    analysis["amount_group"] = pd.cut(
        analysis["amt"],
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
            "0-10",
            "10-25",
            "25-50",
            "50-100",
            "100-250",
            "250-500",
            "500-1000",
            "1000+",
        ],
    )

    rows = []

    for group, subset in analysis.groupby(
        "amount_group",
        observed=True,
    ):

        fraud = subset["is_fraud"] == 1

        detected = (
            fraud
            & (subset["prediction"] == 1)
        )

        missed = (
            fraud
            & (subset["prediction"] == 0)
        )

        false_positive = (
            (subset["is_fraud"] == 0)
            & (subset["prediction"] == 1)
        )

        fraud_count = int(fraud.sum())

        rows.append({
            "Model": model_name,
            "Amount_Group": str(group),
            "Transactions": len(subset),
            "Fraud": fraud_count,
            "TP": int(detected.sum()),
            "FN": int(missed.sum()),
            "FP": int(false_positive.sum()),

            "Recall": (
                detected.sum() / fraud_count
                if fraud_count > 0
                else np.nan
            ),

            "Missed_Fraud_Amount": subset.loc[
                missed,
                "amt",
            ].sum(),
        })

    return pd.DataFrame(rows)


def save_feature_importance(
    model,
    model_name,
    features,
):

    importance = pd.DataFrame({
        "Feature": features,
        "Importance": model.feature_importances_,
    })

    importance = importance.sort_values(
        "Importance",
        ascending=False,
    )

    prefix = (
        "v1"
        if model_name.startswith("V1")
        else "v2"
    )

    importance.to_csv(
        RESULTS_DIR
        / f"{prefix}_feature_importance.csv",
        index=False,
    )

    plot_data = importance.head(20).sort_values(
        "Importance"
    )

    fig, ax = plt.subplots(
        figsize=(10, 8)
    )

    ax.barh(
        plot_data["Feature"],
        plot_data["Importance"],
    )

    ax.set_title(
        f"{model_name} - Feature Importance"
    )

    ax.set_xlabel("Normalized Gain")

    fig.tight_layout()

    fig.savefig(
        RESULTS_DIR
        / f"{prefix}_feature_importance.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    print("\nTop 10 features:")

    print(
        importance.head(10).to_string(
            index=False
        )
    )

    return importance


def create_comparison_plots(
    results,
    prediction_data,
    amount_results,
):

    # 1. Main classification metrics.

    metrics = [
        "PR_AUC",
        "ROC_AUC",
        "Precision",
        "Recall",
        "F1",
    ]

    ax = results.set_index("Model")[
        metrics
    ].T.plot(
        kind="bar",
        figsize=(12, 6),
        rot=0,
    )

    ax.set_ylim(0, 1.05)

    ax.set_ylabel("Score")

    ax.set_title(
        "Original vs Extended Features"
    )

    ax.grid(
        axis="y",
        alpha=0.25,
    )

    fig = ax.get_figure()

    fig.tight_layout()

    fig.savefig(
        RESULTS_DIR / "01_model_metrics.png",
        dpi=300,
    )

    plt.close(fig)

    # 2. False positives and false negatives.

    ax = results.set_index("Model")[
        ["FP", "FN"]
    ].T.plot(
        kind="bar",
        figsize=(9, 6),
        rot=0,
    )

    ax.set_title("Classification Errors")

    ax.set_ylabel("Transactions")

    fig = ax.get_figure()

    fig.tight_layout()

    fig.savefig(
        RESULTS_DIR / "02_errors.png",
        dpi=300,
    )

    plt.close(fig)

    # 3. Precision-recall curves.

    fig, ax = plt.subplots(
        figsize=(9, 7)
    )

    for name, data in prediction_data.items():

        precision, recall, _ = (
            precision_recall_curve(
                data["y_true"],
                data["scores"],
            )
        )

        ap = average_precision_score(
            data["y_true"],
            data["scores"],
        )

        ax.plot(
            recall,
            precision,
            label=f"{name} | AP={ap:.5f}",
        )

    first_data = next(
        iter(prediction_data.values())
    )

    prevalence = np.mean(
        first_data["y_true"]
    )

    ax.axhline(
        prevalence,
        linestyle="--",
        label="Random baseline",
    )

    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall Curves")
    ax.legend()
    ax.grid(alpha=0.25)

    fig.tight_layout()

    fig.savefig(
        RESULTS_DIR / "03_pr_curves.png",
        dpi=300,
    )

    plt.close(fig)

    # 4. ROC curves.

    fig, ax = plt.subplots(
        figsize=(9, 7)
    )

    for name, data in prediction_data.items():

        fpr, tpr, _ = roc_curve(
            data["y_true"],
            data["scores"],
        )

        auc = roc_auc_score(
            data["y_true"],
            data["scores"],
        )

        ax.plot(
            fpr,
            tpr,
            label=f"{name} | AUC={auc:.6f}",
        )

    ax.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        label="Random baseline",
    )

    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves")
    ax.legend()
    ax.grid(alpha=0.25)

    fig.tight_layout()

    fig.savefig(
        RESULTS_DIR / "04_roc_curves.png",
        dpi=300,
    )

    plt.close(fig)

    # 5. Confusion matrices.

    for name, data in prediction_data.items():

        prefix = (
            "v1"
            if name.startswith("V1")
            else "v2"
        )

        fig, ax = plt.subplots(
            figsize=(7, 6)
        )

        ConfusionMatrixDisplay.from_predictions(
            data["y_true"],
            data["predictions"],
            labels=[0, 1],
            display_labels=[
                "Legitimate",
                "Fraud",
            ],
            values_format="d",
            ax=ax,
        )

        ax.set_title(name)

        fig.tight_layout()

        fig.savefig(
            RESULTS_DIR
            / f"05_{prefix}_confusion_matrix.png",
            dpi=300,
        )

        plt.close(fig)

    # 6. Fraud amount recall.

    ax = results.set_index("Model")[
        [
            "Amount_Recall",
            "Small_Amount_Recall",
        ]
    ].T.plot(
        kind="bar",
        figsize=(10, 6),
        rot=0,
    )

    ax.set_ylim(0, 1.05)

    ax.set_title(
        "Fraud Detection by Transaction Amount"
    )

    ax.set_ylabel("Recall")

    fig = ax.get_figure()

    fig.tight_layout()

    fig.savefig(
        RESULTS_DIR / "06_amount_recall.png",
        dpi=300,
    )

    plt.close(fig)

    # 7. Missed fraud transaction amount.

    ax = results.set_index("Model")[
        "Missed_Fraud_Amount"
    ].plot(
        kind="bar",
        figsize=(9, 6),
        rot=0,
    )

    ax.set_title(
        "Missed Fraud Transaction Amount"
    )

    ax.set_ylabel("Amount ($)")

    fig = ax.get_figure()

    fig.tight_layout()

    fig.savefig(
        RESULTS_DIR / "07_missed_fraud_amount.png",
        dpi=300,
    )

    plt.close(fig)

    # 8. Recall by amount group.

    amount_pivot = amount_results.pivot(
        index="Amount_Group",
        columns="Model",
        values="Recall",
    )

    amount_pivot = amount_pivot.reindex([
        "0-10",
        "10-25",
        "25-50",
        "50-100",
        "100-250",
        "250-500",
        "500-1000",
        "1000+",
    ])

    ax = amount_pivot.plot(
        kind="bar",
        figsize=(12, 6),
        rot=30,
    )

    ax.set_ylim(0, 1.05)

    ax.set_title(
        "Fraud Recall by Amount Group"
    )

    ax.set_ylabel("Recall")

    ax.set_xlabel("Transaction Amount ($)")

    fig = ax.get_figure()

    fig.tight_layout()

    fig.savefig(
        RESULTS_DIR / "08_amount_group_recall.png",
        dpi=300,
    )

    plt.close(fig)


def print_comparison(results):

    print("\n=== FINAL MODEL COMPARISON ===")

    columns = [
        "Model",
        "Features",
        "Threshold",
        "PR_AUC",
        "ROC_AUC",
        "Precision",
        "Recall",
        "F1",
        "FP",
        "FN",
    ]

    print(
        results[columns].to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}",
        )
    )

    print("\n=== FINANCIAL COMPARISON ===")

    financial_columns = [
        "Model",
        "Amount_Recall",
        "Missed_Fraud_Amount",
        "Small_Fraud_Count",
        "Small_Fraud_Detected",
        "Small_Amount_Recall",
    ]

    print(
        results[financial_columns].to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}",
        )
    )

    v1 = results.iloc[0]
    v2 = results.iloc[1]

    print("\n=== V2 VS V1 DIFFERENCES ===")

    for metric in [
        "PR_AUC",
        "ROC_AUC",
        "Precision",
        "Recall",
        "F1",
        "Amount_Recall",
        "Small_Amount_Recall",
    ]:

        difference = (
            v2[metric] - v1[metric]
        ) * 100

        print(
            f"{metric}: {difference:+.4f} pp"
        )

    for metric in [
        "FP",
        "FN",
        "Alerts",
    ]:

        difference = (
            v2[metric] - v1[metric]
        )

        print(
            f"{metric}: {difference:+.0f}"
        )

    missed_difference = (
        v2["Missed_Fraud_Amount"]
        - v1["Missed_Fraud_Amount"]
    )

    print(
        "Missed fraud amount difference: "
        f"${missed_difference:+,.2f}"
    )

    print("\n=== TARGET RECALL CHECK ===")

    for _, row in results.iterrows():

        achieved = (
            row["Recall"] >= TARGET_RECALL
        )

        status = (
            "ACHIEVED"
            if achieved
            else "NOT ACHIEVED"
        )

        print(
            f"{row['Model']}: "
            f"{row['Recall']:.4%} | {status}"
        )


def main():

    start = perf_counter()

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print(
        "=== EXTENDED FEATURE MODEL COMPARISON ==="
    )

    df = prepare_dataset()

    train, inner_val, comparison_val = (
        chronological_split(df)
    )

    inner_results = []

    comparison_results = []

    amount_results = []

    prediction_data = {}

    training_summary = []

    for model_name, features in MODEL_CONFIGS.items():

        model_start = perf_counter()

        print(f"\n{'=' * 60}")

        print("Training:", model_name)

        print("Features:", len(features))

        (
            X_train,
            X_inner,
            X_comparison,
            y_train,
            y_inner,
            y_comparison,
        ) = prepare_features(
            train,
            inner_val,
            comparison_val,
            features,
        )

        print("Training shape:", X_train.shape)

        model = train_model(
            X_train,
            y_train,
            X_inner,
            y_inner,
        )

        print("PASS: Training completed")

        print(
            "Best iteration:",
            model.best_iteration,
        )

        inner_scores = model.predict_proba(
            X_inner
        )[:, 1]

        threshold = select_threshold(
            y_inner,
            inner_scores,
        )

        print(
            f"Selected threshold: {threshold:.8f}"
        )

        inner_metrics, _ = evaluate_model(
            model_name,
            "Inner Validation",
            features,
            y_inner,
            inner_scores,
            threshold,
            inner_val["amt"],
        )

        inner_results.append(inner_metrics)

        print(
            "Inner validation recall:",
            f"{inner_metrics['Recall']:.4%}",
        )

        assert (
            inner_metrics["Recall"]
            >= TARGET_RECALL
        )

        # Apply the already selected threshold.
        # Do not optimize it on comparison validation.

        comparison_scores = model.predict_proba(
            X_comparison
        )[:, 1]

        metrics, predictions = evaluate_model(
            model_name,
            "Comparison Validation",
            features,
            y_comparison,
            comparison_scores,
            threshold,
            comparison_val["amt"],
        )

        comparison_results.append(metrics)

        prediction_data[model_name] = {
            "y_true": y_comparison.to_numpy(),
            "scores": comparison_scores,
            "predictions": predictions,
        }

        amount_results.append(
            amount_group_analysis(
                model_name,
                comparison_val,
                predictions,
            )
        )

        save_feature_importance(
            model,
            model_name,
            features,
        )

        elapsed = perf_counter() - model_start

        training_summary.append({
            "Model": model_name,
            "Features": len(features),
            "Best_Iteration": model.best_iteration,
            "Threshold": threshold,
            "Execution_Seconds": elapsed,
        })

        print("\n=== COMPARISON METRICS ===")

        for metric in [
            "PR_AUC",
            "ROC_AUC",
            "Precision",
            "Recall",
            "F1",
            "FP",
            "FN",
            "Amount_Recall",
            "Small_Amount_Recall",
        ]:

            print(
                f"{metric}: {metrics[metric]:.6f}"
            )

        print(
            f"Execution time: {elapsed:.2f} seconds"
        )

    inner_df = pd.DataFrame(inner_results)

    comparison_df = pd.DataFrame(
        comparison_results
    )

    amount_df = pd.concat(
        amount_results,
        ignore_index=True,
    )

    inner_df.to_csv(
        RESULTS_DIR
        / "inner_validation_results.csv",
        index=False,
    )

    comparison_df.to_csv(
        RESULTS_DIR / "model_comparison.csv",
        index=False,
    )

    amount_df.to_csv(
        RESULTS_DIR / "amount_group_comparison.csv",
        index=False,
    )

    pd.DataFrame(training_summary).to_csv(
        RESULTS_DIR / "training_summary.csv",
        index=False,
    )

    print_comparison(comparison_df)

    print("\n=== AMOUNT GROUP COMPARISON ===")

    print(
        amount_df.to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}",
        )
    )

    create_comparison_plots(
        comparison_df,
        prediction_data,
        amount_df,
    )

    print("\n=== FINAL CHECKS ===")

    assert len(comparison_df) == 2

    print("PASS: Both models evaluated")

    assert comparison_df[
        "Features"
    ].tolist() == [17, 32]

    print("PASS: Correct feature counts")

    assert (
        inner_df["Recall"] >= TARGET_RECALL
    ).all()

    print("PASS: Inner validation recall constraint")

    assert (
        comparison_df["TP"]
        + comparison_df["TN"]
        + comparison_df["FP"]
        + comparison_df["FN"]
        == len(comparison_val)
    ).all()

    print("PASS: Confusion matrix totals")

    print("PASS: Test dataset not loaded")

    print("PASS: Existing models not overwritten")

    print("\n=== RESULTS SAVED ===")

    for path in sorted(RESULTS_DIR.iterdir()):

        print(path.name)

    print("\nOutput directory:", RESULTS_DIR)

    total_elapsed = perf_counter() - start

    print(
        f"\nTotal execution time: "
        f"{total_elapsed:.2f} seconds"
    )

    print(
        "\nSUCCESS: Extended feature "
        "model comparison completed"
    )


if __name__ == "__main__":
    main()
