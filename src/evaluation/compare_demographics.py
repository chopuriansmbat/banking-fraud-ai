from pathlib import Path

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
)

from src.preprocessing.prepare_model_data import (
    prepare_data,
    select_features,
)

from src.explainability.shap_engine import ShapEngine


PROJECT_ROOT = Path(__file__).resolve().parents[2]

RESULTS_DIR = (
    PROJECT_ROOT / "results" / "demographics"
)

TARGET_RECALL = 0.95

EXPERIMENTS = {
    "Original": [],
    "No Gender": ["gender"],
    "No Age": ["age"],
    "No Demographics": ["age", "gender"],
}


def train_model(X_train, y_train, X_val, y_val):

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
        random_state=42,
        n_jobs=-1,
    )

    model.fit(
        X_train,
        y_train,
        eval_set=[(X_val, y_val)],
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

    candidates = candidates[
        candidates["Recall"] >= TARGET_RECALL
    ]

    if candidates.empty:

        raise ValueError(
            "No threshold satisfies target recall"
        )

    best = candidates.sort_values(
        ["Precision", "Recall", "Threshold"],
        ascending=False,
    ).iloc[0]

    return float(best["Threshold"])


def calculate_metrics(
    y_true,
    scores,
    predictions,
    amounts,
):

    y_true = np.asarray(y_true)
    scores = np.asarray(scores)
    predictions = np.asarray(predictions)
    amounts = np.asarray(amounts)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1],
    ).ravel()

    actual_fraud = y_true == 1

    detected_fraud = (
        (y_true == 1) &
        (predictions == 1)
    )

    missed_fraud = (
        (y_true == 1) &
        (predictions == 0)
    )

    total_amount = amounts[
        actual_fraud
    ].sum()

    detected_amount = amounts[
        detected_fraud
    ].sum()

    missed_amount = amounts[
        missed_fraud
    ].sum()

    small_fraud = (
        actual_fraud &
        (amounts <= 250)
    )

    small_detected = (
        small_fraud &
        (predictions == 1)
    )

    return {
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

        "TP": int(tp),
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),

        "FPR": fp / (fp + tn),
        "FNR": fn / (fn + tp),

        "Amount_Recall": (
            detected_amount / total_amount
        ),

        "Missed_Fraud_Amount": missed_amount,

        "Small_Amount_Recall": (
            small_detected.sum() /
            small_fraud.sum()
        ),
    }


def demographic_metrics(
    model_name,
    audit_data,
    y_true,
    predictions,
):

    df = audit_data.copy()

    df["Actual"] = np.asarray(y_true)
    df["Prediction"] = predictions

    df["Age_Group"] = pd.cut(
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

    rows = []

    for attribute in ["gender", "Age_Group"]:

        for group, subset in df.groupby(
            attribute,
            observed=True,
        ):

            tn, fp, fn, tp = confusion_matrix(
                subset["Actual"],
                subset["Prediction"],
                labels=[0, 1],
            ).ravel()

            recall = (
                tp / (tp + fn)
                if tp + fn > 0
                else np.nan
            )

            fpr = (
                fp / (fp + tn)
                if fp + tn > 0
                else np.nan
            )

            fnr = (
                fn / (fn + tp)
                if fn + tp > 0
                else np.nan
            )

            rows.append({
                "Model": model_name,
                "Attribute": attribute,
                "Group": str(group),
                "Transactions": len(subset),
                "Actual_Fraud": tp + fn,
                "TP": tp,
                "TN": tn,
                "FP": fp,
                "FN": fn,
                "Recall": recall,
                "FPR": fpr,
                "FNR": fnr,

                "Missed_Amount": subset.loc[
                    (subset["Actual"] == 1) &
                    (subset["Prediction"] == 0),
                    "amt",
                ].sum(),
            })

    return pd.DataFrame(rows)


def calculate_gaps(demographics):

    gender = demographics[
        demographics["Attribute"] == "gender"
    ]

    age = demographics[
        demographics["Attribute"] == "Age_Group"
    ]

    # Exclude small fraud groups only
    # from the aggregate age recall gap.
    # They remain in the detailed report.

    age_supported = age[
        age["Actual_Fraud"] >= 30
    ]

    return {
        "Gender_Recall_Gap_pp": (
            gender["Recall"].max() -
            gender["Recall"].min()
        ) * 100,

        "Gender_FPR_Gap_pp": (
            gender["FPR"].max() -
            gender["FPR"].min()
        ) * 100,

        "Age_Recall_Gap_pp": (
            age_supported["Recall"].max() -
            age_supported["Recall"].min()
        ) * 100,
    }


def create_plots(summary, demographics):

    metrics = [
        ("PR_AUC", "Average Precision", True),
        ("Precision", "Precision", True),
        ("Recall", "Recall", True),
        ("F1", "F1 Score", True),
        ("Amount_Recall", "Amount-weighted Recall", True),
        ("Small_Amount_Recall", "Recall for Amount <= $250", True),
        ("FP", "False Positives", False),
        ("FN", "False Negatives", False),
        ("Missed_Fraud_Amount", "Missed Fraud Amount ($)", False),
        ("Gender_Recall_Gap_pp", "Gender Recall Gap (pp)", False),
        ("Age_Recall_Gap_pp", "Age Recall Gap (pp)", False),
    ]

    for metric, title, percentage in metrics:

        fig, ax = plt.subplots(
            figsize=(10, 6)
        )

        values = summary[metric]

        if percentage:
            values = values * 100

        bars = ax.bar(
            summary["Model"],
            values,
            color=[
                "#64748B",
                "#3478B8",
                "#E29B39",
                "#16865B",
            ],
        )

        ax.bar_label(
            bars,
            fmt="%.3f",
            padding=4,
        )

        ax.set_title(title)
        ax.set_ylabel(
            "Percentage (%)"
            if percentage
            else title
        )

        ax.margins(y=0.15)

        plt.xticks(rotation=15)
        plt.tight_layout()

        fig.savefig(
            RESULTS_DIR / f"{metric}.png",
            dpi=300,
            bbox_inches="tight",
        )

        plt.close(fig)

    gender = demographics[
        demographics["Attribute"] == "gender"
    ]

    pivot = gender.pivot(
        index="Model",
        columns="Group",
        values="Recall",
    ).reindex(list(EXPERIMENTS))

    ax = (pivot * 100).plot(
        kind="bar",
        figsize=(10, 6),
        color=["#3478B8", "#16865B"],
    )

    ax.set_title("Recall by Gender and Model")
    ax.set_ylabel("Recall (%)")
    ax.set_ylim(0, 105)

    for container in ax.containers:

        ax.bar_label(
            container,
            fmt="%.2f",
            padding=3,
        )

    plt.xticks(rotation=15)
    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / "gender_recall.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()


def main():

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("=== DEMOGRAPHIC FEATURE ABLATION ===")

    engine = ShapEngine()

    train_df, val_df = prepare_data()

    X_train, X_val, y_train, y_val = (
        select_features(
            train_df,
            val_df,
        )
    )

    assert X_val.index.equals(y_val.index)

    audit_data = X_val[
        ["age", "gender", "amt"]
    ].copy()

    amounts = X_val["amt"].to_numpy()

    results = []
    demographic_results = []

    for name, removed_features in EXPERIMENTS.items():

        print("\n" + "=" * 60)
        print("MODEL:", name)
        print("Removed features:", removed_features)

        train_features = X_train.drop(
            columns=removed_features
        )

        val_features = X_val.drop(
            columns=removed_features
        )

        print(
            "Number of features:",
            train_features.shape[1],
        )

        if name == "Original":

            print("Loading existing final model...")

            model = engine.model

            scores = model.predict_proba(
                engine.prepare_features(val_features),
                iteration_range=engine.iteration_range,
            )[:, 1]

            threshold = engine.threshold

        else:

            print("Training candidate model...")

            model = train_model(
                train_features,
                y_train,
                val_features,
                y_val,
            )

            scores = model.predict_proba(
                val_features
            )[:, 1]

            threshold = select_threshold(
                y_val,
                scores,
            )

        predictions = (
            scores >= threshold
        ).astype(int)

        metrics = calculate_metrics(
            y_val,
            scores,
            predictions,
            amounts,
        )

        demographics = demographic_metrics(
            name,
            audit_data,
            y_val,
            predictions,
        )

        gaps = calculate_gaps(
            demographics
        )

        row = {
            "Model": name,
            "Features": train_features.shape[1],
            "Threshold": threshold,
            "Best_Iteration": model.best_iteration,
            **metrics,
            **gaps,
        }

        if name == "Original":

            for key in ["TP", "TN", "FP", "FN"]:

                expected = engine.config[
                    "validation_metrics"
                ][key]

                assert row[key] == expected

            print(
                "PASS: Original model metrics reproduced"
            )

        assert metrics["Recall"] >= TARGET_RECALL

        results.append(row)

        demographic_results.append(
            demographics
        )

        print("\n=== MODEL RESULTS ===")

        for key, value in row.items():

            if isinstance(value, (float, np.floating)):
                print(f"{key}: {value:.6f}")
            else:
                print(f"{key}: {value}")

    summary = pd.DataFrame(results)

    demographics = pd.concat(
        demographic_results,
        ignore_index=True,
    )

    summary.to_csv(
        RESULTS_DIR / "model_comparison.csv",
        index=False,
    )

    demographics.to_csv(
        RESULTS_DIR / "demographic_comparison.csv",
        index=False,
    )

    print("\n=== OVERALL MODEL COMPARISON ===")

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
        summary[columns]
        .round(6)
        .to_string(index=False)
    )

    print("\n=== FINANCIAL COMPARISON ===")

    print(
        summary[[
            "Model",
            "Amount_Recall",
            "Missed_Fraud_Amount",
            "Small_Amount_Recall",
        ]]
        .round(6)
        .to_string(index=False)
    )

    print("\n=== DEMOGRAPHIC GAP COMPARISON ===")

    print(
        summary[[
            "Model",
            "Gender_Recall_Gap_pp",
            "Gender_FPR_Gap_pp",
            "Age_Recall_Gap_pp",
        ]]
        .round(6)
        .to_string(index=False)
    )

    print("\n=== GENDER DETAILS ===")

    print(
        demographics[
            demographics["Attribute"] == "gender"
        ]
        .round(6)
        .to_string(index=False)
    )

    print("\n=== AGE GROUP DETAILS ===")

    print(
        demographics[
            demographics["Attribute"] == "Age_Group"
        ]
        .round(6)
        .to_string(index=False)
    )

    create_plots(
        summary,
        demographics,
    )

    print("\n=== FINAL VERIFICATION ===")

    assert len(summary) == 4

    assert (
        summary["Recall"] >= TARGET_RECALL
    ).all()

    print("PASS: All four models evaluated")
    print("PASS: Original metrics reproduced")
    print("PASS: All models satisfy target recall")

    print("\n=== SAVED FILES ===")

    for path in sorted(RESULTS_DIR.iterdir()):
        print(path.name)

    print("\nOutput directory:", RESULTS_DIR)

    print(
        "\nSUCCESS: Demographic ablation completed"
    )


if __name__ == "__main__":
    main()
