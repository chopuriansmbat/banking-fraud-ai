from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from xgboost import XGBClassifier

from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    precision_recall_curve,
    roc_curve,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay
)

from src.preprocessing.prepare_model_data import (
    prepare_data,
    select_features
)


RESULTS_DIR = Path("results/model_selection")

RESULTS_DIR.mkdir(
    parents=True,
    exist_ok=True
)

TARGET_RECALL = 0.95


def evaluate_threshold(y_true, y_proba, threshold):

    y_pred = (y_proba >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true, y_pred,
        labels=[0, 1]
    ).ravel()

    return {
        "Threshold": threshold,

        "Precision": precision_score(
            y_true, y_pred, zero_division=0
        ),

        "Recall": recall_score(
            y_true, y_pred, zero_division=0
        ),

        "F1": f1_score(
            y_true, y_pred, zero_division=0
        ),

        "TN": tn,
        "FP": fp,
        "FN": fn,
        "TP": tp,
        "Alerts": fp + tp
    }


def find_thresholds(y_true, y_proba):

    precision, recall, thresholds = (
        precision_recall_curve(
            y_true, y_proba
        )
    )

    precision = precision[:-1]
    recall = recall[:-1]

    denominator = precision + recall

    f1 = np.divide(
        2 * precision * recall,
        denominator,
        out=np.zeros_like(denominator),
        where=denominator > 0
    )

    best_f1_index = np.argmax(f1)

    best_f1_threshold = thresholds[
        best_f1_index
    ]

    valid_indices = np.where(
        recall >= TARGET_RECALL
    )[0]

    best_recall_index = max(
        valid_indices,
        key=lambda i: (
            precision[i],
            recall[i],
            thresholds[i]
        )
    )

    best_recall_threshold = thresholds[
        best_recall_index
    ]

    return (
        best_f1_threshold,
        best_recall_threshold
    )


def save_plot(filename):

    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / filename,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


def create_plots(y_val, predictions, recall_df):

    # 1. ROC Curves

    plt.figure(figsize=(10, 7))

    for name, proba in predictions.items():

        fpr, tpr, _ = roc_curve(
            y_val, proba
        )

        auc = roc_auc_score(
            y_val, proba
        )

        plt.plot(
            fpr,
            tpr,
            linewidth=2,
            label=f"{name} (AUC={auc:.6f})"
        )

    plt.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        label="Random classifier"
    )

    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve Comparison")
    plt.legend()
    plt.grid(alpha=0.2)

    save_plot("roc_curves.png")


    # 2. Precision-Recall Curves

    plt.figure(figsize=(10, 7))

    for name, proba in predictions.items():

        precision, recall, _ = (
            precision_recall_curve(
                y_val, proba
            )
        )

        ap = average_precision_score(
            y_val, proba
        )

        plt.plot(
            recall,
            precision,
            linewidth=2,
            label=f"{name} (AP={ap:.4f})"
        )

    plt.axhline(
        y=float(y_val.mean()),
        linestyle="--",
        label="Random baseline"
    )

    plt.axvline(
        x=TARGET_RECALL,
        linestyle=":",
        label="95% Recall target"
    )

    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curve Comparison")
    plt.legend()
    plt.grid(alpha=0.2)

    save_plot("pr_curves.png")


    # 3. F1 vs Threshold

    plt.figure(figsize=(10, 7))

    for name, proba in predictions.items():

        precision, recall, thresholds = (
            precision_recall_curve(
                y_val, proba
            )
        )

        precision = precision[:-1]
        recall = recall[:-1]

        denominator = precision + recall

        f1 = np.divide(
            2 * precision * recall,
            denominator,
            out=np.zeros_like(denominator),
            where=denominator > 0
        )

        plt.plot(
            thresholds,
            f1,
            linewidth=2,
            label=name
        )

        best_index = np.argmax(f1)

        plt.scatter(
            thresholds[best_index],
            f1[best_index],
            s=70
        )

    plt.xlabel("Decision Threshold")
    plt.ylabel("F1-score")
    plt.title("F1-score vs Decision Threshold")
    plt.legend()
    plt.grid(alpha=0.2)

    save_plot("f1_thresholds.png")


    # 4. False Positives at 95% Recall

    plt.figure(figsize=(10, 7))

    bars = plt.bar(
        recall_df["Model"],
        recall_df["FP"]
    )

    plt.bar_label(
        bars,
        padding=5
    )

    plt.xlabel("Model")
    plt.ylabel("False Positives")

    plt.title(
        "False Positives at Minimum 95% Recall"
    )

    plt.ylim(
        0,
        max(1, recall_df["FP"].max() * 1.2)
    )

    plt.grid(
        axis="y",
        alpha=0.2
    )

    save_plot("false_positives_comparison.png")


    # 5. Confusion Matrices

    fig, axes = plt.subplots(
        1, 3,
        figsize=(17, 5)
    )

    for ax, (_, row) in zip(
        axes,
        recall_df.iterrows()
    ):

        matrix = np.array([
            [row["TN"], row["FP"]],
            [row["FN"], row["TP"]]
        ], dtype=int)

        display = ConfusionMatrixDisplay(
            confusion_matrix=matrix,
            display_labels=[
                "Legitimate",
                "Fraud"
            ]
        )

        display.plot(
            ax=ax,
            colorbar=False,
            values_format="d",
            cmap="Blues"
        )

        ax.set_title(
            f"{row['Model']}\n"
            f"Threshold: {row['Threshold']:.6f}\n"
            f"Recall: {row['Recall']:.2%}"
        )

    fig.suptitle(
        "Confusion Matrices at Minimum 95% Recall",
        fontsize=15
    )

    save_plot("confusion_matrices.png")


def select_best_model():

    train_df, val_df = prepare_data()

    X_train, X_val, y_train, y_val = (
        select_features(train_df, val_df)
    )

    balanced_weight = (
        (y_train == 0).sum()
        /
        (y_train == 1).sum()
    )

    experiments = {
        "Weight 1": 1,
        "Weight 50": 50,
        "Weight 172.82": balanced_weight
    }

    best_f1_results = []
    target_recall_results = []

    predictions = {}

    for name, weight in experiments.items():

        print(f"\n=== TRAINING: {name} ===")

        model = XGBClassifier(
            n_estimators=500,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=weight,
            objective="binary:logistic",
            eval_metric="aucpr",
            tree_method="hist",
            enable_categorical=True,
            early_stopping_rounds=30,
            random_state=42,
            n_jobs=-1
        )

        model.fit(
            X_train,
            y_train,
            eval_set=[(X_val, y_val)],
            verbose=False
        )

        y_proba = model.predict_proba(
            X_val
        )[:, 1]

        predictions[name] = y_proba

        pr_auc = average_precision_score(
            y_val, y_proba
        )

        roc_auc = roc_auc_score(
            y_val, y_proba
        )

        best_f1_threshold, recall_threshold = (
            find_thresholds(
                y_val, y_proba
            )
        )

        common = {
            "Model": name,
            "Weight": weight,
            "PR-AUC": pr_auc,
            "ROC-AUC": roc_auc
        }

        best_f1_results.append({
            **common,
            **evaluate_threshold(
                y_val,
                y_proba,
                best_f1_threshold
            )
        })

        target_recall_results.append({
            **common,
            **evaluate_threshold(
                y_val,
                y_proba,
                recall_threshold
            )
        })

        print("Training completed.")
        print("PR-AUC:", round(pr_auc, 6))
        print("ROC-AUC:", round(roc_auc, 6))

    f1_df = pd.DataFrame(
        best_f1_results
    )

    recall_df = pd.DataFrame(
        target_recall_results
    )

    print("\n=== BEST F1 FOR EACH MODEL ===")

    print(
        f1_df.round(6).to_string(index=False)
    )

    print("\n=== MINIMUM 95% RECALL COMPARISON ===")

    print(
        recall_df.round(6).to_string(index=False)
    )

    best_f1_model = f1_df.loc[
        f1_df["F1"].idxmax()
    ]

    best_recall_model = recall_df.sort_values(
        by=["FP", "Recall"],
        ascending=[True, False]
    ).iloc[0]

    print("\n=== BEST MODEL BY F1 ===")
    print(best_f1_model.to_frame().T.round(6).to_string(index=False))

    print("\n=== FEWEST FP AT MINIMUM 95% RECALL ===")
    print(best_recall_model.to_frame().T.round(6).to_string(index=False))

    f1_df.to_csv(
        RESULTS_DIR / "best_f1_results.csv",
        index=False
    )

    recall_df.to_csv(
        RESULTS_DIR / "target_recall_results.csv",
        index=False
    )

    create_plots(
        y_val,
        predictions,
        recall_df
    )

    print("\n=== RESULTS SAVED ===")
    print(RESULTS_DIR.resolve())


if __name__ == "__main__":
    select_best_model()
