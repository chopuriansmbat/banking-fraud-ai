import gc
import hashlib
from pathlib import Path
from time import perf_counter

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.metrics import (
    confusion_matrix,
    ConfusionMatrixDisplay,
    precision_recall_curve,
    average_precision_score,
    roc_curve,
    roc_auc_score,
)

from src.inference.predictor import FraudPredictor

from src.preprocessing.feature_engineering import (
    create_basic_features,
    create_behavioral_features,
)

from src.preprocessing.advanced_features import (
    create_advanced_features,
    validate_advanced_features,
)

from src.evaluation.compare_advanced_features import (
    EXTENDED_FEATURES,
    amount_group_analysis,
)

from src.evaluation.compare_sample_weights import (
    evaluate_strategy,
)


ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "data"

RESULTS_DIR = ROOT / "results" / "test_evaluation"

MODEL_PATH = ROOT / "models" / "final_xgboost_v2.json"

CONFIG_PATH = ROOT / "models" / "model_config_v2.json"

VALIDATION_PATH = (
    ROOT
    / "results"
    / "final_model_v2"
    / "validation_predictions.csv"
)

TIME_COLUMN = "trans_date_trans_time"

EXPECTED_TRAIN_ROWS = 1296675
EXPECTED_TEST_ROWS = 555719
EXPECTED_TEST_FRAUD = 2145

RAW_COLUMNS = [
    TIME_COLUMN,
    "cc_num",
    "merchant",
    "category",
    "amt",
    "gender",
    "lat",
    "long",
    "city_pop",
    "dob",
    "trans_num",
    "merch_lat",
    "merch_long",
    "is_fraud",
]


def file_hash(path):

    with open(path, "rb") as file:
        return hashlib.file_digest(
            file,
            "sha256",
        ).hexdigest()


def load_transactions(filename):

    df = pd.read_csv(
        DATA_DIR / filename,
        usecols=RAW_COLUMNS,
        dtype={
            "cc_num": "string",
            "trans_num": "string",
        },
    )

    df[TIME_COLUMN] = pd.to_datetime(
        df[TIME_COLUMN],
        errors="raise",
    )

    df["dob"] = pd.to_datetime(
        df["dob"],
        errors="raise",
    )

    assert df["trans_num"].is_unique
    assert not df.isna().any().any()
    assert df["is_fraud"].isin([0, 1]).all()
    assert np.isfinite(df["amt"]).all()
    assert (df["amt"] >= 0).all()

    assert df["lat"].between(-90, 90).all()
    assert df["long"].between(-180, 180).all()
    assert df["merch_lat"].between(-90, 90).all()
    assert df["merch_long"].between(-180, 180).all()

    return df.sort_values(
        TIME_COLUMN,
        kind="stable",
    ).reset_index(drop=True)


def prepare_features(train, test):

    print("\n=== FEATURE ENGINEERING ===")

    combined = pd.concat(
        [
            train.drop(columns=["is_fraud"]),
            test.drop(columns=["is_fraud"]),
        ],
        ignore_index=True,
    )

    assert combined[TIME_COLUMN].is_monotonic_increasing
    assert combined["trans_num"].is_unique

    original_ids = combined["trans_num"].copy()

    print(
        f"Combined transactions: {len(combined):,}"
    )

    print("\nCreating basic features...")

    combined = create_basic_features(combined)

    gc.collect()

    print("\nCreating behavioral features...")

    combined = create_behavioral_features(combined)

    gc.collect()

    print("\nCreating advanced features...")

    combined = create_advanced_features(combined)

    gc.collect()

    assert "is_fraud" not in combined.columns

    assert len(combined) == len(train) + len(test)

    assert np.array_equal(
        combined["trans_num"].to_numpy(),
        original_ids.to_numpy(),
    )

    validate_advanced_features(combined)

    print("[PASS] Transaction order preserved")
    print("[PASS] Fraud labels excluded from features")
    print("[PASS] Feature engineering completed")

    return combined


def calculate_metrics(
    data,
    scores,
    predictor,
    dataset_name,
):

    metrics = evaluate_strategy(
        1,
        "Adaptive",
        data,
        scores,
        predictor.global_threshold,
        predictor.small_threshold,
    )

    metrics["Dataset"] = dataset_name

    metrics["Transactions"] = len(data)

    metrics["Fraud"] = int(
        data["is_fraud"].sum()
    )

    metrics["Fraud_Rate"] = (
        data["is_fraud"].mean()
    )

    metrics["Alert_Rate"] = (
        metrics["Alerts"] / len(data)
    )

    metrics["FNR"] = (
        metrics["FN"] / metrics["Fraud"]
    )

    metrics["Total_Fraud_Amount"] = (
        data.loc[
            data["is_fraud"] == 1,
            "amt",
        ].sum()
    )

    thresholds = predictor.get_thresholds(
        data["amt"].to_numpy()
    )

    metrics["Detected_Fraud_Amount"] = (
        data.loc[
            (data["is_fraud"] == 1)
            & (scores >= thresholds),
            "amt",
        ].sum()
    )

    return metrics


def save_figure(fig, filename):

    fig.tight_layout()

    fig.savefig(
        RESULTS_DIR / filename,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    print(f"[PASS] Saved {filename}")


def create_plots(
    comparison,
    validation,
    test_predictions,
    amount_results,
):

    colors = ["#64748b", "#2563eb"]

    metrics = [
        "PR_AUC",
        "ROC_AUC",
        "Precision",
        "Recall",
        "F1",
        "Small_Amount_Recall",
        "Amount_Recall",
    ]

    ax = comparison.set_index("Dataset")[
        metrics
    ].T.plot(
        kind="bar",
        figsize=(13, 7),
        rot=25,
        color=colors,
    )

    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("Validation vs Independent Test")
    ax.grid(axis="y", alpha=0.2)

    save_figure(
        ax.get_figure(),
        "01_validation_vs_test.png",
    )

    fig, ax = plt.subplots(figsize=(8, 7))

    ConfusionMatrixDisplay.from_predictions(
        test_predictions["actual_label"],
        test_predictions["prediction"],
        labels=[0, 1],
        display_labels=["Legitimate", "Fraud"],
        values_format=",d",
        cmap="Blues",
        ax=ax,
    )

    ax.set_title("Independent Test Confusion Matrix")

    save_figure(
        fig,
        "02_confusion_matrix.png",
    )

    datasets = {
        "Validation": validation,
        "Test": test_predictions,
    }

    fig, ax = plt.subplots(figsize=(9, 7))

    for name, data in datasets.items():

        precision, recall, _ = (
            precision_recall_curve(
                data["actual_label"],
                data["fraud_score"],
            )
        )

        ap = average_precision_score(
            data["actual_label"],
            data["fraud_score"],
        )

        ax.plot(
            recall,
            precision,
            label=f"{name} | AP={ap:.5f}",
        )

    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall Curves")
    ax.legend()
    ax.grid(alpha=0.2)

    save_figure(
        fig,
        "03_precision_recall_curve.png",
    )

    fig, ax = plt.subplots(figsize=(9, 7))

    for name, data in datasets.items():

        fpr, tpr, _ = roc_curve(
            data["actual_label"],
            data["fraud_score"],
        )

        auc = roc_auc_score(
            data["actual_label"],
            data["fraud_score"],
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
        color="gray",
    )

    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves")
    ax.legend()
    ax.grid(alpha=0.2)

    save_figure(
        fig,
        "04_roc_curve.png",
    )

    amount_metrics = [
        "Tiny_Amount_Recall",
        "Small_Amount_Recall",
        "Large_Amount_Recall",
        "Amount_Recall",
    ]

    ax = comparison.set_index("Dataset")[
        amount_metrics
    ].T.plot(
        kind="bar",
        figsize=(11, 6),
        rot=20,
        color=colors,
    )

    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Recall")
    ax.set_title("Fraud Detection by Amount")
    ax.grid(axis="y", alpha=0.2)

    save_figure(
        ax.get_figure(),
        "05_amount_recall.png",
    )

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

    ax = amount_pivot[
        ["Validation", "Test"]
    ].plot(
        kind="bar",
        figsize=(12, 6),
        rot=25,
        color=colors,
    )

    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Recall")
    ax.set_xlabel("Transaction Amount ($)")
    ax.set_title("Recall by Amount Group")
    ax.grid(axis="y", alpha=0.2)

    save_figure(
        ax.get_figure(),
        "06_amount_group_recall.png",
    )

    ax = comparison.set_index("Dataset")[
        [
            "Detected_Fraud_Amount",
            "Missed_Fraud_Amount",
        ]
    ].plot(
        kind="bar",
        stacked=True,
        figsize=(9, 6),
        rot=0,
        color=["#2563eb", "#dc2626"],
    )

    ax.set_ylabel("Fraud transaction amount ($)")
    ax.set_title("Detected and Missed Fraud Amount")

    save_figure(
        ax.get_figure(),
        "07_fraud_amount.png",
    )


def main():

    start_time = perf_counter()

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("=" * 65)
    print("INDEPENDENT TEST EVALUATION")
    print("=" * 65)

    original_hashes = {
        path: file_hash(path)
        for path in [MODEL_PATH, CONFIG_PATH]
    }

    predictor = FraudPredictor()

    assert predictor.features == EXTENDED_FEATURES
    assert len(predictor.features) == 32
    assert predictor.small_amount_limit == 250

    print("Model:", predictor.config["model_name"])
    print("Features:", len(predictor.features))
    print("Best iteration:", predictor.best_iteration)
    print("Global threshold:", predictor.global_threshold)
    print("Small threshold:", predictor.small_threshold)
    print("Small amount limit:", predictor.small_amount_limit)

    print("\nLoading historical transactions...")

    train = load_transactions("fraudTrain.csv")

    print("Loading independent test transactions...")

    test = load_transactions("fraudTest.csv")

    assert len(train) == EXPECTED_TRAIN_ROWS
    assert len(test) == EXPECTED_TEST_ROWS

    assert test["is_fraud"].sum() == EXPECTED_TEST_FRAUD

    assert (
        train[TIME_COLUMN].max()
        < test[TIME_COLUMN].min()
    )

    assert not train["trans_num"].isin(
        test["trans_num"]
    ).any()

    print("\n=== DATASET SUMMARY ===")

    print(f"Historical transactions: {len(train):,}")
    print(f"Test transactions: {len(test):,}")
    print(f"Test fraud: {test['is_fraud'].sum():,}")
    print(f"Test fraud rate: {test['is_fraud'].mean():.4%}")

    print("Train end:", train[TIME_COLUMN].max())
    print("Test start:", test[TIME_COLUMN].min())
    print("Test end:", test[TIME_COLUMN].max())

    print("[PASS] Dataset quality")
    print("[PASS] Chronological separation")
    print("[PASS] No transaction overlap")

    validation = pd.read_csv(
        VALIDATION_PATH,
        index_col="validation_index",
    ).sort_index()

    assert len(validation) == 259335
    assert validation.index.is_unique

    assert np.array_equal(
        train.loc[
            validation.index,
            "is_fraud",
        ].to_numpy(),
        validation["actual_label"].to_numpy(),
    )

    assert np.allclose(
        train.loc[
            validation.index,
            "amt",
        ].to_numpy(),
        validation["amount"].to_numpy(),
        atol=1e-8,
        rtol=0,
    )

    print("[PASS] Validation reference alignment")

    feature_start = perf_counter()

    combined = prepare_features(train, test)

    feature_seconds = perf_counter() - feature_start

    print("\n=== VALIDATION REPRODUCTION ===")

    validation_features = combined.loc[
        validation.index,
        predictor.features,
    ].copy()

    reproduced = predictor.predict(
        validation_features
    )

    max_error = np.max(
        np.abs(
            reproduced["fraud_score"].to_numpy()
            - validation["fraud_score"].to_numpy()
        )
    )

    print(
        f"Maximum validation score difference: "
        f"{max_error:.10f}"
    )

    assert reproduced.index.equals(validation.index)

    assert np.allclose(
        reproduced["fraud_score"],
        validation["fraud_score"],
        atol=1e-6,
        rtol=0,
    )

    assert np.array_equal(
        reproduced["prediction"],
        validation["prediction"],
    )

    assert np.allclose(
        reproduced["threshold"],
        validation["threshold"],
        atol=1e-12,
        rtol=0,
    )

    print("[PASS] Validation scores reproduced")
    print("[PASS] Validation decisions reproduced")
    print("[PASS] Validation thresholds reproduced")

    del validation_features, reproduced

    gc.collect()

    print("\n=== INDEPENDENT TEST INFERENCE ===")

    test_features = combined.iloc[
        len(train):
    ].copy()

    assert len(test_features) == len(test)

    assert np.array_equal(
        test_features["trans_num"].to_numpy(),
        test["trans_num"].to_numpy(),
    )

    assert np.array_equal(
        test_features[TIME_COLUMN].to_numpy(),
        test[TIME_COLUMN].to_numpy(),
    )

    assert np.allclose(
        test_features["amt"],
        test["amt"],
        atol=1e-8,
        rtol=0,
    )

    test_features = test_features.reset_index(drop=True)

    del combined, train

    gc.collect()

    assert test_features.index.equals(test.index)

    print(
        "Test feature shape:",
        test_features[predictor.features].shape,
    )

    inference_start = perf_counter()

    test_predictions = predictor.predict(
        test_features
    )

    inference_seconds = perf_counter() - inference_start

    test_predictions["transaction_time"] = (
        test_features[TIME_COLUMN].to_numpy()
    )

    del test_features

    gc.collect()

    test_predictions["actual_label"] = (
        test["is_fraud"].to_numpy()
    )

    y_true = test_predictions["actual_label"].to_numpy()

    y_pred = test_predictions["prediction"].to_numpy()

    scores = test_predictions["fraud_score"].to_numpy()

    thresholds = test_predictions["threshold"].to_numpy()

    test_predictions["result"] = np.select(
        [
            (y_true == 1) & (y_pred == 1),
            (y_true == 0) & (y_pred == 0),
            (y_true == 0) & (y_pred == 1),
            (y_true == 1) & (y_pred == 0),
        ],
        ["TP", "TN", "FP", "FN"],
        default="Unknown",
    )

    validation_data = pd.DataFrame({
        "amt": validation["amount"].to_numpy(),
        "is_fraud": validation["actual_label"].to_numpy(),
    })

    validation_metrics = calculate_metrics(
        validation_data,
        validation["fraud_score"].to_numpy(),
        predictor,
        "Validation",
    )

    test_metrics = calculate_metrics(
        test,
        scores,
        predictor,
        "Test",
    )

    comparison = pd.DataFrame([
        validation_metrics,
        test_metrics,
    ])

    amount_results = pd.concat(
        [
            amount_group_analysis(
                "Validation",
                validation_data,
                validation["prediction"].to_numpy(),
            ),
            amount_group_analysis(
                "Test",
                test,
                y_pred,
            ),
        ],
        ignore_index=True,
    )

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1],
    ).ravel()

    checks = {

        "All test transactions predicted": (
            len(test_predictions) == EXPECTED_TEST_ROWS
        ),

        "Unique test indices": (
            test_predictions.index.is_unique
        ),

        "Test index alignment": (
            test_predictions.index.equals(test.index)
        ),

        "Finite scores": (
            np.isfinite(scores).all()
        ),

        "Valid score range": (
            ((scores >= 0) & (scores <= 1)).all()
        ),

        "Correct adaptive thresholds": (
            np.array_equal(
                thresholds,
                predictor.get_thresholds(
                    test["amt"].to_numpy()
                ),
            )
        ),

        "Prediction consistency": (
            np.array_equal(
                y_pred,
                (scores >= thresholds).astype(int),
            )
        ),

        "Confusion matrix totals": (
            tn + fp + fn + tp == EXPECTED_TEST_ROWS
        ),

        "Fraud count consistency": (
            tp + fn == EXPECTED_TEST_FRAUD
        ),

        "Metric consistency": (
            test_metrics["TP"] == tp
            and test_metrics["TN"] == tn
            and test_metrics["FP"] == fp
            and test_metrics["FN"] == fn
        ),

        "Validation metrics reproduced": (
            validation_metrics["TP"] == 1484
            and validation_metrics["TN"] == 257636
            and validation_metrics["FP"] == 161
            and validation_metrics["FN"] == 54
        ),

        "Fraud amount consistency": (
            np.isclose(
                test_metrics["Detected_Fraud_Amount"]
                + test_metrics["Missed_Fraud_Amount"],
                test_metrics["Total_Fraud_Amount"],
                atol=1e-6,
                rtol=0,
            )
        ),

        "Model and config unchanged": all(
            file_hash(path) == original_hash
            for path, original_hash
            in original_hashes.items()
        ),
    }

    print("\n=== FINAL VERIFICATION ===")

    for name, passed in checks.items():

        print(
            f"[{'PASS' if passed else 'FAIL'}] {name}"
        )

    assert all(checks.values()), (
        "Independent evaluation verification failed"
    )

    test_predictions.to_csv(
        RESULTS_DIR / "test_predictions.csv",
        index_label="test_index",
    )

    pd.DataFrame([test_metrics]).to_csv(
        RESULTS_DIR / "test_metrics.csv",
        index=False,
    )

    comparison.to_csv(
        RESULTS_DIR / "validation_vs_test.csv",
        index=False,
    )

    amount_results.to_csv(
        RESULTS_DIR / "amount_group_results.csv",
        index=False,
    )

    test_predictions.loc[
        test_predictions["result"].isin(["FP", "FN"])
    ].to_csv(
        RESULTS_DIR / "test_errors.csv",
        index_label="test_index",
    )

    pd.DataFrame([
        {
            "Check": name,
            "Passed": bool(passed),
        }
        for name, passed in checks.items()
    ]).to_csv(
        RESULTS_DIR / "verification.csv",
        index=False,
    )

    create_plots(
        comparison,
        validation,
        test_predictions,
        amount_results,
    )

    metric_names = [
        "Transactions",
        "Fraud",
        "Fraud_Rate",
        "PR_AUC",
        "ROC_AUC",
        "Precision",
        "Recall",
        "F1",
        "FPR",
        "FNR",
        "TP",
        "TN",
        "FP",
        "FN",
        "Alerts",
        "Alert_Rate",
        "Tiny_Amount_Recall",
        "Small_Amount_Recall",
        "Large_Amount_Recall",
        "Amount_Recall",
        "Total_Fraud_Amount",
        "Detected_Fraud_Amount",
        "Missed_Fraud_Amount",
    ]

    metric_table = comparison.set_index(
        "Dataset"
    )[metric_names].T

    metric_table["Difference"] = (
        metric_table["Test"]
        - metric_table["Validation"]
    )

    metric_table.to_csv(
        RESULTS_DIR / "metric_differences.csv"
    )

    print("\n=== VALIDATION VS INDEPENDENT TEST ===")

    print(
        metric_table.to_string(
            float_format=lambda x: f"{x:.8f}"
        )
    )

    print("\n=== TEST AMOUNT GROUP RESULTS ===")

    print(
        amount_results.loc[
            amount_results["Model"] == "Test"
        ].to_string(index=False)
    )

    print("\n=== TARGET VERIFICATION ===")

    targets = {
        "Precision": 0.93,
        "Recall": 0.97,
        "Small_Amount_Recall": 0.90,
    }

    for metric, target in targets.items():

        value = test_metrics[metric]

        status = (
            "ACHIEVED"
            if value >= target
            else "NOT ACHIEVED"
        )

        print(
            f"{metric}: {value:.4%} | "
            f"Target: {target:.2%} | {status}"
        )

    print("\n=== PERFORMANCE SUMMARY ===")

    print(
        f"Feature engineering time: "
        f"{feature_seconds:.2f} s"
    )

    print(
        f"Test inference time: "
        f"{inference_seconds:.3f} s"
    )

    print(
        f"Test inference throughput: "
        f"{len(test_predictions) / inference_seconds:,.2f} "
        "transactions/s"
    )

    print("\n=== SAVED FILES ===")

    for path in sorted(RESULTS_DIR.iterdir()):

        if path.is_file():
            print(path.name)

    print(
        f"\nPassed checks: "
        f"{sum(checks.values())}/{len(checks)}"
    )

    print(
        f"Total execution time: "
        f"{perf_counter() - start_time:.2f} s"
    )

    print("Model retrained: NO")
    print("Thresholds optimized on test: NO")
    print("Independent test dataset: EVALUATED")

    print(
        "\nIndependent test evaluation "
        "completed successfully."
    )


if __name__ == "__main__":

    main()