
import gc
import json
import hashlib
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from xgboost import XGBClassifier

from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
)

from src.evaluation.evaluate_test import (
    load_transactions,
    prepare_features,
)

from src.inference.predictor import FraudPredictor


ROOT = Path(__file__).resolve().parents[2]

MODELS_DIR = ROOT / "models"

RESULTS_DIR = ROOT / "results" / "statistical_analysis"

V1_MODEL = MODELS_DIR / "final_xgboost.json"
V1_CONFIG = MODELS_DIR / "model_config.json"

V2_MODEL = MODELS_DIR / "final_xgboost_v2.json"
V2_CONFIG = MODELS_DIR / "model_config_v2.json"

V2_VALIDATION = (
    ROOT / "results" / "final_model_v2"
    / "validation_predictions.csv"
)

V2_TEST = (
    ROOT / "results" / "test_evaluation"
    / "test_predictions.csv"
)

TIME_COLUMN = "trans_date_trans_time"


def file_hash(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(
            f, "sha256"
        ).hexdigest()


def load_config(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def predict_v1(model, config, data):

    X = data[config["features"]].copy()

    for col in config["categorical_features"]:

        levels = config["category_levels"][col]

        unknown = (
            X[col].notna()
            & ~X[col].isin(levels)
        )

        assert not unknown.any(), (
            f"Unknown category in {col}"
        )

        X[col] = pd.Categorical(
            X[col],
            categories=levels,
        )

    scores = model.predict_proba(
        X,
        iteration_range=(
            0,
            config["best_iteration"] + 1,
        ),
    )[:, 1]

    assert np.isfinite(scores).all()
    assert ((scores >= 0) & (scores <= 1)).all()

    return scores


def calculate_metrics(
    name,
    y,
    scores,
    predictions,
    amounts,
    small_limit,
):

    tn, fp, fn, tp = confusion_matrix(
        y,
        predictions,
        labels=[0, 1],
    ).ravel()

    fraud = y == 1

    small_fraud = fraud & (
        amounts <= small_limit
    )

    large_fraud = fraud & (
        amounts > small_limit
    )

    detected = fraud & (predictions == 1)
    missed = fraud & (predictions == 0)

    total_fraud_amount = amounts[fraud].sum()
    detected_amount = amounts[detected].sum()
    missed_amount = amounts[missed].sum()

    return {
        "Model": name,
        "Transactions": len(y),
        "Fraud": int(fraud.sum()),

        "PR_AUC": average_precision_score(
            y, scores
        ),

        "ROC_AUC": roc_auc_score(
            y, scores
        ),

        "Precision": precision_score(
            y, predictions, zero_division=0
        ),

        "Recall": recall_score(
            y, predictions, zero_division=0
        ),

        "F1": f1_score(
            y, predictions, zero_division=0
        ),

        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),

        "Alerts": int(predictions.sum()),

        "FPR": fp / (fp + tn),

        "Small_Fraud_Count": int(
            small_fraud.sum()
        ),

        "Small_Fraud_Detected": int(
            (small_fraud & detected).sum()
        ),

        "Small_Amount_Recall": (
            predictions[small_fraud].mean()
        ),

        "Large_Amount_Recall": (
            predictions[large_fraud].mean()
        ),

        "Amount_Recall": (
            detected_amount / total_fraud_amount
        ),

        "Total_Fraud_Amount": total_fraud_amount,

        "Detected_Fraud_Amount": detected_amount,

        "Missed_Fraud_Amount": missed_amount,
    }


def create_plots(comparison):

    table = comparison.set_index("Model")

    metrics = [
        "PR_AUC",
        "Precision",
        "Recall",
        "F1",
        "Small_Amount_Recall",
        "Amount_Recall",
    ]

    ax = table[metrics].T.plot(
        kind="bar",
        figsize=(14, 7),
        rot=20,
        color=["#64748b", "#2563eb", "#16a34a"],
    )

    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("Independent Test Model Comparison")
    ax.grid(axis="y", alpha=0.2)

    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / "01_model_comparison.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()

    ax = table[["FP", "FN"]].plot(
        kind="bar",
        figsize=(10, 6),
        rot=0,
        color=["#f59e0b", "#dc2626"],
    )

    ax.set_ylabel("Transactions")
    ax.set_title("False Positives and False Negatives")
    ax.grid(axis="y", alpha=0.2)

    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / "02_error_comparison.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()

    ax = table["Missed_Fraud_Amount"].plot(
        kind="bar",
        figsize=(10, 6),
        rot=0,
        color=["#64748b", "#2563eb", "#16a34a"],
    )

    ax.set_ylabel("Amount ($)")
    ax.set_title("Missed Fraud Amount")
    ax.grid(axis="y", alpha=0.2)

    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / "03_missed_fraud_amount.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()


def main():

    start = perf_counter()

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("=" * 65)
    print("INDEPENDENT TEST MODEL COMPARISON")
    print("=" * 65)

    protected_files = [
        V1_MODEL,
        V1_CONFIG,
        V2_MODEL,
        V2_CONFIG,
        V2_VALIDATION,
        V2_TEST,
    ]

    original_hashes = {
        path: file_hash(path)
        for path in protected_files
    }

    v1_config = load_config(V1_CONFIG)

    v1_model = XGBClassifier(
        enable_categorical=True
    )

    v1_model.load_model(str(V1_MODEL))

    assert (
        v1_model.get_booster().feature_names
        == v1_config["features"]
    )

    assert (
        v1_model.best_iteration
        == v1_config["best_iteration"]
    )

    v2 = FraudPredictor()

    assert len(v1_config["features"]) == 17
    assert len(v2.features) == 32

    print("[PASS] Saved models loaded")
    print("[PASS] Feature configurations verified")

    train = load_transactions("fraudTrain.csv")
    test = load_transactions("fraudTest.csv")

    assert len(train) == 1296675
    assert len(test) == 555719
    assert test["is_fraud"].sum() == 2145

    assert (
        train[TIME_COLUMN].max()
        < test[TIME_COLUMN].min()
    )

    assert not train["trans_num"].isin(
        test["trans_num"]
    ).any()

    print("[PASS] Dataset integrity")
    print("[PASS] Chronological separation")

    combined = prepare_features(train, test)

    # Reproduce V1 validation results.

    split = int(len(train) * 0.8)

    val_data = combined.iloc[
        split:len(train)
    ]

    y_val = train["is_fraud"].iloc[
        split:
    ].to_numpy()

    v1_val_scores = predict_v1(
        v1_model,
        v1_config,
        val_data,
    )

    v1_threshold = float(
        v1_config["threshold"]
    )

    v1_val_pred = (
        v1_val_scores >= v1_threshold
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_val,
        v1_val_pred,
        labels=[0, 1],
    ).ravel()

    expected = v1_config["validation_metrics"]

    assert (tn, fp, fn, tp) == (
        expected["TN"],
        expected["FP"],
        expected["FN"],
        expected["TP"],
    ), "V1 validation reproduction failed"

    assert np.isclose(
        average_precision_score(
            y_val, v1_val_scores
        ),
        expected["PR-AUC"],
        atol=1e-6,
        rtol=0,
    )

    print("[PASS] V1 validation reproduced")

    # Reproduce V2 validation predictions.

    reference_val = pd.read_csv(
        V2_VALIDATION,
        index_col="validation_index",
    ).sort_index()

    v2_val = v2.predict(
        combined.loc[reference_val.index]
    )

    assert v2_val.index.equals(
        reference_val.index
    )

    assert np.array_equal(
        train.loc[
            reference_val.index,
            "is_fraud",
        ].to_numpy(),
        reference_val["actual_label"].to_numpy(),
    )

    assert np.allclose(
        v2_val["fraud_score"],
        reference_val["fraud_score"],
        atol=1e-6,
        rtol=0,
    )

    assert np.array_equal(
        v2_val["prediction"],
        reference_val["prediction"],
    )

    print("[PASS] V2 validation reproduced")

    del val_data, v2_val, reference_val
    del v1_val_scores, v1_val_pred, y_val

    gc.collect()

    # Independent test inference.

    test_features = combined.iloc[
        len(train):
    ].copy().reset_index(drop=True)

    assert np.array_equal(
        test_features["trans_num"],
        test["trans_num"],
    )

    assert np.array_equal(
        test_features[TIME_COLUMN],
        test[TIME_COLUMN],
    )

    assert np.allclose(
        test_features["amt"],
        test["amt"],
        atol=1e-8,
        rtol=0,
    )

    del combined, train

    gc.collect()

    y = test["is_fraud"].to_numpy()
    amounts = test["amt"].to_numpy()

    v1_scores = predict_v1(
        v1_model,
        v1_config,
        test_features,
    )

    v1_predictions = (
        v1_scores >= v1_threshold
    ).astype(int)

    v2_output = v2.predict(test_features)

    v2_scores = v2_output[
        "fraud_score"
    ].to_numpy()

    v2_global_predictions = (
        v2_scores >= v2.global_threshold
    ).astype(int)

    v2_adaptive_predictions = v2_output[
        "prediction"
    ].to_numpy()

    # Verify previously saved V2 test predictions.

    reference_test = pd.read_csv(
        V2_TEST,
        index_col="test_index",
    ).sort_index()

    assert reference_test.index.equals(
        test.index
    )

    assert np.array_equal(
        reference_test["actual_label"],
        y,
    )

    assert np.allclose(
        reference_test["amount"],
        amounts,
        atol=1e-8,
        rtol=0,
    )

    assert np.array_equal(
        pd.to_datetime(
            reference_test["transaction_time"]
        ).to_numpy(),
        test[TIME_COLUMN].to_numpy(),
    )

    assert np.allclose(
        reference_test["fraud_score"],
        v2_scores,
        atol=1e-6,
        rtol=0,
    )

    assert np.array_equal(
        reference_test["prediction"],
        v2_adaptive_predictions,
    )

    print("[PASS] Original V2 test predictions reproduced")

    del test_features, reference_test

    gc.collect()

    comparison = pd.DataFrame([
        calculate_metrics(
            "V1 Global",
            y,
            v1_scores,
            v1_predictions,
            amounts,
            v2.small_amount_limit,
        ),

        calculate_metrics(
            "V2 Global",
            y,
            v2_scores,
            v2_global_predictions,
            amounts,
            v2.small_amount_limit,
        ),

        calculate_metrics(
            "V2 Adaptive",
            y,
            v2_scores,
            v2_adaptive_predictions,
            amounts,
            v2.small_amount_limit,
        ),
    ])

    # Anonymous card groups for cluster bootstrap.

    card_groups, _ = pd.factorize(
        test["cc_num"],
        sort=False,
    )

    predictions = pd.DataFrame({
        "test_index": test.index,
        "card_group": card_groups,
        "amount": amounts,
        "actual_label": y,

        "v1_score": v1_scores,
        "v1_prediction": v1_predictions,

        "v2_score": v2_scores,
        "v2_global_prediction": (
            v2_global_predictions
        ),
        "v2_adaptive_prediction": (
            v2_adaptive_predictions
        ),
    })

    assert len(predictions) == 555719

    assert predictions["test_index"].is_unique

    assert (
        predictions["card_group"] >= 0
    ).all()

    assert all(
        file_hash(path) == original_hash
        for path, original_hash
        in original_hashes.items()
    )

    print("[PASS] Original files unchanged")

    comparison.to_csv(
        RESULTS_DIR / "test_model_comparison.csv",
        index=False,
    )

    predictions.to_csv(
        RESULTS_DIR / "paired_test_predictions.csv",
        index=False,
    )

    create_plots(comparison)

    print("\n=== TEST COMPARISON ===")

    columns = [
        "Model",
        "PR_AUC",
        "ROC_AUC",
        "Precision",
        "Recall",
        "F1",
        "Small_Amount_Recall",
        "TP",
        "FP",
        "FN",
        "Missed_Fraud_Amount",
    ]

    print(
        comparison[columns].to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}",
        )
    )

    print("\n=== PAIRED DATASET ===")

    print(f"Transactions: {len(predictions):,}")

    print(
        "Unique card groups:",
        predictions["card_group"].nunique(),
    )

    print("\n=== SAVED FILES ===")

    for path in sorted(RESULTS_DIR.iterdir()):
        if path.is_file():
            print(path.name)

    print("\nModel retrained: NO")
    print("Thresholds changed: NO")
    print("Original files modified: NO")

    print(
        f"Execution time: "
        f"{perf_counter() - start:.2f} seconds"
    )

    print("\nModel comparison completed successfully.")


if __name__ == "__main__":
    main()
