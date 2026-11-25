import json
from pathlib import Path

import numpy as np
from xgboost import XGBClassifier

from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

from src.preprocessing.prepare_model_data import (
    prepare_data,
    select_features
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = PROJECT_ROOT / "models" / "final_xgboost.json"
CONFIG_PATH = PROJECT_ROOT / "models" / "model_config.json"


def main():

    print("\n=== LOADING FINAL MODEL ===")

    with open(CONFIG_PATH, "r", encoding="utf-8") as file:
        config = json.load(file)

    model = XGBClassifier()
    model.load_model(str(MODEL_PATH))

    threshold = config["threshold"]

    print("Model loaded successfully")
    print(f"Threshold: {threshold:.8f}")

    print("\n=== PREPARING VALIDATION DATA ===")

    train_df, val_df = prepare_data()

    X_train, X_val, y_train, y_val = select_features(
        train_df,
        val_df
    )

    expected_features = config["features"]

    if list(X_val.columns) != expected_features:
        raise ValueError("Feature order mismatch")

    print("PASS: Feature order matches")

    for column in config["categorical_features"]:
        expected = config["category_levels"][column]

        if list(X_val[column].cat.categories) != expected:
            raise ValueError(
                f"Category mismatch: {column}"
            )

    print("PASS: Category levels match")
    print(f"Validation transactions: {len(X_val)}")

    print("\n=== GENERATING PREDICTIONS ===")

    y_proba = model.predict_proba(X_val)[:, 1]

    y_pred = (y_proba >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_val,
        y_pred,
        labels=[0, 1]
    ).ravel()

    metrics = {
        "PR-AUC": average_precision_score(y_val, y_proba),
        "ROC-AUC": roc_auc_score(y_val, y_proba),
        "Precision": precision_score(y_val, y_pred),
        "Recall": recall_score(y_val, y_pred),
        "F1": f1_score(y_val, y_pred),
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "TP": tp,
        "Alerts": int(y_pred.sum())
    }

    expected_metrics = {
        "PR-AUC": 0.98499305,
        "ROC-AUC": 0.99978388,
        "Precision": 0.94944913,
        "Recall": 0.95253576,
        "F1": 0.95098994,
        "TN": 257719,
        "FP": 78,
        "FN": 73,
        "TP": 1465,
        "Alerts": 1543
    }

    print("\n=== MODEL VERIFICATION ===")

    passed = 0

    for name, actual in metrics.items():

        expected = expected_metrics[name]

        if name in ["TN", "FP", "FN", "TP", "Alerts"]:
            match = actual == expected
        else:
            match = np.isclose(
                actual,
                expected,
                rtol=0,
                atol=1e-7
            )

        status = "PASS" if match else "FAIL"

        if match:
            passed += 1

        print(
            f"{status}: {name:<10} | "
            f"Expected: {expected:.8f} | "
            f"Actual: {actual:.8f}"
        )

    print("\n=== FINAL RESULT ===")
    print(f"Passed checks: {passed}/{len(metrics)}")

    if passed == len(metrics):
        print("SUCCESS: All validation metrics match")
    else:
        raise RuntimeError(
            "Model verification failed"
        )


if __name__ == "__main__":
    main()
