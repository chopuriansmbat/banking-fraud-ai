import pandas as pd

from xgboost import XGBClassifier

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

from src.preprocessing.prepare_model_data import (
    prepare_data,
    select_features
)


def compare_thresholds():

    train_df, val_df = prepare_data()

    X_train, X_val, y_train, y_val = select_features(
        train_df, val_df
    )

    model = XGBClassifier(enable_categorical=True)

    model.load_model("models/xgboost_fraud.json")

    print("\n=== MODEL LOADED ===")

    y_proba = model.predict_proba(X_val)[:, 1]

    thresholds = [
        0.05,
        0.10,
        0.20,
        0.30,
        0.40,
        0.50,
        0.60,
        0.70,
        0.80,
        0.90,
        0.95,
        0.99
    ]

    results = []

    for threshold in thresholds:

        y_pred = (y_proba >= threshold).astype(int)

        tn, fp, fn, tp = confusion_matrix(
            y_val, y_pred
        ).ravel()

        results.append({
            "Threshold": threshold,
            "Precision": precision_score(
                y_val, y_pred, zero_division=0
            ),
            "Recall": recall_score(
                y_val, y_pred, zero_division=0
            ),
            "F1": f1_score(
                y_val, y_pred, zero_division=0
            ),
            "FP": fp,
            "FN": fn,
            "TP": tp,
            "Alerts": fp + tp
        })

    results_df = pd.DataFrame(results)

    print("\n=== THRESHOLD COMPARISON ===")

    print(
        results_df.round(4).to_string(index=False)
    )

    best = results_df.loc[
        results_df["F1"].idxmax()
    ]

    print("\n=== BEST F1 AMONG TESTED THRESHOLDS ===")
    print(best.round(4))


if __name__ == "__main__":
    compare_thresholds()
