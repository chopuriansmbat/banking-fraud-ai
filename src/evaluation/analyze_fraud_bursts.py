import numpy as np
import pandas as pd

from xgboost import XGBClassifier

from sklearn.metrics import (
    recall_score,
    average_precision_score
)

from src.preprocessing.prepare_model_data import (
    prepare_data,
    select_features
)


def analyze_fraud_bursts():

    # 1. Prepare validation data
    train_df, val_df = prepare_data()

    X_train, X_val, y_train, y_val = select_features(
        train_df, val_df
    )

    # 2. Load trained model
    model = XGBClassifier(
        enable_categorical=True
    )

    model.load_model("models/xgboost_fraud.json")

    print("\n=== MODEL LOADED ===")

    # 3. Predict validation transactions
    y_proba = model.predict_proba(X_val)[:, 1]
    y_pred = (y_proba >= 0.5).astype(int)

    # 4. Identify fraud transactions
    fraud_df = val_df[
        val_df["is_fraud"] == 1
    ].copy()

    fraud_df["prediction"] = y_pred[
        y_val.to_numpy() == 1
    ]

    fraud_df["fraud_probability"] = y_proba[
        y_val.to_numpy() == 1
    ]

    # 5. Identify first vs subsequent fraud
    # Include historical train fraud labels for analysis.
    # These labels are NOT used as model features.
    all_fraud = pd.concat(
        [
            train_df[
                train_df["is_fraud"] == 1
            ],
            fraud_df
        ],
        ignore_index=True
    )

    all_fraud = all_fraud.sort_values(
        "trans_date_trans_time",
        kind="stable"
    )

    all_fraud["fraud_order"] = (
        all_fraud.groupby("cc_num").cumcount() + 1
    )

    fraud_df = fraud_df.merge(
        all_fraud[
            ["trans_num", "fraud_order"]
        ],
        on="trans_num",
        how="left",
        validate="one_to_one"
    )

    # 6. Split first and subsequent fraud
    first_fraud = fraud_df[
        fraud_df["fraud_order"] == 1
    ]

    subsequent_fraud = fraud_df[
        fraud_df["fraud_order"] > 1
    ]

    # 7. Evaluate each group
    print("\n=== FRAUD BURST ANALYSIS ===")

    for name, subset in [
        ("First fraud", first_fraud),
        ("Subsequent fraud", subsequent_fraud)
    ]:

        if len(subset) == 0:
            print(name, ": No transactions")
            continue

        detected = int(subset["prediction"].sum())
        missed = len(subset) - detected

        recall = detected / len(subset)

        print(f"\n{name}")
        print("Transactions:", len(subset))
        print("Detected:", detected)
        print("Missed:", missed)
        print("Recall:", round(recall, 4))

    # 8. Overall fraud recall
    print("\n=== OVERALL FRAUD RECALL ===")

    print(
        "Recall:",
        round(
            recall_score(y_val, y_pred),
            4
        )
    )


if __name__ == "__main__":
    analyze_fraud_bursts()
