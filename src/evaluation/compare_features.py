import pandas as pd

from xgboost import XGBClassifier
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score
)

from src.preprocessing.prepare_model_data import (
    prepare_data,
    select_features
)


def run_ablation():

    train_df, val_df = prepare_data()

    X_train, X_val, y_train, y_val = select_features(
        train_df, val_df
    )

    behavioral_features = [
        "previous_tx_count",
        "previous_avg_amt",
        "amount_ratio",
        "minutes_since_last_tx",
        "tx_count_last_1h",
        "tx_count_last_24h",
        "amount_sum_last_24h"
    ]

    amount_features = [
        "amt",
        "previous_avg_amt",
        "amount_ratio",
        "amount_sum_last_24h"
    ]

    experiments = {
        "Full Features": X_train.columns.tolist(),
        "No Behavioral": [
            col for col in X_train.columns
            if col not in behavioral_features
        ],
        "No Amount": [
            col for col in X_train.columns
            if col not in amount_features
        ]
    }

    negative_count = (y_train == 0).sum()
    positive_count = (y_train == 1).sum()
    scale_pos_weight = negative_count / positive_count

    results = []

    for name, features in experiments.items():

        print(f"\n=== TRAINING: {name} ===")
        print("Number of features:", len(features))

        X_tr = X_train[features]
        X_va = X_val[features]

        model = XGBClassifier(
            n_estimators=500,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=scale_pos_weight,
            objective="binary:logistic",
            eval_metric="aucpr",
            tree_method="hist",
            enable_categorical=True,
            early_stopping_rounds=30,
            random_state=42,
            n_jobs=-1
        )

        model.fit(
            X_tr,
            y_train,
            eval_set=[(X_va, y_val)],
            verbose=False
        )

        y_proba = model.predict_proba(X_va)[:, 1]
        y_pred = (y_proba >= 0.5).astype(int)

        results.append({
            "Model": name,
            "Features": len(features),
            "PR-AUC": average_precision_score(
                y_val, y_proba
            ),
            "ROC-AUC": roc_auc_score(
                y_val, y_proba
            ),
            "Precision": precision_score(
                y_val, y_pred,
                zero_division=0
            ),
            "Recall": recall_score(
                y_val, y_pred,
                zero_division=0
            ),
            "F1": f1_score(
                y_val, y_pred,
                zero_division=0
            )
        })

    results_df = pd.DataFrame(results)

    print("\n=== ABLATION RESULTS ===")
    print(
        results_df.round(4).to_string(index=False)
    )


if __name__ == "__main__":
    run_ablation()
