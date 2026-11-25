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


def compare_single_features():

    train_df, val_df = prepare_data()

    X_train, X_val, y_train, y_val = select_features(
        train_df, val_df
    )

    results = []

    features = X_train.columns.tolist()

    for index, feature in enumerate(features, start=1):

        print(
            f"\n=== FEATURE {index}/{len(features)}: "
            f"{feature} ==="
        )

        X_train_single = X_train[[feature]]
        X_val_single = X_val[[feature]]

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
            n_jobs=-1
        )

        model.fit(
            X_train_single,
            y_train,
            eval_set=[(X_val_single, y_val)],
            verbose=False
        )

        y_proba = model.predict_proba(
            X_val_single
        )[:, 1]

        y_pred = (y_proba >= 0.5).astype(int)

        results.append({
            "Feature": feature,

            "PR-AUC": average_precision_score(
                y_val, y_proba
            ),

            "ROC-AUC": roc_auc_score(
                y_val, y_proba
            ),

            "Precision": precision_score(
                y_val, y_pred, zero_division=0
            ),

            "Recall": recall_score(
                y_val, y_pred, zero_division=0
            ),

            "F1": f1_score(
                y_val, y_pred, zero_division=0
            )
        })

        print(
            "ROC-AUC:",
            round(results[-1]["ROC-AUC"], 4)
        )

        print(
            "PR-AUC:",
            round(results[-1]["PR-AUC"], 4)
        )

    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        by="ROC-AUC",
        ascending=False
    )

    print("\n=== SINGLE FEATURE ANALYSIS ===")

    print(
        results_df.round(4).to_string(index=False)
    )


if __name__ == "__main__":
    compare_single_features()
