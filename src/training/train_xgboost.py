from xgboost import XGBClassifier
import pandas as pd
from pathlib import Path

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


def train_xgboost():

    # 1. Prepare data
    train_df, val_df = prepare_data()

    X_train, X_val, y_train, y_val = select_features(
        train_df, val_df
    )

    # 2. Calculate class imbalance
    negative_count = (y_train == 0).sum()
    positive_count = (y_train == 1).sum()

    scale_pos_weight = negative_count / positive_count

    print("\n=== XGBOOST CONFIGURATION ===")
    print("Scale pos weight:", round(scale_pos_weight, 2))

    # 3. Create XGBoost model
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

    # 4. Train model
    print("\n=== TRAINING XGBOOST ===")

    model.fit(
        X_train,
        y_train,
        eval_set=[(X_val, y_val)],
        verbose=False
    )

    print("Best iteration:", model.best_iteration)

    # 5. Predict probabilities
    y_proba = model.predict_proba(X_val)[:, 1]

    # 6. Apply initial threshold
    y_pred = (y_proba >= 0.5).astype(int)

    # 7. Evaluate
    print("\n=== XGBOOST RESULTS ===")

    print(
        "PR-AUC:",
        round(average_precision_score(y_val, y_proba), 4)
    )

    print(
        "ROC-AUC:",
        round(roc_auc_score(y_val, y_proba), 4)
    )

    print(
        "Precision:",
        round(precision_score(y_val, y_pred, zero_division=0), 4)
    )

    print(
        "Recall:",
        round(recall_score(y_val, y_pred, zero_division=0), 4)
    )

    print(
        "F1-score:",
        round(f1_score(y_val, y_pred, zero_division=0), 4)
    )

    # 8. Confusion matrix
    tn, fp, fn, tp = confusion_matrix(
        y_val,
        y_pred,
        labels=[0, 1]
    ).ravel()

    print("\n=== CONFUSION MATRIX ===")
    print("True Negatives:", tn)
    print("False Positives:", fp)
    print("False Negatives:", fn)
    print("True Positives:", tp)

    # 9. Investigation workload
    print("\n=== INVESTIGATION WORKLOAD ===")
    print("Predicted fraud count:", int(y_pred.sum()))
    print("Actual fraud count:", int(y_val.sum()))

    print(
        "Alert rate:",
        round(y_pred.mean() * 100, 4),
        "%"
    )

    print(
        "False alerts per 1000 transactions:",
        round(fp / len(y_val) * 1000, 2)
    )


    # 10. Feature Importance Analysis
    print("\n=== FEATURE IMPORTANCE ===")

    importance_df = pd.DataFrame({
        "feature": X_train.columns,
        "importance": model.feature_importances_
    })

    importance_df = importance_df.sort_values(
        by="importance",
        ascending=False
    ).reset_index(drop=True)

    print(importance_df.to_string(index=False))

    print("\nTop 5 most important features:")
    print(importance_df.head(5).to_string(index=False))


    # 11. Save trained XGBoost model
    model_dir = Path("models")
    model_dir.mkdir(parents=True, exist_ok=True)

    model_path = model_dir / "xgboost_fraud.json"

    model.save_model(str(model_path))

    print("\n=== MODEL SAVED ===")
    print("Path:", model_path)

    return model


if __name__ == "__main__":
    train_xgboost()
