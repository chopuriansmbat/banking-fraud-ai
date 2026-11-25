import pandas as pd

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


def compare_weights():

    train_df, val_df = prepare_data()

    X_train, X_val, y_train, y_val = select_features(
        train_df, val_df
    )

    negative_count = (y_train == 0).sum()
    positive_count = (y_train == 1).sum()

    balanced_weight = negative_count / positive_count

    experiments = {
        "No Weighting": 1,
        "Moderate Weighting": 50,
        "Balanced Weighting": balanced_weight
    }

    results = []

    for name, weight in experiments.items():

        print(f"\n=== TRAINING: {name} ===")
        print("Scale pos weight:", round(weight, 2))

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

        y_proba = model.predict_proba(X_val)[:, 1]

        y_pred = (y_proba >= 0.5).astype(int)

        tn, fp, fn, tp = confusion_matrix(
            y_val, y_pred
        ).ravel()

        results.append({
            "Model": name,
            "Weight": weight,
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
            ),
            "FP": fp,
            "FN": fn,
            "TP": tp
        })

        print("Best iteration:", model.best_iteration)
        print("Training completed.")

    results_df = pd.DataFrame(results)

    print("\n=== CLASS WEIGHT COMPARISON ===")

    print(
        results_df.round(4).to_string(index=False)
    )


if __name__ == "__main__":
    compare_weights()
