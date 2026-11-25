import json

from pathlib import Path

import numpy as np

from xgboost import XGBClassifier

from sklearn.metrics import (
    average_precision_score,
    roc_auc_score
)

from src.preprocessing.prepare_model_data import (
    prepare_data,
    select_features
)

from src.evaluation.select_best_model import (
    find_thresholds,
    evaluate_threshold,
    TARGET_RECALL
)


MODELS_DIR = Path("models")

MODELS_DIR.mkdir(
    parents=True,
    exist_ok=True
)


def save_final_model():

    # 1. Prepare data

    train_df, val_df = prepare_data()

    X_train, X_val, y_train, y_val = (
        select_features(train_df, val_df)
    )


    # 2. Train final model

    print("\n=== TRAINING FINAL MODEL ===")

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
        X_train,
        y_train,
        eval_set=[(X_val, y_val)],
        verbose=False
    )


    # 3. Generate validation predictions

    y_proba = model.predict_proba(
        X_val
    )[:, 1]


    # 4. Select decision threshold

    _, threshold = find_thresholds(
        y_val,
        y_proba
    )

    threshold = float(threshold)


    # 5. Evaluate final model

    metrics = evaluate_threshold(
        y_val,
        y_proba,
        threshold
    )

    metrics["PR-AUC"] = float(
        average_precision_score(
            y_val, y_proba
        )
    )

    metrics["ROC-AUC"] = float(
        roc_auc_score(
            y_val, y_proba
        )
    )

    print("\n=== FINAL MODEL RESULTS ===")

    for name, value in metrics.items():

        if isinstance(
            value, (int, np.integer)
        ):
            print(f"{name}: {value}")
        else:
            print(f"{name}: {value:.8f}")


    # 6. Save final model

    model_path = (
        MODELS_DIR / "final_xgboost.json"
    )

    model.save_model(
        str(model_path)
    )


    # 7. Save model configuration

    config = {
        "model_name": "XGBoost",

        "model_file": "final_xgboost.json",

        "scale_pos_weight": 1,

        "threshold": threshold,

        "target_recall": TARGET_RECALL,

        "best_iteration": int(
            model.best_iteration
        ),

        "features": X_train.columns.tolist(),

        "categorical_features": [
            "category",
            "gender"
        ],

        "category_levels": {
            col: X_train[col].cat.categories.tolist()
            for col in ["category", "gender"]
        },

        "validation_metrics": {
            key: (
                int(value)
                if isinstance(
                    value, (int, np.integer)
                )
                else float(value)
            )
            for key, value in metrics.items()
        }
    }

    config_path = (
        MODELS_DIR / "model_config.json"
    )

    with open(
        config_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            config,
            file,
            indent=4,
            ensure_ascii=False
        )


    # 8. Verify saved model

    loaded_model = XGBClassifier()

    loaded_model.load_model(
        str(model_path)
    )

    loaded_proba = loaded_model.predict_proba(
        X_val
    )[:, 1]

    assert np.allclose(
        y_proba,
        loaded_proba,
        rtol=0,
        atol=1e-7
    ), "Saved model predictions differ!"

    assert np.array_equal(
        y_proba >= threshold,
        loaded_proba >= threshold
    ), "Saved model decisions differ!"

    print("\n=== MODEL VERIFICATION ===")

    print("PASS: Saved model predictions match")
    print("PASS: Saved model decisions match")

    print("\n=== FILES SAVED ===")

    print(model_path.resolve())
    print(config_path.resolve())


if __name__ == "__main__":
    save_final_model()
