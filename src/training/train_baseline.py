import numpy as np

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import (
    StandardScaler,
    OneHotEncoder
)
from sklearn.linear_model import LogisticRegression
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


def train_baseline():

    # 1. Prepare train and validation data
    train_df, val_df = prepare_data()

    X_train, X_val, y_train, y_val = select_features(
        train_df, val_df
    )

    # 2. Identify feature types
    numeric_features = X_train.select_dtypes(
        include=["number"]
    ).columns.tolist()

    categorical_features = X_train.select_dtypes(
        include=["category"]
    ).columns.tolist()

    # 3. Numeric preprocessing
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ]
    )

    # 4. Categorical preprocessing
    categorical_transformer = Pipeline(
        steps=[
            (
                "onehot",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=True
                )
            )
        ]
    )

    # 5. Combine preprocessing
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features)
        ]
    )

    # 6. Create Logistic Regression pipeline
    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "classifier",
                LogisticRegression(
                    max_iter=1000,
                    class_weight="balanced",
                    solver="lbfgs"
                )
            )
        ]
    )

    # 7. Train model
    print("\n=== TRAINING BASELINE ===")
    model.fit(X_train, y_train)

    # 8. Predict fraud probabilities
    y_proba = model.predict_proba(X_val)[:, 1]

    # 9. Convert probabilities to predictions
    y_pred = (y_proba >= 0.5).astype(int)

    # 10. Evaluate model
    print("\n=== BASELINE RESULTS ===")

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

    print(
        "Predicted fraud count:",
        int(y_pred.sum())
    )

    print(
        "Actual fraud count:",
        int(y_val.sum())
    )


    print("\n=== CONFUSION MATRIX ===")

    tn, fp, fn, tp = confusion_matrix(
        y_val,
        y_pred,
        labels=[0, 1]
    ).ravel()

    print("True Negatives:", tn)
    print("False Positives:", fp)
    print("False Negatives:", fn)
    print("True Positives:", tp)

    print("\n=== INVESTIGATION WORKLOAD ===")

    print(
        "Alert rate:",
        round(y_pred.mean() * 100, 4),
        "%"
    )

    print(
        "False alerts per 1000 transactions:",
        round(fp / len(y_val) * 1000, 2)
    )

    return model


if __name__ == "__main__":
    train_baseline()
