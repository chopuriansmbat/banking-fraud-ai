import pandas as pd

from src.preprocessing.feature_engineering import (
    load_data,
    create_basic_features,
    create_behavioral_features
)


def prepare_data():
    # 1. Load the training dataset
    df = load_data("fraudTrain.csv")

    # 2. Create features
    df = create_basic_features(df)
    df = create_behavioral_features(df)

    # 3. Sort transactions chronologically
    df = df.sort_values(
        "trans_date_trans_time",
        kind="stable"
    ).reset_index(drop=True)

    # 4. Split into 80% train and 20% validation
    split_index = int(len(df) * 0.8)

    train_df = df.iloc[:split_index].copy()
    val_df = df.iloc[split_index:].copy()

    # 5. Display results
    print("\n=== CHRONOLOGICAL SPLIT ===")

    print("Train shape:", train_df.shape)
    print("Validation shape:", val_df.shape)

    print("\nTrain date range:")
    print(
        train_df["trans_date_trans_time"].min(),
        "to",
        train_df["trans_date_trans_time"].max()
    )

    print("\nValidation date range:")
    print(
        val_df["trans_date_trans_time"].min(),
        "to",
        val_df["trans_date_trans_time"].max()
    )

    print("\nFraud distribution:")

    print(
        "Train fraud:",
        train_df["is_fraud"].sum(),
        "| Rate:",
        round(train_df["is_fraud"].mean() * 100, 4),
        "%"
    )

    print(
        "Validation fraud:",
        val_df["is_fraud"].sum(),
        "| Rate:",
        round(val_df["is_fraud"].mean() * 100, 4),
        "%"
    )

    return train_df, val_df


def select_features(train_df, val_df):

    numeric_features = [
        "amt",
        "city_pop",
        "hour",
        "day_of_week",
        "month",
        "is_weekend",
        "age",
        "distance_km",
        "previous_tx_count",
        "previous_avg_amt",
        "amount_ratio",
        "minutes_since_last_tx",
        "tx_count_last_1h",
        "tx_count_last_24h",
        "amount_sum_last_24h"
    ]

    categorical_features = [
        "category",
        "gender"
    ]

    feature_columns = (
        numeric_features + categorical_features
    )

    X_train = train_df[feature_columns].copy()
    X_val = val_df[feature_columns].copy()

    y_train = train_df["is_fraud"].copy()
    y_val = val_df["is_fraud"].copy()

    for col in categorical_features:
        X_train[col] = X_train[col].astype("category")

        X_val[col] = pd.Categorical(
            X_val[col],
            categories=X_train[col].cat.categories
        )

    return X_train, X_val, y_train, y_val


if __name__ == "__main__":

    train_df, val_df = prepare_data()

    X_train, X_val, y_train, y_val = select_features(
        train_df, val_df
    )

    print("\n=== FEATURE SELECTION ===")

    print("X_train:", X_train.shape)
    print("X_val:", X_val.shape)

    print("y_train:", y_train.shape)
    print("y_val:", y_val.shape)

    print("\nSelected features:")
    print(X_train.columns.tolist())

    print("\nFeature types:")
    print(X_train.dtypes)

    print("\nMissing values in Train:")
    print(X_train.isna().sum())

    print("\nMissing values in Validation:")
    print(X_val.isna().sum())

    print("\nTarget distribution:")
    print("Train fraud:", y_train.sum())
    print("Validation fraud:", y_val.sum())
