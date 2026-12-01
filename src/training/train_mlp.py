
import gc
import json
import time
import random
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import torch
from torch import nn

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline

from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    confusion_matrix,
    ConfusionMatrixDisplay,
)

from src.evaluation.compare_advanced_features import (
    EXTENDED_FEATURES,
    prepare_dataset,
    chronological_split,
    select_threshold,
)

from src.evaluation.analyze_small_amounts import (
    create_score_data,
    find_target_threshold,
)

from src.evaluation.compare_sample_weights import (
    evaluate_strategy,
)


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

RESULTS_DIR = PROJECT_ROOT / "results" / "neural_network"
MODELS_DIR = PROJECT_ROOT / "models"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH = MODELS_DIR / "mlp_fraud.pt"
PREPROCESSOR_PATH = MODELS_DIR / "mlp_preprocessor.joblib"
CONFIG_PATH = MODELS_DIR / "mlp_config.json"

SEED = 42

BATCH_SIZE = 4096
MAX_EPOCHS = 20
PATIENCE = 4

LEARNING_RATE = 0.001
DROPOUT = 0.2
WEIGHT_DECAY = 0.0001

SMALL_AMOUNT_LIMIT = 250

OVERALL_AP_WEIGHT = 0.6
SMALL_AP_WEIGHT = 0.4

FEATURES = list(EXTENDED_FEATURES)

CATEGORICAL_FEATURES = [
    "category",
    "gender",
]

NUMERIC_FEATURES = [
    feature
    for feature in FEATURES
    if feature not in CATEGORICAL_FEATURES
]

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ============================================================
# REPRODUCIBILITY
# ============================================================

def set_seed():

    random.seed(SEED)
    np.random.seed(SEED)

    torch.manual_seed(SEED)
    torch.set_num_threads(4)

    if torch.cuda.is_available():

        torch.cuda.manual_seed_all(SEED)

        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


# ============================================================
# MLP ARCHITECTURE
# ============================================================

class FraudMLP(nn.Module):

    def __init__(self, input_dim):

        super().__init__()

        self.network = nn.Sequential(

            nn.Linear(input_dim, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(DROPOUT),

            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(DROPOUT),

            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Dropout(DROPOUT),

            nn.Linear(32, 1),
        )

    def forward(self, x):

        return self.network(x).squeeze(-1)


# ============================================================
# PREPROCESSING
# ============================================================

def create_preprocessor():

    numeric_pipeline = Pipeline([

        (
            "imputer",
            SimpleImputer(strategy="median"),
        ),

        (
            "scaler",
            StandardScaler(),
        ),
    ])

    categorical_pipeline = Pipeline([

        (
            "imputer",
            SimpleImputer(strategy="most_frequent"),
        ),

        (
            "encoder",
            OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=False,
                dtype=np.float32,
            ),
        ),
    ])

    return ColumnTransformer(

        transformers=[

            (
                "numeric",
                numeric_pipeline,
                NUMERIC_FEATURES,
            ),

            (
                "categorical",
                categorical_pipeline,
                CATEGORICAL_FEATURES,
            ),
        ],

        remainder="drop",
        sparse_threshold=0,
    )


def prepare_mlp_data():

    print("\n=== DATA PREPARATION ===", flush=True)

    df = prepare_dataset()

    train, inner, comparison = chronological_split(df)

    del df
    gc.collect()

    print("\nCreating preprocessing pipeline...")

    preprocessor = create_preprocessor()

    print("Transforming training data...", flush=True)

    X_train = preprocessor.fit_transform(
        train[FEATURES]
    ).astype(np.float32, copy=False)

    y_train = train["is_fraud"].to_numpy(
        dtype=np.float32
    )

    del train
    gc.collect()

    print("Transforming inner validation data...")

    X_inner = preprocessor.transform(
        inner[FEATURES]
    ).astype(np.float32, copy=False)

    y_inner = inner["is_fraud"].to_numpy(
        dtype=np.float32
    )

    print("Transforming comparison validation data...")

    X_comparison = preprocessor.transform(
        comparison[FEATURES]
    ).astype(np.float32, copy=False)

    y_comparison = comparison["is_fraud"].to_numpy(
        dtype=np.float32
    )

    evaluation_columns = [
        "amt",
        "category",
        "hour",
        "is_fraud",
    ]

    inner_data = inner[evaluation_columns].copy()

    comparison_data = comparison[
        evaluation_columns
    ].copy()

    del inner, comparison
    gc.collect()

    print("\n=== PREPROCESSING CHECKS ===")

    for name, X in [

        ("Training", X_train),
        ("Inner", X_inner),
        ("Comparison", X_comparison),

    ]:

        assert np.isfinite(X).all(), (
            f"Non-finite values in {name}"
        )

        print(f"PASS: {name} contains finite values")

    assert X_train.shape[1] == X_inner.shape[1]
    assert X_train.shape[1] == X_comparison.shape[1]

    print("PASS: Consistent feature dimensions")

    joblib.dump(
        preprocessor,
        PREPROCESSOR_PATH,
    )

    print("\nOriginal features:", len(FEATURES))
    print("Encoded features:", X_train.shape[1])

    print("Training shape:", X_train.shape)
    print("Inner shape:", X_inner.shape)
    print("Comparison shape:", X_comparison.shape)

    return (
        X_train,
        y_train,
        X_inner,
        y_inner,
        X_comparison,
        y_comparison,
        inner_data,
        comparison_data,
    )


# ============================================================
# DEVICE TENSORS
# ============================================================

def to_device(X):

    X = np.ascontiguousarray(
        X,
        dtype=np.float32,
    )

    return torch.from_numpy(X).to(DEVICE)


def print_gpu_memory():

    if DEVICE.type == "cuda":

        allocated = (
            torch.cuda.memory_allocated()
            / 1024**3
        )

        reserved = (
            torch.cuda.memory_reserved()
            / 1024**3
        )

        print(
            f"GPU allocated: {allocated:.3f} GB"
        )

        print(
            f"GPU reserved: {reserved:.3f} GB"
        )


# ============================================================
# PREDICTIONS
# ============================================================

@torch.inference_mode()
def predict_tensor(model, X_tensor):

    model.eval()

    predictions = []

    for start in range(
        0,
        len(X_tensor),
        BATCH_SIZE,
    ):

        X_batch = X_tensor[
            start:start + BATCH_SIZE
        ]

        logits = model(X_batch)

        scores = torch.sigmoid(logits)

        predictions.append(scores)

    return (
        torch.cat(predictions)
        .cpu()
        .numpy()
    )


@torch.inference_mode()
def predict_scores(model, X):

    X_tensor = to_device(X)

    return predict_tensor(
        model,
        X_tensor,
    )


@torch.inference_mode()
def validation_loss(
    model,
    X_tensor,
    y_tensor,
    criterion,
):

    model.eval()

    total_loss = torch.zeros(
        (),
        device=DEVICE,
    )

    total_rows = len(X_tensor)

    for start in range(
        0,
        total_rows,
        BATCH_SIZE,
    ):

        X_batch = X_tensor[
            start:start + BATCH_SIZE
        ]

        y_batch = y_tensor[
            start:start + BATCH_SIZE
        ]

        logits = model(X_batch)

        loss = criterion(
            logits,
            y_batch,
        )

        total_loss += loss * len(X_batch)

    return (
        total_loss.item()
        / total_rows
    )


# ============================================================
# GPU OPTIMIZED TRAINING
# ============================================================

def train_model(
    X_train,
    y_train,
    X_inner,
    y_inner,
    inner_data,
):

    print("\n=== MLP TRAINING ===")

    model = FraudMLP(
        input_dim=X_train.shape[1]
    ).to(DEVICE)

    print(model)

    parameter_count = sum(

        p.numel()

        for p in model.parameters()

        if p.requires_grad
    )

    print(
        "Trainable parameters:",
        parameter_count,
    )

    print("Device:", DEVICE)

    print(
        "\nMoving training data to device...",
        flush=True,
    )

    X_train_tensor = to_device(X_train)
    y_train_tensor = to_device(y_train)

    X_inner_tensor = to_device(X_inner)
    y_inner_tensor = to_device(y_inner)

    print_gpu_memory()

    criterion = nn.BCEWithLogitsLoss()

    optimizer = torch.optim.AdamW(

        model.parameters(),

        lr=LEARNING_RATE,

        weight_decay=WEIGHT_DECAY,
    )

    scheduler = (
        torch.optim.lr_scheduler.ReduceLROnPlateau(

            optimizer,

            mode="max",

            factor=0.5,

            patience=2,

            min_lr=0.00001,
        )
    )

    small_mask = (

        inner_data["amt"].to_numpy()

        <= SMALL_AMOUNT_LIMIT
    )

    best_objective = -np.inf

    best_epoch = 0

    epochs_without_improvement = 0

    history = []

    n_train = len(X_train_tensor)

    print("Training rows:", n_train)

    print(
        "Training batches:",
        (n_train + BATCH_SIZE - 1) // BATCH_SIZE,
    )

    for epoch in range(
        1,
        MAX_EPOCHS + 1,
    ):

        epoch_start = time.perf_counter()

        model.train()

        permutation = torch.randperm(

            n_train,

            device=DEVICE,
        )

        total_loss = torch.zeros(

            (),

            device=DEVICE,
        )

        total_rows = 0

        current_lr = (
            optimizer.param_groups[0]["lr"]
        )

        for start in range(
            0,
            n_train,
            BATCH_SIZE,
        ):

            indices = permutation[
                start:start + BATCH_SIZE
            ]

            if len(indices) == 1:
                continue

            X_batch = X_train_tensor[indices]

            y_batch = y_train_tensor[indices]

            optimizer.zero_grad(
                set_to_none=True
            )

            logits = model(X_batch)

            loss = criterion(
                logits,
                y_batch,
            )

            loss.backward()

            torch.nn.utils.clip_grad_norm_(

                model.parameters(),

                max_norm=5.0,
            )

            optimizer.step()

            total_loss += (
                loss.detach()
                * len(X_batch)
            )

            total_rows += len(X_batch)

        train_loss = (

            total_loss.item()

            / total_rows
        )

        if not np.isfinite(train_loss):

            raise RuntimeError(
                "Non-finite training loss"
            )

        val_loss = validation_loss(

            model,

            X_inner_tensor,

            y_inner_tensor,

            criterion,
        )

        inner_scores = predict_tensor(

            model,

            X_inner_tensor,
        )

        assert np.isfinite(inner_scores).all()

        overall_ap = average_precision_score(

            y_inner,

            inner_scores,
        )

        small_ap = average_precision_score(

            y_inner[small_mask],

            inner_scores[small_mask],
        )

        objective = (

            OVERALL_AP_WEIGHT * overall_ap

            + SMALL_AP_WEIGHT * small_ap
        )

        scheduler.step(objective)

        improved = objective > best_objective

        if improved:

            best_objective = objective

            best_epoch = epoch

            epochs_without_improvement = 0

            cpu_state = {

                key: value.detach().cpu()

                for key, value

                in model.state_dict().items()
            }

            torch.save(
                cpu_state,
                MODEL_PATH,
            )

        else:

            epochs_without_improvement += 1

        elapsed = (
            time.perf_counter()
            - epoch_start
        )

        history.append({

            "Epoch": epoch,

            "Train_Loss": train_loss,

            "Validation_Loss": val_loss,

            "Overall_AP": overall_ap,

            "Small_AP": small_ap,

            "Objective": objective,

            "Learning_Rate": current_lr,

            "Execution_Seconds": elapsed,
        })

        pd.DataFrame(history).to_csv(

            RESULTS_DIR / "training_history.csv",

            index=False,
        )

        print(
            f"\nEpoch {epoch:02d}/{MAX_EPOCHS}"
            f" | Time: {elapsed:.2f}s"
        )

        print(
            f"Train Loss: {train_loss:.6f}"
        )

        print(
            f"Validation Loss: {val_loss:.6f}"
        )

        print(
            f"Overall AP: {overall_ap:.6f}"
        )

        print(
            f"Small AP: {small_ap:.6f}"
        )

        print(
            f"Objective: {objective:.6f}"
        )

        print(
            f"Learning Rate: {current_lr:.8f}"
        )

        if improved:

            print(
                "BEST MODEL SAVED",
                flush=True,
            )

        else:

            print(

                "Epochs without improvement:",

                epochs_without_improvement,

                flush=True,
            )

        if (
            epochs_without_improvement
            >= PATIENCE
        ):

            print("\nEARLY STOPPING ACTIVATED")

            break

    model.load_state_dict(

        torch.load(

            MODEL_PATH,

            map_location=DEVICE,

            weights_only=True,
        )
    )

    model.eval()

    del (
        X_train_tensor,
        y_train_tensor,
        X_inner_tensor,
        y_inner_tensor,
        permutation,
        optimizer,
        scheduler,
    )

    gc.collect()

    if DEVICE.type == "cuda":

        torch.cuda.empty_cache()

    print("\n=== BEST MLP MODEL ===")

    print("Best epoch:", best_epoch)

    print("Best objective:", best_objective)

    return (

        model,

        pd.DataFrame(history),

        best_epoch,

        best_objective,

        parameter_count,
    )


# ============================================================
# THRESHOLD SELECTION
# ============================================================

def select_mlp_thresholds(

    inner_data,

    y_inner,

    inner_scores,
):

    global_threshold = float(

        select_threshold(

            y_inner,

            inner_scores,
        )
    )

    score_data = create_score_data(

        inner_data,

        inner_scores,

        global_threshold,
    )

    small_data = score_data[

        score_data["amt"]
        <= SMALL_AMOUNT_LIMIT

    ].copy()

    small_threshold = float(

        find_target_threshold(

            small_data,

            0.90,
        )
    )

    small_threshold = min(

        global_threshold,

        small_threshold,
    )

    print("\n=== SELECTED THRESHOLDS ===")

    print(

        "Global threshold:",

        f"{global_threshold:.8f}",
    )

    print(

        "Small amount threshold:",

        f"{small_threshold:.8f}",
    )

    return (

        global_threshold,

        small_threshold,
    )


# ============================================================
# EVALUATION
# ============================================================

def evaluate_mlp(

    data,

    scores,

    global_threshold,

    small_threshold,
):

    results = []

    for strategy, threshold in [

        ("Global", global_threshold),

        ("Adaptive", small_threshold),

    ]:

        metrics = evaluate_strategy(

            1,

            strategy,

            data,

            scores,

            global_threshold,

            threshold,
        )

        metrics["Model"] = "MLP"

        results.append(metrics)

    return pd.DataFrame(results)


def load_xgboost_results():

    path = (

        PROJECT_ROOT

        / "results"

        / "hyperparameter_tuning_fast"

        / "model_comparison.csv"
    )

    if not path.exists():

        raise FileNotFoundError(

            f"XGBoost comparison missing: {path}"
        )

    return pd.read_csv(path)


# ============================================================
# VISUALIZATIONS
# ============================================================

def save_plot(filename):

    plt.tight_layout()

    plt.savefig(

        RESULTS_DIR / filename,

        dpi=300,

        bbox_inches="tight",
    )

    plt.close()


def create_plots(

    history,

    comparison,

    y_comparison,

    comparison_data,

    scores,

    global_threshold,

    small_threshold,

    best_epoch,
):

    print("\n=== CREATING VISUALIZATIONS ===")

    # 1. Training and validation loss

    plt.figure(figsize=(10, 6))

    plt.plot(

        history["Epoch"],

        history["Train_Loss"],

        marker="o",

        label="Training loss",
    )

    plt.plot(

        history["Epoch"],

        history["Validation_Loss"],

        marker="o",

        label="Validation loss",
    )

    plt.axvline(

        best_epoch,

        linestyle="--",

        label="Best epoch",
    )

    plt.xlabel("Epoch")
    plt.ylabel("BCE Loss")

    plt.title("MLP Training History")

    plt.legend()
    plt.grid(alpha=0.3)

    save_plot("01_training_loss.png")

    # 2. Validation AP

    plt.figure(figsize=(10, 6))

    for column in [

        "Overall_AP",

        "Small_AP",

        "Objective",

    ]:

        plt.plot(

            history["Epoch"],

            history[column],

            marker="o",

            label=column,
        )

    plt.axvline(

        best_epoch,

        linestyle="--",

        label="Best epoch",
    )

    plt.xlabel("Epoch")
    plt.ylabel("Score")

    plt.title("MLP Validation Performance")

    plt.legend()
    plt.grid(alpha=0.3)

    save_plot("02_validation_ap.png")

    # Prepare model comparison labels

    plot_data = comparison.copy()

    plot_data["Label"] = (

        plot_data["Model"].astype(str)

        + " / "

        + plot_data["Strategy"].astype(str)
    )

    plot_data = plot_data.set_index("Label")

    # 3. Model metrics

    plot_data[

        ["Precision", "Recall", "F1"]

    ].plot(

        kind="bar",

        figsize=(13, 7),
    )

    plt.ylabel("Score")
    plt.ylim(0, 1.05)

    plt.title("XGBoost vs Neural Network")

    plt.xticks(
        rotation=25,
        ha="right",
    )

    plt.grid(axis="y", alpha=0.3)

    save_plot("03_model_comparison.png")

    # 4. Confusion matrix

    amounts = comparison_data["amt"].to_numpy()

    thresholds = np.where(

        amounts <= SMALL_AMOUNT_LIMIT,

        small_threshold,

        global_threshold,
    )

    predictions = (

        scores >= thresholds

    ).astype(int)

    cm = confusion_matrix(

        y_comparison,

        predictions,

        labels=[0, 1],
    )

    fig, ax = plt.subplots(
        figsize=(7, 6)
    )

    ConfusionMatrixDisplay(

        confusion_matrix=cm,

        display_labels=[
            "Legitimate",
            "Fraud",
        ],

    ).plot(

        ax=ax,

        cmap="Blues",

        values_format="d",
    )

    plt.title(
        "MLP Adaptive Confusion Matrix"
    )

    save_plot("04_confusion_matrix.png")

    # 5. Precision-recall curves

    precision, recall, _ = (

        precision_recall_curve(

            y_comparison,

            scores,
        )
    )

    small_mask = (

        amounts <= SMALL_AMOUNT_LIMIT
    )

    small_precision, small_recall, _ = (

        precision_recall_curve(

            y_comparison[small_mask],

            scores[small_mask],
        )
    )

    plt.figure(figsize=(9, 6))

    plt.plot(

        recall,

        precision,

        label="All transactions",
    )

    plt.plot(

        small_recall,

        small_precision,

        label="Transactions up to $250",
    )

    plt.xlabel("Recall")
    plt.ylabel("Precision")

    plt.title("MLP Precision-Recall Curves")

    plt.legend()
    plt.grid(alpha=0.3)

    save_plot("05_precision_recall_curve.png")

    # 6. Amount recall

    plot_data[

        [

            "Small_Amount_Recall",

            "Large_Amount_Recall",

            "Amount_Recall",
        ]

    ].plot(

        kind="bar",

        figsize=(13, 7),
    )

    plt.ylabel("Recall")
    plt.ylim(0, 1.05)

    plt.title(
        "Fraud Detection by Transaction Amount"
    )

    plt.xticks(
        rotation=25,
        ha="right",
    )

    plt.grid(axis="y", alpha=0.3)

    save_plot("06_amount_recall.png")

    # 7. Classification errors

    plot_data[

        ["FP", "FN"]

    ].plot(

        kind="bar",

        figsize=(13, 7),
    )

    plt.ylabel("Transactions")

    plt.title("Classification Errors")

    plt.xticks(
        rotation=25,
        ha="right",
    )

    save_plot("07_classification_errors.png")

    # 8. Missed fraud amount

    plot_data[

        "Missed_Fraud_Amount"

    ].plot(

        kind="bar",

        figsize=(13, 7),
    )

    plt.ylabel("USD")

    plt.title(
        "Missed Fraud Transaction Amount"
    )

    plt.xticks(
        rotation=25,
        ha="right",
    )

    save_plot("08_missed_fraud_amount.png")

    print("PASS: Eight visualizations saved")


# ============================================================
# MAIN
# ============================================================

def main():

    start_time = time.perf_counter()

    set_seed()

    print("\n=== GPU OPTIMIZED FRAUD MLP ===")

    print("PyTorch:", torch.__version__)
    print("Device:", DEVICE)
    print("CPU threads:", torch.get_num_threads())

    print("Maximum epochs:", MAX_EPOCHS)
    print("Batch size:", BATCH_SIZE)

    if DEVICE.type == "cuda":

        print(
            "GPU:",
            torch.cuda.get_device_name(0),
        )

    xgboost_results = load_xgboost_results()

    (

        X_train,

        y_train,

        X_inner,

        y_inner,

        X_comparison,

        y_comparison,

        inner_data,

        comparison_data,

    ) = prepare_mlp_data()

    (

        model,

        history,

        best_epoch,

        best_objective,

        parameter_count,

    ) = train_model(

        X_train,

        y_train,

        X_inner,

        y_inner,

        inner_data,
    )

    input_dim = X_train.shape[1]

    del X_train, y_train
    gc.collect()

    print("\n=== GENERATING PREDICTIONS ===")

    inner_scores = predict_scores(

        model,

        X_inner,
    )

    comparison_scores = predict_scores(

        model,

        X_comparison,
    )

    # Verify best checkpoint

    small_mask = (

        inner_data["amt"].to_numpy()

        <= SMALL_AMOUNT_LIMIT
    )

    restored_objective = (

        OVERALL_AP_WEIGHT

        * average_precision_score(

            y_inner,

            inner_scores,
        )

        + SMALL_AP_WEIGHT

        * average_precision_score(

            y_inner[small_mask],

            inner_scores[small_mask],
        )
    )

    assert np.isclose(

        restored_objective,

        best_objective,

        atol=1e-6,

        rtol=0,
    )

    print("PASS: Best checkpoint reproduced")

    (

        global_threshold,

        small_threshold,

    ) = select_mlp_thresholds(

        inner_data,

        y_inner,

        inner_scores,
    )

    inner_results = evaluate_mlp(

        inner_data,

        inner_scores,

        global_threshold,

        small_threshold,
    )

    mlp_results = evaluate_mlp(

        comparison_data,

        comparison_scores,

        global_threshold,

        small_threshold,
    )

    comparison = pd.concat(

        [xgboost_results, mlp_results],

        ignore_index=True,
    )

    comparison["All_Targets_Achieved"] = (

        (comparison["Precision"] >= 0.93)

        & (comparison["Recall"] >= 0.97)

        & (
            comparison["Small_Amount_Recall"]
            >= 0.90
        )
    )

    inner_results.to_csv(

        RESULTS_DIR / "inner_validation_results.csv",

        index=False,
    )

    mlp_results.to_csv(

        RESULTS_DIR / "mlp_results.csv",

        index=False,
    )

    comparison.to_csv(

        RESULTS_DIR / "model_comparison.csv",

        index=False,
    )

    display_columns = [

        "Model",

        "Strategy",

        "PR_AUC",

        "Precision",

        "Recall",

        "F1",

        "Small_Amount_Recall",

        "Large_Amount_Recall",

        "FP",

        "FN",
    ]

    print("\n=== INNER VALIDATION RESULTS ===")

    print(

        inner_results[display_columns]

        .to_string(index=False)
    )

    print("\n=== FINAL MODEL COMPARISON ===")

    print(

        comparison[display_columns]

        .to_string(index=False)
    )

    print("\n=== FINANCIAL COMPARISON ===")

    print(

        comparison[

            [

                "Model",

                "Strategy",

                "Amount_Recall",

                "Missed_Fraud_Amount",

                "All_Targets_Achieved",
            ]

        ].to_string(index=False)
    )

    # Save configuration

    config = {

        "model_name": "MLP",

        "model_file": MODEL_PATH.name,

        "preprocessor_file": PREPROCESSOR_PATH.name,

        "features": FEATURES,

        "numeric_features": NUMERIC_FEATURES,

        "categorical_features": CATEGORICAL_FEATURES,

        "input_dim": input_dim,

        "hidden_layers": [128, 64, 32],

        "dropout": DROPOUT,

        "batch_size": BATCH_SIZE,

        "learning_rate": LEARNING_RATE,

        "weight_decay": WEIGHT_DECAY,

        "parameter_count": parameter_count,

        "best_epoch": best_epoch,

        "best_objective": float(best_objective),

        "global_threshold": global_threshold,

        "small_threshold": small_threshold,

        "small_amount_limit": SMALL_AMOUNT_LIMIT,

        "random_seed": SEED,

        "training_device": str(DEVICE),

        "torch_version": str(torch.__version__),
    }

    with open(

        CONFIG_PATH,

        "w",

        encoding="utf-8",

    ) as file:

        json.dump(

            config,

            file,

            indent=4,

            allow_nan=False,
        )

    create_plots(

        history,

        comparison,

        y_comparison,

        comparison_data,

        comparison_scores,

        global_threshold,

        small_threshold,

        best_epoch,
    )

    # Final checks

    print("\n=== FINAL CHECKS ===")

    assert len(FEATURES) == 32

    print("PASS: Correct original feature count")

    assert len(comparison_scores) == len(y_comparison)

    print("PASS: Correct prediction count")

    assert np.isfinite(comparison_scores).all()

    print("PASS: All scores are finite")

    assert np.all(

        (comparison_scores >= 0)

        & (comparison_scores <= 1)
    )

    print("PASS: Scores between zero and one")

    assert len(mlp_results) == 2

    print("PASS: Both MLP policies evaluated")

    assert len(comparison) == 6

    print("PASS: Six model policies compared")

    assert np.all(

        mlp_results[

            ["TP", "TN", "FP", "FN"]

        ].sum(axis=1)

        == len(y_comparison)
    )

    print("PASS: Confusion matrix totals")

    assert (

        inner_results["Recall"] >= 0.95

    ).all()

    print("PASS: Inner overall recall constraint")

    adaptive_inner = inner_results[

        inner_results["Strategy"] == "Adaptive"

    ].iloc[0]

    assert (

        adaptive_inner["Small_Amount_Recall"]

        >= 0.90
    )

    print("PASS: Inner small recall constraint")

    reloaded_model = FraudMLP(
        input_dim
    ).to(DEVICE)

    reloaded_model.load_state_dict(

        torch.load(

            MODEL_PATH,

            map_location=DEVICE,

            weights_only=True,
        )
    )

    reloaded_scores = predict_scores(

        reloaded_model,

        X_comparison[:1000],
    )

    assert np.allclose(

        reloaded_scores,

        comparison_scores[:1000],

        atol=1e-5,

        rtol=0,
    )

    print("PASS: Saved model reproduces predictions")

    assert PREPROCESSOR_PATH.exists()

    assert CONFIG_PATH.exists()

    print("PASS: Preprocessor and configuration saved")

    print("\n=== RESULTS SAVED ===")

    for path in sorted(RESULTS_DIR.iterdir()):

        print(path.name)

    elapsed = time.perf_counter() - start_time

    print(

        f"\nTotal execution time: "

        f"{elapsed:.2f} seconds"
    )

    print(

        f"Total execution time: "

        f"{elapsed / 60:.2f} minutes"
    )

    print("\nSUCCESS: MLP training completed")


if __name__ == "__main__":

    main()
