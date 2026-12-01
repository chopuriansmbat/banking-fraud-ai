import json
import shutil
from pathlib import Path

import pandas as pd
from xgboost import XGBClassifier


ROOT = Path(__file__).resolve().parents[2]

TUNING_DIR = ROOT / "results" / "hyperparameter_tuning_fast"
MODELS_DIR = ROOT / "models"

SOURCE_MODEL = TUNING_DIR / "models" / "trial_000.json"
COMPARISON_FILE = TUNING_DIR / "model_comparison.csv"
PARAMS_FILE = TUNING_DIR / "best_params.json"

FINAL_MODEL = MODELS_DIR / "final_xgboost_v2.json"
FINAL_CONFIG = MODELS_DIR / "model_config_v2.json"


def main():

    print("=" * 65)
    print("FINAL MODEL SELECTION")
    print("=" * 65)

    # 1. Check source files

    for path in [
        SOURCE_MODEL,
        COMPARISON_FILE,
        PARAMS_FILE
    ]:
        if not path.is_file():
            raise FileNotFoundError(path)

    print("\n[PASS] Source files exist")

    # 2. Select Baseline V2 Adaptive results

    comparison = pd.read_csv(COMPARISON_FILE)

    selected = comparison[
        (comparison["Model"] == "Baseline V2")
        & (comparison["Strategy"] == "Adaptive")
        & (comparison["Weight"] == 1)
    ]

    if len(selected) != 1:
        raise ValueError("Expected exactly one selected model")

    row = selected.iloc[0]

    print("[PASS] Baseline V2 Adaptive selected")

    # 3. Load shared feature metadata

    with open(PARAMS_FILE, encoding="utf-8") as f:
        metadata = json.load(f)

    features = metadata["features"]
    categorical_features = metadata["categorical_features"]
    category_levels = metadata["category_levels"]

    # 4. Load trained baseline model

    model = XGBClassifier(enable_categorical=True)
    model.load_model(str(SOURCE_MODEL))

    booster = model.get_booster()

    assert len(features) == 32
    assert booster.num_features() == 32
    assert booster.feature_names == features

    print("[PASS] Model has 32 correct features")

    best_iteration = int(model.best_iteration)

    assert best_iteration == int(row["Best_Iteration"])
    assert best_iteration < booster.num_boosted_rounds()

    print("[PASS] Best iteration verified")

    # 5. Extract exact adaptive thresholds

    global_threshold = float(row["Global_Threshold"])
    small_threshold = float(row["Small_Threshold"])
    small_amount_limit = 250.0

    assert 0 < small_threshold <= global_threshold < 1

    print("[PASS] Adaptive thresholds verified")

    # 6. Create final configuration

    config = {
        "model_name": "XGBoost V2 Baseline Adaptive",
        "model_type": "XGBoost",
        "model_file": FINAL_MODEL.name,
        "source_model": str(SOURCE_MODEL.relative_to(ROOT)),
        "strategy": "Adaptive",
        "features": features,
        "n_features": len(features),
        "categorical_features": categorical_features,
        "category_levels": category_levels,
        "best_iteration": best_iteration,
        "n_trees": booster.num_boosted_rounds(),
        "sample_weight": 1,
        "scale_pos_weight": 1,
        "global_threshold": global_threshold,
        "small_threshold": small_threshold,
        "small_amount_limit": small_amount_limit,
        "threshold_rule": "score >= threshold",
        "score_calibrated": False,
        "evaluation_split": "Comparison Validation",
        "independent_test_evaluated": False,
        "validation_metrics": {
            "pr_auc": float(row["PR_AUC"]),
            "roc_auc": float(row["ROC_AUC"]),
            "precision": float(row["Precision"]),
            "recall": float(row["Recall"]),
            "f1": float(row["F1"]),
            "fpr": float(row["FPR"]),
            "small_amount_recall": float(
                row["Small_Amount_Recall"]
            ),
            "tiny_amount_recall": float(
                row["Tiny_Amount_Recall"]
            ),
            "large_amount_recall": float(
                row["Large_Amount_Recall"]
            ),
            "amount_recall": float(row["Amount_Recall"]),
            "missed_fraud_amount": float(
                row["Missed_Fraud_Amount"]
            ),
            "tp": int(row["TP"]),
            "tn": int(row["TN"]),
            "fp": int(row["FP"]),
            "fn": int(row["FN"]),
            "alerts": int(row["Alerts"])
        }
    }

    # 7. Save model without retraining

    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    shutil.copy2(SOURCE_MODEL, FINAL_MODEL)

    with open(FINAL_CONFIG, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=4, allow_nan=False)

    assert SOURCE_MODEL.read_bytes() == FINAL_MODEL.read_bytes()

    print("[PASS] Final model copied without modification")
    print("[PASS] Final configuration saved")

    # 8. Reload saved model and configuration

    reloaded = XGBClassifier(enable_categorical=True)
    reloaded.load_model(str(FINAL_MODEL))

    with open(FINAL_CONFIG, encoding="utf-8") as f:
        saved_config = json.load(f)

    assert reloaded.get_booster().feature_names == features
    assert reloaded.best_iteration == best_iteration
    assert saved_config == config

    print("[PASS] Saved model and configuration reloaded")

    # 9. Print final summary

    print("\n" + "=" * 65)
    print("FINAL MODEL SUMMARY")
    print("=" * 65)

    print(f"Model: {config['model_name']}")
    print(f"Features: {len(features)}")
    print(f"Best iteration: {best_iteration}")
    print(f"Trees: {config['n_trees']}")
    print(f"Global threshold: {global_threshold:.17f}")
    print(f"Small threshold: {small_threshold:.17f}")
    print(f"Small amount limit: ${small_amount_limit:.2f}")

    print("\nVALIDATION METRICS")

    for name, value in config["validation_metrics"].items():
        if isinstance(value, float):
            print(f"{name:25s}: {value:.8f}")
        else:
            print(f"{name:25s}: {value}")

    print("\nSAVED FILES")
    print(FINAL_MODEL)
    print(FINAL_CONFIG)

    print("\nFINAL MODEL SAVING COMPLETED")


if __name__ == "__main__":
    main()