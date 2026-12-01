
from pathlib import Path
from time import perf_counter
import json
import gc

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import optuna

from xgboost import XGBClassifier
from sklearn.metrics import average_precision_score

from src.evaluation.compare_advanced_features import (
    EXTENDED_FEATURES,
    prepare_dataset,
    chronological_split,
    prepare_features,
    select_threshold,
)

from src.evaluation.analyze_small_amounts import (
    create_score_data,
    find_target_threshold,
)

from src.evaluation.compare_sample_weights import (
    evaluate_strategy,
)


# ==================================================
# CONFIGURATION
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

RESULTS_DIR = (
    PROJECT_ROOT
    / "results"
    / "hyperparameter_tuning_fast"
)

MODELS_DIR = RESULTS_DIR / "models"

N_TRIALS = 10
TIMEOUT_SECONDS = 1800

N_ESTIMATORS = 500
EARLY_STOPPING_ROUNDS = 20

RANDOM_STATE = 42

SMALL_AMOUNT_LIMIT = 250

OVERALL_WEIGHT = 0.60
SMALL_WEIGHT = 0.40

TARGET_OVERALL_RECALL = 0.95
TARGET_SMALL_RECALL = 0.90

STUDY_NAME = "fraud_xgboost_fast_v1"


BASELINE_PARAMS = {
    "max_depth": 5,
    "learning_rate": 0.05,
    "min_child_weight": 1,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "gamma": 0.0,
    "reg_alpha": 0.0,
    "reg_lambda": 1.0,
}


# ==================================================
# MODEL TRAINING
# ==================================================

def create_model(params):

    return XGBClassifier(
        n_estimators=N_ESTIMATORS,
        **params,
        scale_pos_weight=1,
        objective="binary:logistic",
        eval_metric="aucpr",
        tree_method="hist",
        enable_categorical=True,
        early_stopping_rounds=EARLY_STOPPING_ROUNDS,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )


def train_model(
    params,
    X_train,
    y_train,
    X_inner,
    y_inner,
):

    model = create_model(params)

    model.fit(
        X_train,
        y_train,
        eval_set=[
            (X_inner, y_inner)
        ],
        verbose=False,
    )

    return model


# ==================================================
# OBJECTIVE FUNCTION
# ==================================================

def ranking_metrics(
    labels,
    scores,
    small_mask,
):

    labels = np.asarray(labels)

    overall_ap = average_precision_score(
        labels,
        scores,
    )

    small_ap = average_precision_score(
        labels[small_mask],
        scores[small_mask],
    )

    objective = (
        OVERALL_WEIGHT * overall_ap
        + SMALL_WEIGHT * small_ap
    )

    return overall_ap, small_ap, objective


# ==================================================
# HYPERPARAMETER SEARCH SPACE
# ==================================================

def suggest_parameters(trial):

    return {
        "max_depth": trial.suggest_int(
            "max_depth",
            4,
            6,
        ),

        "learning_rate": trial.suggest_float(
            "learning_rate",
            0.04,
            0.15,
            log=True,
        ),

        "min_child_weight": trial.suggest_int(
            "min_child_weight",
            1,
            10,
        ),

        "subsample": trial.suggest_float(
            "subsample",
            0.7,
            1.0,
        ),

        "colsample_bytree": trial.suggest_float(
            "colsample_bytree",
            0.7,
            1.0,
        ),

        "gamma": trial.suggest_float(
            "gamma",
            0.0,
            2.0,
        ),

        "reg_alpha": trial.suggest_float(
            "reg_alpha",
            0.0,
            3.0,
        ),

        "reg_lambda": trial.suggest_float(
            "reg_lambda",
            0.5,
            5.0,
            log=True,
        ),
    }


# ==================================================
# OPTUNA OBJECTIVE
# ==================================================

def create_objective(
    X_train,
    y_train,
    X_inner,
    y_inner,
    inner_small_mask,
):

    def objective(trial):

        start = perf_counter()

        print(
            f"\n{'=' * 60}",
            flush=True,
        )

        print(
            f"STARTING TRIAL {trial.number + 1}",
            flush=True,
        )

        params = suggest_parameters(trial)

        for name, value in params.items():

            print(
                f"{name}: {value}",
                flush=True,
            )

        model = train_model(
            params,
            X_train,
            y_train,
            X_inner,
            y_inner,
        )

        scores = model.predict_proba(
            X_inner
        )[:, 1]

        assert np.isfinite(scores).all()

        overall_ap, small_ap, score = (
            ranking_metrics(
                y_inner,
                scores,
                inner_small_mask,
            )
        )

        trial.set_user_attr(
            "overall_ap",
            float(overall_ap),
        )

        trial.set_user_attr(
            "small_ap",
            float(small_ap),
        )

        trial.set_user_attr(
            "best_iteration",
            int(model.best_iteration),
        )

        # Save the trained model before completing
        # the trial. No final retraining is required.

        model_filename = (
            f"trial_{trial.number:03d}.json"
        )

        model_path = (
            MODELS_DIR / model_filename
        )

        model.save_model(
            str(model_path)
        )

        trial.set_user_attr(
            "model_filename",
            model_filename,
        )

        elapsed = perf_counter() - start

        trial.set_user_attr(
            "execution_seconds",
            float(elapsed),
        )

        print(
            f"\nTRIAL {trial.number + 1} COMPLETED"
        )

        print(
            f"Overall AP: {overall_ap:.6f}"
        )

        print(
            f"Small AP: {small_ap:.6f}"
        )

        print(
            f"Objective: {score:.6f}"
        )

        print(
            f"Best iteration: {model.best_iteration}"
        )

        print(
            f"Execution time: {elapsed:.2f}s"
        )

        del model
        del scores

        gc.collect()

        return score

    return objective


# ==================================================
# SAVE PROGRESS AFTER EVERY TRIAL
# ==================================================

def save_progress(study, trial):

    study.trials_dataframe().to_csv(
        RESULTS_DIR / "optuna_trials.csv",
        index=False,
    )

    completed = study.get_trials(
        deepcopy=False,
        states=(
            optuna.trial.TrialState.COMPLETE,
        ),
    )

    if not completed:
        return

    best = study.best_trial

    progress = {
        "completed_trials": len(completed),
        "best_trial": best.number + 1,
        "best_objective": float(best.value),
        "best_params": best.params,
        "overall_ap": best.user_attrs["overall_ap"],
        "small_ap": best.user_attrs["small_ap"],
        "best_iteration": best.user_attrs[
            "best_iteration"
        ],
        "model_filename": best.user_attrs[
            "model_filename"
        ],
    }

    with open(
        RESULTS_DIR / "progress.json",
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            progress,
            file,
            indent=4,
        )

    print(
        "\n--- CURRENT OPTUNA PROGRESS ---"
    )

    print(
        f"Completed trials: "
        f"{len(completed)}/{N_TRIALS}"
    )

    print(
        f"Best trial: {best.number + 1}"
    )

    print(
        f"Best objective: {best.value:.6f}"
    )

    print(
        "Progress saved to disk.",
        flush=True,
    )


# ==================================================
# LOAD SAVED MODEL
# ==================================================

def load_trial_model(trial):

    model_path = (
        MODELS_DIR
        / trial.user_attrs["model_filename"]
    )

    if not model_path.exists():

        raise FileNotFoundError(
            f"Saved model not found: {model_path}"
        )

    model = XGBClassifier(
        enable_categorical=True,
        n_jobs=-1,
    )

    model.load_model(
        str(model_path)
    )

    return model


# ==================================================
# GLOBAL AND ADAPTIVE THRESHOLDS
# ==================================================

def evaluate_model_policies(
    model_name,
    model,
    X_inner,
    X_comparison,
    y_inner,
    inner_val,
    comparison_val,
):

    inner_scores = model.predict_proba(
        X_inner
    )[:, 1]

    comparison_scores = model.predict_proba(
        X_comparison
    )[:, 1]

    assert np.isfinite(inner_scores).all()

    assert np.isfinite(comparison_scores).all()

    global_threshold = select_threshold(
        y_inner,
        inner_scores,
    )

    inner_score_data = create_score_data(
        inner_val,
        inner_scores,
        global_threshold,
    )

    small_data = inner_score_data[
        inner_score_data["amt"]
        <= SMALL_AMOUNT_LIMIT
    ]

    small_threshold = min(
        global_threshold,
        find_target_threshold(
            small_data,
            TARGET_SMALL_RECALL,
        ),
    )

    policies = {
        "Global": global_threshold,
        "Adaptive": small_threshold,
    }

    results = []
    inner_results = []

    for strategy, threshold in policies.items():

        inner_metrics = evaluate_strategy(
            1,
            strategy,
            inner_val,
            inner_scores,
            global_threshold,
            threshold,
        )

        metrics = evaluate_strategy(
            1,
            strategy,
            comparison_val,
            comparison_scores,
            global_threshold,
            threshold,
        )

        assert (
            inner_metrics["Recall"]
            >= TARGET_OVERALL_RECALL - 1e-12
        )

        if strategy == "Adaptive":

            assert (
                inner_metrics["Small_Amount_Recall"]
                >= TARGET_SMALL_RECALL - 1e-12
            )

        for row in [inner_metrics, metrics]:

            row["Model"] = model_name

            row["Best_Iteration"] = (
                int(model.best_iteration)
            )

            row["Objective"] = (
                OVERALL_WEIGHT * row["PR_AUC"]
                + SMALL_WEIGHT * row["Small_PR_AUC"]
            )

        results.append(metrics)
        inner_results.append(inner_metrics)

        print(
            f"\n--- {model_name} / {strategy} ---"
        )

        for metric in [
            "Global_Threshold",
            "Small_Threshold",
            "PR_AUC",
            "ROC_AUC",
            "Small_PR_AUC",
            "Precision",
            "Recall",
            "F1",
            "Small_Amount_Recall",
            "FP",
            "FN",
            "Amount_Recall",
            "Missed_Fraud_Amount",
        ]:

            print(
                f"{metric}: {metrics[metric]:.6f}"
            )

    return results, inner_results


# ==================================================
# VISUALIZATION
# ==================================================

def save_figure(fig, filename):

    fig.tight_layout()

    fig.savefig(
        RESULTS_DIR / filename,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)


def create_plots(study, results):

    completed = study.get_trials(
        deepcopy=False,
        states=(
            optuna.trial.TrialState.COMPLETE,
        ),
    )

    numbers = [
        trial.number + 1
        for trial in completed
    ]

    values = [
        trial.value
        for trial in completed
    ]

    best_values = np.maximum.accumulate(
        values
    )

    # ----------------------------------------------
    # 1. Optimization history
    # ----------------------------------------------

    fig, ax = plt.subplots(
        figsize=(12, 6)
    )

    ax.scatter(
        numbers,
        values,
        label="Trial objective",
    )

    ax.plot(
        numbers,
        best_values,
        marker="o",
        label="Best objective",
    )

    ax.set_xlabel("Trial")
    ax.set_ylabel("Objective")

    ax.set_title(
        "Optuna Optimization History"
    )

    ax.legend()
    ax.grid(alpha=0.25)

    save_figure(
        fig,
        "01_optimization_history.png",
    )

    # ----------------------------------------------
    # 2. Average Precision by trial
    # ----------------------------------------------

    fig, ax = plt.subplots(
        figsize=(12, 6)
    )

    ax.plot(
        numbers,
        [
            trial.user_attrs["overall_ap"]
            for trial in completed
        ],
        marker="o",
        label="Overall AP",
    )

    ax.plot(
        numbers,
        [
            trial.user_attrs["small_ap"]
            for trial in completed
        ],
        marker="o",
        label="Small Amount AP",
    )

    ax.set_xlabel("Trial")
    ax.set_ylabel("Average Precision")

    ax.set_title(
        "Ranking Performance by Trial"
    )

    ax.legend()
    ax.grid(alpha=0.25)

    save_figure(
        fig,
        "02_trial_ap.png",
    )

    # ----------------------------------------------
    # 3. Hyperparameter importance
    # ----------------------------------------------

    if len(completed) >= 5:

        try:

            importance = (
                optuna.importance
                .get_param_importances(study)
            )

            importance_df = pd.DataFrame({
                "Parameter": list(
                    importance.keys()
                ),
                "Importance": list(
                    importance.values()
                ),
            })

            importance_df.to_csv(
                RESULTS_DIR
                / "parameter_importance.csv",
                index=False,
            )

            ax = (
                importance_df
                .set_index("Parameter")
                .sort_values("Importance")
                .plot(
                    kind="barh",
                    figsize=(10, 6),
                    legend=False,
                )
            )

            ax.set_title(
                "Exploratory Hyperparameter Importance"
            )

            save_figure(
                ax.get_figure(),
                "03_parameter_importance.png",
            )

        except Exception as error:

            print(
                "WARNING: Parameter importance "
                f"unavailable: {error}"
            )

    # Prepare comparison labels

    plot_data = results.copy()

    plot_data["Name"] = (
        plot_data["Model"]
        + " / "
        + plot_data["Strategy"]
    )

    plot_data = plot_data.set_index(
        "Name"
    )

    # ----------------------------------------------
    # 4. Precision, Recall, F1
    # ----------------------------------------------

    ax = (
        plot_data[
            ["Precision", "Recall", "F1"]
        ] * 100
    ).plot(
        kind="bar",
        figsize=(12, 6),
        rot=25,
    )

    ax.set_ylabel("Score (%)")

    ax.set_title(
        "Baseline vs Tuned XGBoost"
    )

    save_figure(
        ax.get_figure(),
        "04_model_metrics.png",
    )

    # ----------------------------------------------
    # 5. Average Precision comparison
    # ----------------------------------------------

    global_data = results[
        results["Strategy"] == "Global"
    ].set_index("Model")

    ax = (
        global_data[
            [
                "PR_AUC",
                "Small_PR_AUC",
                "Tiny_PR_AUC",
            ]
        ] * 100
    ).plot(
        kind="bar",
        figsize=(11, 6),
        rot=0,
    )

    ax.set_ylabel("Average Precision (%)")

    ax.set_title(
        "Ranking Performance Comparison"
    )

    save_figure(
        ax.get_figure(),
        "05_pr_auc_comparison.png",
    )

    # ----------------------------------------------
    # 6. False positives and false negatives
    # ----------------------------------------------

    ax = plot_data[
        ["FP", "FN"]
    ].plot(
        kind="bar",
        figsize=(12, 6),
        rot=25,
    )

    ax.set_ylabel("Transactions")

    ax.set_title(
        "Classification Errors"
    )

    save_figure(
        ax.get_figure(),
        "06_errors.png",
    )

    # ----------------------------------------------
    # 7. Small amount recall
    # ----------------------------------------------

    ax = (
        plot_data["Small_Amount_Recall"] * 100
    ).plot(
        kind="bar",
        figsize=(12, 6),
        rot=25,
    )

    ax.axhline(
        90,
        linestyle="--",
        label="90% target",
    )

    ax.set_ylabel("Recall (%)")

    ax.set_title(
        "Small Amount Fraud Recall"
    )

    ax.legend()

    save_figure(
        ax.get_figure(),
        "07_small_amount_recall.png",
    )

    # ----------------------------------------------
    # 8. Missed fraud amount
    # ----------------------------------------------

    ax = plot_data[
        "Missed_Fraud_Amount"
    ].plot(
        kind="bar",
        figsize=(12, 6),
        rot=25,
    )

    ax.set_ylabel("Amount ($)")

    ax.set_title(
        "Missed Fraud Transaction Amount"
    )

    save_figure(
        ax.get_figure(),
        "08_missed_amount.png",
    )


# ==================================================
# MAIN
# ==================================================

def main():

    start = perf_counter()

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    MODELS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print(
        "=== FAST XGBOOST HYPERPARAMETER OPTIMIZATION ==="
    )

    print(
        f"Maximum trials: {N_TRIALS}"
    )

    print(
        f"Search timeout: "
        f"{TIMEOUT_SECONDS / 60:.0f} minutes"
    )

    print(
        f"Maximum trees: {N_ESTIMATORS}"
    )

    print(
        f"Early stopping: {EARLY_STOPPING_ROUNDS}"
    )

    # ----------------------------------------------
    # Prepare dataset
    # ----------------------------------------------

    df = prepare_dataset()

    train, inner_val, comparison_val = (
        chronological_split(df)
    )

    del df

    (
        X_train,
        X_inner,
        X_comparison,
        y_train,
        y_inner,
        y_comparison,
    ) = prepare_features(
        train,
        inner_val,
        comparison_val,
        EXTENDED_FEATURES,
    )

    for X, y, data in [
        (X_train, y_train, train),
        (X_inner, y_inner, inner_val),
        (
            X_comparison,
            y_comparison,
            comparison_val,
        ),
    ]:

        assert X.index.equals(
            data.index
        )

        assert np.array_equal(
            np.asarray(y),
            data["is_fraud"].to_numpy(),
        )

    inner_small_mask = (
        inner_val["amt"].to_numpy()
        <= SMALL_AMOUNT_LIMIT
    )

    assert len(EXTENDED_FEATURES) == 32

    print("\n=== DATA PREPARATION COMPLETED ===")

    print(
        f"Training rows: {len(X_train):,}"
    )

    print(
        f"Inner validation rows: {len(X_inner):,}"
    )

    print(
        f"Comparison rows: {len(X_comparison):,}"
    )

    print(
        f"Features: {len(EXTENDED_FEATURES)}"
    )

    # ----------------------------------------------
    # Persistent Optuna study
    # ----------------------------------------------

    database_path = (
        RESULTS_DIR / "optuna.db"
    )

    storage_url = (
        f"sqlite:///{database_path.as_posix()}"
    )

    sampler = optuna.samplers.TPESampler(
        seed=RANDOM_STATE,
        n_startup_trials=3,
    )

    study = optuna.create_study(
        study_name=STUDY_NAME,
        storage=storage_url,
        load_if_exists=True,
        direction="maximize",
        sampler=sampler,
    )

    # Do not run two copies of this script
    # against the same study simultaneously.

    study_config = {
        "features": list(EXTENDED_FEATURES),
        "n_estimators": N_ESTIMATORS,
        "early_stopping_rounds": EARLY_STOPPING_ROUNDS,
        "overall_weight": OVERALL_WEIGHT,
        "small_weight": SMALL_WEIGHT,
        "small_amount_limit": SMALL_AMOUNT_LIMIT,
        "random_state": RANDOM_STATE,
        "search_space_version": 1,
        "train_rows": len(train),
        "inner_rows": len(inner_val),
        "comparison_rows": len(comparison_val),
    }

    previous_config = study.user_attrs.get(
        "study_config"
    )

    if previous_config is None:

        study.set_user_attr(
            "study_config",
            study_config,
        )

    elif previous_config != study_config:

        raise RuntimeError(
            "Study configuration changed. "
            "Use a new results directory "
            "and study name."
        )

    # Mark interrupted trials as failed.
    # Completed trials remain available.

    for trial in study.get_trials(
        deepcopy=False,
        states=(
            optuna.trial.TrialState.RUNNING,
        ),
    ):

        study.tell(
            trial.number,
            state=optuna.trial.TrialState.FAIL,
        )

        print(
            f"Recovered interrupted trial "
            f"{trial.number + 1}"
        )

    completed = study.get_trials(
        deepcopy=False,
        states=(
            optuna.trial.TrialState.COMPLETE,
        ),
    )

    baseline_trials = [
        trial
        for trial in completed
        if trial.params == BASELINE_PARAMS
    ]

    waiting_trials = study.get_trials(
        deepcopy=False,
        states=(
            optuna.trial.TrialState.WAITING,
        ),
    )

    # The first trial uses the baseline parameters.
    # This removes a separate baseline training run.

    if not baseline_trials and not waiting_trials:

        study.enqueue_trial(
            BASELINE_PARAMS
        )

    remaining_trials = max(
        0,
        N_TRIALS - len(completed),
    )

    print("\n=== OPTUNA STUDY ===")

    print(
        f"Previously completed: {len(completed)}"
    )

    print(
        f"Remaining trials: {remaining_trials}"
    )

    objective = create_objective(
        X_train,
        y_train,
        X_inner,
        y_inner,
        inner_small_mask,
    )

    # ----------------------------------------------
    # Run optimization
    # ----------------------------------------------

    if remaining_trials > 0:

        print(
            "\n=== STARTING OPTIMIZATION ==="
        )

        try:

            study.optimize(
                objective,
                n_trials=remaining_trials,
                timeout=TIMEOUT_SECONDS,
                n_jobs=1,
                gc_after_trial=True,
                show_progress_bar=True,
                callbacks=[
                    save_progress
                ],
            )

        except KeyboardInterrupt:

            print(
                "\nOptimization interrupted."
            )

            print(
                "Completed trials remain saved."
            )

            print(
                "Run the same command to continue."
            )

            return

    else:

        print(
            "\nAll requested trials already completed."
        )

    completed = study.get_trials(
        deepcopy=False,
        states=(
            optuna.trial.TrialState.COMPLETE,
        ),
    )

    assert len(completed) >= 1

    # ----------------------------------------------
    # Identify baseline and best trial
    # ----------------------------------------------

    baseline_trials = [
        trial
        for trial in completed
        if trial.params == BASELINE_PARAMS
    ]

    if not baseline_trials:

        raise RuntimeError(
            "No completed baseline trial found."
        )

    baseline_trial = baseline_trials[0]

    best_trial = study.best_trial

    print("\n=== BASELINE TRIAL ===")

    print(
        f"Trial: {baseline_trial.number + 1}"
    )

    print(
        f"Objective: {baseline_trial.value:.6f}"
    )

    print("\n=== BEST TRIAL ===")

    print(
        f"Trial: {best_trial.number + 1}"
    )

    print(
        f"Objective: {best_trial.value:.6f}"
    )

    print(
        f"Overall AP: "
        f"{best_trial.user_attrs['overall_ap']:.6f}"
    )

    print(
        f"Small AP: "
        f"{best_trial.user_attrs['small_ap']:.6f}"
    )

    improvement = (
        best_trial.value
        - baseline_trial.value
    )

    print(
        f"Objective improvement: "
        f"{improvement * 100:+.4f} pp"
    )

    print("\n=== BEST PARAMETERS ===")

    for name, value in best_trial.params.items():

        print(
            f"{name}: {value}"
        )

    # ----------------------------------------------
    # Save configuration
    # ----------------------------------------------

    best_config = {
        "study_name": STUDY_NAME,
        "completed_trials": len(completed),
        "best_trial": best_trial.number + 1,
        "best_objective": float(
            best_trial.value
        ),
        "baseline_objective": float(
            baseline_trial.value
        ),
        "objective_improvement": float(
            improvement
        ),
        "overall_ap_weight": OVERALL_WEIGHT,
        "small_ap_weight": SMALL_WEIGHT,
        "best_params": best_trial.params,
        "best_iteration": best_trial.user_attrs[
            "best_iteration"
        ],
        "n_estimators": N_ESTIMATORS,
        "early_stopping_rounds": (
            EARLY_STOPPING_ROUNDS
        ),
        "sample_weight": 1,
        "features": list(
            EXTENDED_FEATURES
        ),
        "categorical_features": [
            "category",
            "gender",
        ],
        "category_levels": {
            column: X_train[column]
            .cat.categories.tolist()
            for column in [
                "category",
                "gender",
            ]
        },
        "model_file": "tuned_xgboost.json",
    }

    # ----------------------------------------------
    # Load trained models
    # ----------------------------------------------

    print(
        "\n=== LOADING SAVED MODELS ==="
    )

    baseline_model = load_trial_model(
        baseline_trial
    )

    tuned_model = load_trial_model(
        best_trial
    )

    tuned_scores = tuned_model.predict_proba(
        X_inner
    )[:, 1]

    _, _, reproduced_objective = ranking_metrics(
        y_inner,
        tuned_scores,
        inner_small_mask,
    )

    assert np.isclose(
        reproduced_objective,
        best_trial.value,
        atol=1e-6,
        rtol=0,
    )

    print(
        "PASS: Saved best model reproduces "
        "the Optuna objective"
    )

    tuned_model.save_model(
        str(
            RESULTS_DIR / "tuned_xgboost.json"
        )
    )

    # ----------------------------------------------
    # Evaluate both models
    # ----------------------------------------------

    print(
        "\n=== FINAL POLICY EVALUATION ==="
    )

    all_results = []
    all_inner_results = []

    for name, model in [
        ("Baseline V2", baseline_model),
        ("Tuned V2", tuned_model),
    ]:

        results, inner_results = (
            evaluate_model_policies(
                name,
                model,
                X_inner,
                X_comparison,
                y_inner,
                inner_val,
                comparison_val,
            )
        )

        all_results.extend(results)

        all_inner_results.extend(
            inner_results
        )

    results = pd.DataFrame(
        all_results
    )

    inner_results = pd.DataFrame(
        all_inner_results
    )

    # ----------------------------------------------
    # Compare against baseline
    # ----------------------------------------------

    baseline = results[
        (results["Model"] == "Baseline V2")
        & (results["Strategy"] == "Global")
    ].iloc[0]

    results["Extra_TP"] = (
        results["TP"]
        - baseline["TP"]
    )

    results["Extra_FP"] = (
        results["FP"]
        - baseline["FP"]
    )

    results["All_Targets_Achieved"] = (
        (results["Precision"] >= 0.93)
        & (results["Recall"] >= 0.97)
        & (
            results["Small_Amount_Recall"]
            >= 0.90
        )
    )

    # Save tuned model thresholds

    tuned_global = inner_results[
        (inner_results["Model"] == "Tuned V2")
        & (inner_results["Strategy"] == "Global")
    ].iloc[0]

    tuned_adaptive = inner_results[
        (inner_results["Model"] == "Tuned V2")
        & (inner_results["Strategy"] == "Adaptive")
    ].iloc[0]

    best_config["global_threshold"] = float(
        tuned_global["Global_Threshold"]
    )

    best_config["small_threshold"] = float(
        tuned_adaptive["Small_Threshold"]
    )

    best_config["small_amount_limit"] = (
        SMALL_AMOUNT_LIMIT
    )

    with open(
        RESULTS_DIR / "best_params.json",
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            best_config,
            file,
            indent=4,
        )

    # ----------------------------------------------
    # Baseline verification
    # ----------------------------------------------

    print(
        "\n=== BASELINE VERIFICATION ==="
    )

    if (
        baseline["FP"] == 102
        and baseline["FN"] == 72
        and baseline["Small_FN"] == 56
    ):

        print(
            "PASS: Previous V2 baseline reproduced"
        )

    else:

        print(
            "NOTE: Baseline differs from previous V2."
        )

        print(
            "Early stopping is now 20 instead of 30."
        )

    # ----------------------------------------------
    # Print results
    # ----------------------------------------------

    columns = [
        "Model",
        "Strategy",
        "PR_AUC",
        "Small_PR_AUC",
        "Precision",
        "Recall",
        "F1",
        "Small_Amount_Recall",
        "FP",
        "FN",
    ]

    print(
        "\n=== INNER VALIDATION COMPARISON ==="
    )

    print(
        inner_results[columns].to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}",
        )
    )

    print(
        "\n=== COMPARISON VALIDATION RESULTS ==="
    )

    print(
        results[columns].to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}",
        )
    )

    print(
        "\n=== FINANCIAL COMPARISON ==="
    )

    print(
        results[
            [
                "Model",
                "Strategy",
                "Amount_Recall",
                "Missed_Fraud_Amount",
                "Extra_TP",
                "Extra_FP",
                "All_Targets_Achieved",
            ]
        ].to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}",
        )
    )

    # ----------------------------------------------
    # Save results
    # ----------------------------------------------

    study.trials_dataframe().to_csv(
        RESULTS_DIR / "optuna_trials.csv",
        index=False,
    )

    results.to_csv(
        RESULTS_DIR / "model_comparison.csv",
        index=False,
    )

    inner_results.to_csv(
        RESULTS_DIR / "inner_validation_results.csv",
        index=False,
    )

    create_plots(
        study,
        results,
    )

    # ----------------------------------------------
    # Final checks
    # ----------------------------------------------

    print("\n=== FINAL CHECKS ===")

    assert len(EXTENDED_FEATURES) == 32

    print(
        "PASS: Correct feature count"
    )

    assert 1 <= len(completed) <= N_TRIALS

    print(
        f"PASS: {len(completed)} trials completed"
    )

    assert len(results) == 4

    print(
        "PASS: Four policies evaluated"
    )

    assert (
        results["TP"]
        + results["TN"]
        + results["FP"]
        + results["FN"]
        == len(comparison_val)
    ).all()

    print(
        "PASS: Confusion matrix totals"
    )

    assert (
        inner_results["Recall"]
        >= TARGET_OVERALL_RECALL - 1e-12
    ).all()

    print(
        "PASS: Inner overall recall constraint"
    )

    assert (
        inner_results.loc[
            inner_results["Strategy"] == "Adaptive",
            "Small_Amount_Recall",
        ]
        >= TARGET_SMALL_RECALL - 1e-12
    ).all()

    print(
        "PASS: Inner small recall constraint"
    )

    assert database_path.exists()

    print(
        "PASS: Persistent Optuna storage"
    )

    assert (
        RESULTS_DIR / "tuned_xgboost.json"
    ).exists()

    print(
        "PASS: Tuned model saved"
    )

    # ----------------------------------------------
    # Summary
    # ----------------------------------------------

    print("\n=== RESULTS SAVED ===")

    for path in sorted(
        RESULTS_DIR.iterdir()
    ):

        print(path.name)

    total_seconds = (
        perf_counter() - start
    )

    print(
        f"\nCompleted trials: {len(completed)}"
    )

    print(
        f"Best objective: {best_trial.value:.6f}"
    )

    print(
        f"Total execution time: "
        f"{total_seconds:.2f} seconds"
    )

    print(
        f"Total execution time: "
        f"{total_seconds / 60:.2f} minutes"
    )

    print(
        "\nSUCCESS: Hyperparameter "
        "optimization completed"
    )


if __name__ == "__main__":

    main()
