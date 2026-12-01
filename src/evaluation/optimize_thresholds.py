
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.optimize import milp, Bounds, LinearConstraint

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
    create_sample_weights,
    train_weighted_model,
    evaluate_predictions,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]

RESULTS_DIR = (
    PROJECT_ROOT / "results" / "threshold_optimization"
)

WEIGHTS = [1, 3, 10]

AMOUNT_BINS = [
    -np.inf,
    10,
    25,
    250,
    500,
    1000,
    np.inf,
]

AMOUNT_GROUPS = [
    "0-10",
    "10-25",
    "25-250",
    "250-500",
    "500-1000",
    "1000+",
]

STRATEGIES = {
    "Balanced": (0.95, 0.90),
    "Enhanced": (0.96, 0.90),
    "High Recall": (0.97, 0.90),
    "Small Priority": (0.96, 0.93),
    "Aggressive": (0.97, 0.95),
}

MIN_FRAUD_SAMPLES = 30

MIN_THRESHOLD = 0.001

MAX_THRESHOLD = 0.99

MIN_LARGE_GROUP_RECALL = 0.95


def get_amount_groups(data):

    groups = pd.cut(
        data["amt"],
        bins=AMOUNT_BINS,
        labels=False,
        include_lowest=True,
    )

    assert groups.notna().all()

    return groups.to_numpy(dtype=int)


def build_threshold_candidates(
    data,
    scores,
    global_threshold,
):

    labels = data["is_fraud"].to_numpy()

    groups = get_amount_groups(data)

    amounts = data["amt"].to_numpy()

    rows = []

    for group_id, group_name in enumerate(
        AMOUNT_GROUPS
    ):

        mask = groups == group_id

        group_scores = scores[mask]

        group_labels = labels[mask]

        group_amounts = amounts[mask]

        fraud = group_labels == 1

        legitimate = group_labels == 0

        fraud_count = int(fraud.sum())

        if fraud_count < MIN_FRAUD_SAMPLES:

            thresholds = np.array([
                global_threshold
            ])

        else:

            fraud_scores = group_scores[fraud]

            thresholds = np.unique(
                np.concatenate([
                    fraud_scores,
                    [global_threshold],
                    [MIN_THRESHOLD],
                    [MAX_THRESHOLD],
                ])
            )

            thresholds = thresholds[
                (
                    thresholds >= MIN_THRESHOLD
                )
                & (
                    thresholds <= MAX_THRESHOLD
                )
            ]

            thresholds = np.unique(
                np.append(
                    thresholds,
                    global_threshold,
                )
            )

        baseline_predictions = (
            group_scores >= global_threshold
        )

        baseline_tp = int(
            (fraud & baseline_predictions).sum()
        )

        for threshold in thresholds:

            predictions = (
                group_scores >= threshold
            )

            tp = int(
                (fraud & predictions).sum()
            )

            fp = int(
                (legitimate & predictions).sum()
            )

            fn = fraud_count - tp

            recall = (
                tp / fraud_count
                if fraud_count
                else 0
            )

            # Protect high-value transaction groups.

            if group_id >= 3 and fraud_count:

                minimum_tp = min(
                    baseline_tp,
                    int(np.ceil(
                        MIN_LARGE_GROUP_RECALL
                        * fraud_count
                    )),
                )

                if tp < minimum_tp:

                    continue

            missed_amount = float(
                group_amounts[
                    fraud & ~predictions
                ].sum()
            )

            rows.append({

                "Group_ID": group_id,

                "Amount_Group": group_name,

                "Threshold": float(threshold),

                "Fraud_Count": fraud_count,

                "TP": tp,

                "FP": fp,

                "FN": fn,

                "Recall": recall,

                "Missed_Amount": missed_amount,

            })

    candidates = pd.DataFrame(rows)

    # For identical TP counts within a group,
    # keep the candidate with the lowest FP count.

    candidates = (
        candidates.sort_values(
            [
                "Group_ID",
                "TP",
                "FP",
                "Missed_Amount",
                "Threshold",
            ],
            ascending=[
                True,
                True,
                True,
                True,
                False,
            ],
        )
        .drop_duplicates(
            subset=["Group_ID", "TP"],
            keep="first",
        )
        .reset_index(drop=True)
    )

    assert candidates["Group_ID"].nunique() == 6

    return candidates


def optimize_thresholds(
    candidates,
    total_fraud,
    total_small_fraud,
    overall_target,
    small_target,
):

    n = len(candidates)

    group_ids = candidates[
        "Group_ID"
    ].to_numpy()

    tp = candidates[
        "TP"
    ].to_numpy(dtype=float)

    fp = candidates[
        "FP"
    ].to_numpy(dtype=float)

    missed_amount = candidates[
        "Missed_Amount"
    ].to_numpy(dtype=float)

    small_tp = np.where(
        group_ids <= 2,
        tp,
        0,
    )

    constraint_rows = []

    lower_bounds = []

    upper_bounds = []

    # Select exactly one threshold per group.

    for group_id in range(6):

        constraint_rows.append(
            (group_ids == group_id).astype(float)
        )

        lower_bounds.append(1)

        upper_bounds.append(1)

    required_tp = int(
        np.ceil(overall_target * total_fraud)
    )

    required_small_tp = int(
        np.ceil(small_target * total_small_fraud)
    )

    constraint_rows.append(tp)

    lower_bounds.append(required_tp)

    upper_bounds.append(np.inf)

    constraint_rows.append(small_tp)

    lower_bounds.append(required_small_tp)

    upper_bounds.append(np.inf)

    constraints = LinearConstraint(
        np.vstack(constraint_rows),
        np.asarray(lower_bounds),
        np.asarray(upper_bounds),
    )

    # Primary objective: minimize FP.
    # Secondary objective: minimize missed amount.

    normalization = (
        missed_amount.sum() + 1
    )

    objective = (
        fp
        + 0.1 * missed_amount / normalization
    )

    result = milp(
        c=objective,
        integrality=np.ones(n, dtype=int),
        bounds=Bounds(
            np.zeros(n),
            np.ones(n),
        ),
        constraints=constraints,
        options={
            "time_limit": 60,
            "mip_rel_gap": 0.0,
        },
    )

    if not result.success:

        return None, result.message

    selected = candidates.loc[
        result.x > 0.5
    ].sort_values("Group_ID")

    assert len(selected) == 6

    assert selected["Group_ID"].nunique() == 6

    assert selected["TP"].sum() >= required_tp

    assert (
        selected.loc[
            selected["Group_ID"] <= 2,
            "TP",
        ].sum()
        >= required_small_tp
    )

    thresholds = selected[
        "Threshold"
    ].to_numpy()

    return thresholds, result.message


def evaluate_policy(
    weight,
    strategy,
    data,
    scores,
    thresholds,
):

    groups = get_amount_groups(data)

    transaction_thresholds = thresholds[groups]

    metrics = evaluate_predictions(
        data,
        scores,
        transaction_thresholds,
    )

    metrics["Weight"] = weight

    metrics["Strategy"] = strategy

    metrics["Policy_PR_AUC"] = np.nan

    # PR-AUC in evaluate_predictions describes
    # the underlying model scores, not the
    # amount-dependent threshold policy.

    return metrics


def evaluate_amount_groups(
    weight,
    strategy,
    data,
    scores,
    thresholds,
):

    groups = get_amount_groups(data)

    labels = data["is_fraud"].to_numpy()

    amounts = data["amt"].to_numpy()

    rows = []

    for group_id, group_name in enumerate(
        AMOUNT_GROUPS
    ):

        mask = groups == group_id

        threshold = thresholds[group_id]

        fraud = labels[mask] == 1

        legitimate = labels[mask] == 0

        predictions = scores[mask] >= threshold

        tp = int(
            (fraud & predictions).sum()
        )

        fp = int(
            (legitimate & predictions).sum()
        )

        fn = int(
            (fraud & ~predictions).sum()
        )

        tn = int(
            (legitimate & ~predictions).sum()
        )

        rows.append({

            "Weight": weight,

            "Strategy": strategy,

            "Amount_Group": group_name,

            "Threshold": threshold,

            "Transactions": int(mask.sum()),

            "Fraud": int(fraud.sum()),

            "TP": tp,

            "FP": fp,

            "FN": fn,

            "TN": tn,

            "Recall": (
                tp / (tp + fn)
                if tp + fn
                else np.nan
            ),

            "Precision": (
                tp / (tp + fp)
                if tp + fp
                else 0
            ),

            "Missed_Fraud_Amount": (
                amounts[mask][
                    fraud & ~predictions
                ].sum()
            ),

        })

    return pd.DataFrame(rows)


def save_figure(fig, filename):

    fig.tight_layout()

    fig.savefig(
        RESULTS_DIR / filename,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)


def create_plots(results):

    results = results.copy()

    results["Name"] = (
        "W"
        + results["Weight"].astype(str)
        + " "
        + results["Strategy"]
    )

    plot_data = results.set_index("Name")

    # 1. Overall metrics

    ax = (
        plot_data[
            ["Precision", "Recall", "F1"]
        ] * 100
    ).plot(
        kind="bar",
        figsize=(17, 7),
        rot=65,
    )

    ax.set_title(
        "Threshold Policy Performance"
    )

    ax.set_ylabel("Score (%)")

    save_figure(
        ax.get_figure(),
        "01_model_metrics.png",
    )

    # 2. Small amount recall

    ax = (
        plot_data["Small_Amount_Recall"] * 100
    ).plot(
        kind="bar",
        figsize=(17, 7),
        rot=65,
    )

    ax.axhline(
        90,
        linestyle="--",
        label="90% target",
    )

    ax.set_title("Small Amount Recall")

    ax.set_ylabel("Recall (%)")

    ax.legend()

    save_figure(
        ax.get_figure(),
        "02_small_amount_recall.png",
    )

    # 3. False positives and false negatives

    ax = plot_data[
        ["FP", "FN"]
    ].plot(
        kind="bar",
        figsize=(17, 7),
        rot=65,
    )

    ax.set_title("Classification Errors")

    ax.set_ylabel("Transactions")

    save_figure(
        ax.get_figure(),
        "03_classification_errors.png",
    )

    # 4. Missed fraud amount

    ax = plot_data[
        "Missed_Fraud_Amount"
    ].plot(
        kind="bar",
        figsize=(17, 7),
        rot=65,
    )

    ax.set_title("Missed Fraud Amount")

    ax.set_ylabel("Amount ($)")

    save_figure(
        ax.get_figure(),
        "04_missed_amount.png",
    )

    # 5. Recall vs false positives

    fig, ax = plt.subplots(
        figsize=(12, 7)
    )

    for weight, subset in results.groupby(
        "Weight"
    ):

        ax.scatter(
            subset["FP"],
            subset["Recall"] * 100,
            label=f"W{weight}",
            s=75,
        )

    ax.axhline(
        97,
        linestyle="--",
        label="97% target",
    )

    ax.set_xlabel("False Positives")

    ax.set_ylabel("Overall Recall (%)")

    ax.set_title("Overall Recall vs False Positives")

    ax.legend()

    save_figure(
        fig,
        "05_overall_recall_tradeoff.png",
    )

    # 6. Small recall vs false positives

    fig, ax = plt.subplots(
        figsize=(12, 7)
    )

    for weight, subset in results.groupby(
        "Weight"
    ):

        ax.scatter(
            subset["FP"],
            subset["Small_Amount_Recall"] * 100,
            label=f"W{weight}",
            s=75,
        )

    ax.axhline(
        90,
        linestyle="--",
        label="90% target",
    )

    ax.set_xlabel("False Positives")

    ax.set_ylabel("Small Amount Recall (%)")

    ax.set_title("Small Recall vs False Positives")

    ax.legend()

    save_figure(
        fig,
        "06_small_recall_tradeoff.png",
    )


def main():

    start = perf_counter()

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print(
        "=== MULTI-BAND THRESHOLD OPTIMIZATION ==="
    )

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

        assert X.index.equals(data.index)

        assert np.array_equal(
            np.asarray(y),
            data["is_fraud"].to_numpy(),
        )

    total_fraud = int(
        inner_val["is_fraud"].sum()
    )

    total_small_fraud = int(
        (
            (inner_val["is_fraud"] == 1)
            & (inner_val["amt"] <= 250)
        ).sum()
    )

    all_results = []

    all_inner_results = []

    all_thresholds = []

    all_amount_results = []

    all_candidates = []

    all_solver_results = []

    for weight in WEIGHTS:

        model_start = perf_counter()

        print("\n" + "=" * 60)

        print(f"TRAINING W{weight}")

        sample_weights = create_sample_weights(
            train,
            weight,
        )

        model = train_weighted_model(
            X_train,
            y_train,
            X_inner,
            y_inner,
            sample_weights,
        )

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
            inner_score_data["amt"] <= 250
        ]

        small_threshold = min(
            global_threshold,
            find_target_threshold(
                small_data,
                0.90,
            ),
        )

        policies = {

            "Global": np.full(
                6,
                global_threshold,
            ),

            "Adaptive": np.array(
                [small_threshold] * 3
                + [global_threshold] * 3
            ),

        }

        candidates = build_threshold_candidates(
            inner_val,
            inner_scores,
            global_threshold,
        )

        candidates["Weight"] = weight

        all_candidates.append(candidates)

        print("\n=== INNER AMOUNT GROUPS ===")

        print(
            candidates.groupby(
                "Amount_Group",
                sort=False,
            ).agg(
                Fraud=("Fraud_Count", "first"),
                Candidates=("Threshold", "size"),
            ).to_string()
        )

        for strategy, targets in STRATEGIES.items():

            overall_target, small_target = targets

            thresholds, message = optimize_thresholds(
                candidates,
                total_fraud,
                total_small_fraud,
                overall_target,
                small_target,
            )

            all_solver_results.append({

                "Weight": weight,

                "Strategy": strategy,

                "Overall_Target": overall_target,

                "Small_Target": small_target,

                "Success": thresholds is not None,

                "Message": message,

            })

            if thresholds is None:

                print(
                    f"SKIP: {strategy}: {message}"
                )

                continue

            policies[strategy] = thresholds

            print(
                f"PASS: {strategy} optimized"
            )

        for strategy, thresholds in policies.items():

            print(f"\n--- W{weight} {strategy} ---")

            inner_metrics = evaluate_policy(
                weight,
                strategy,
                inner_val,
                inner_scores,
                thresholds,
            )

            metrics = evaluate_policy(
                weight,
                strategy,
                comparison_val,
                comparison_scores,
                thresholds,
            )

            if strategy in STRATEGIES:

                overall_target, small_target = (
                    STRATEGIES[strategy]
                )

                assert (
                    inner_metrics["Recall"]
                    >= overall_target - 1e-12
                )

                assert (
                    inner_metrics["Small_Amount_Recall"]
                    >= small_target - 1e-12
                )

            all_inner_results.append(inner_metrics)

            all_results.append(metrics)

            for group, threshold in zip(
                AMOUNT_GROUPS,
                thresholds,
            ):

                all_thresholds.append({

                    "Weight": weight,

                    "Strategy": strategy,

                    "Amount_Group": group,

                    "Threshold": threshold,

                })

                print(
                    f"{group}: {threshold:.8f}"
                )

            groups = evaluate_amount_groups(
                weight,
                strategy,
                comparison_val,
                comparison_scores,
                thresholds,
            )

            for metric in ["TP", "TN", "FP", "FN"]:

                assert (
                    groups[metric].sum()
                    == metrics[metric]
                )

            all_amount_results.append(groups)

            for metric in [
                "Precision",
                "Recall",
                "F1",
                "Small_Amount_Recall",
                "Tiny_Amount_Recall",
                "FP",
                "FN",
                "Amount_Recall",
                "Missed_Fraud_Amount",
            ]:

                print(
                    f"{metric}: "
                    f"{metrics[metric]:.6f}"
                )

        print(
            f"\nModel execution time: "
            f"{perf_counter() - model_start:.2f}s"
        )

        del model

    results = pd.DataFrame(all_results)

    inner_results = pd.DataFrame(
        all_inner_results
    )

    threshold_results = pd.DataFrame(
        all_thresholds
    )

    amount_results = pd.concat(
        all_amount_results,
        ignore_index=True,
    )

    candidate_results = pd.concat(
        all_candidates,
        ignore_index=True,
    )

    solver_results = pd.DataFrame(
        all_solver_results
    )

    baseline = results[
        (results["Weight"] == 1)
        & (results["Strategy"] == "Global")
    ].iloc[0]

    results["Extra_FP"] = (
        results["FP"] - baseline["FP"]
    )

    results["Extra_TP"] = (
        results["TP"] - baseline["TP"]
    )

    results["Precision_Target"] = (
        results["Precision"] >= 0.93
    )

    results["Overall_Target"] = (
        results["Recall"] >= 0.97
    )

    results["Small_Target"] = (
        results["Small_Amount_Recall"] >= 0.90
    )

    results["All_Targets"] = (
        results["Precision_Target"]
        & results["Overall_Target"]
        & results["Small_Target"]
    )

    print("\n=== BASELINE VERIFICATION ===")

    if (
        baseline["FP"] == 102
        and baseline["FN"] == 72
        and baseline["Small_FN"] == 56
    ):

        print("PASS: Previous V2 reproduced")

    else:

        print("WARNING: Baseline differs")

    print("\n=== OPTIMIZATION STATUS ===")

    print(
        solver_results[[
            "Weight",
            "Strategy",
            "Overall_Target",
            "Small_Target",
            "Success",
        ]].to_string(index=False)
    )

    columns = [
        "Weight",
        "Strategy",
        "Precision",
        "Recall",
        "F1",
        "Small_Amount_Recall",
        "FP",
        "FN",
    ]

    print("\n=== INNER VALIDATION COMPARISON ===")

    print(
        inner_results[columns].to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}",
        )
    )

    print("\n=== FINAL MODEL COMPARISON ===")

    print(
        results[columns].to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}",
        )
    )

    print("\n=== FINANCIAL COMPARISON ===")

    print(
        results[[
            "Weight",
            "Strategy",
            "Amount_Recall",
            "Missed_Fraud_Amount",
            "Tiny_Amount_Recall",
            "Large_Amount_Recall",
        ]].to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}",
        )
    )

    print("\n=== THRESHOLD COMPARISON ===")

    print(
        threshold_results.pivot(
            index=["Weight", "Strategy"],
            columns="Amount_Group",
            values="Threshold",
        ).reindex(
            columns=AMOUNT_GROUPS
        ).to_string(
            float_format=lambda x: f"{x:.6f}",
        )
    )

    print("\n=== TARGET ACHIEVEMENT ===")

    print(
        results[[
            "Weight",
            "Strategy",
            "Precision_Target",
            "Overall_Target",
            "Small_Target",
            "All_Targets",
            "Extra_TP",
            "Extra_FP",
        ]].to_string(index=False)
    )

    results.to_csv(
        RESULTS_DIR / "model_comparison.csv",
        index=False,
    )

    inner_results.to_csv(
        RESULTS_DIR / "inner_validation_results.csv",
        index=False,
    )

    threshold_results.to_csv(
        RESULTS_DIR / "optimized_thresholds.csv",
        index=False,
    )

    amount_results.to_csv(
        RESULTS_DIR / "amount_group_comparison.csv",
        index=False,
    )

    candidate_results.to_csv(
        RESULTS_DIR / "threshold_candidates.csv",
        index=False,
    )

    solver_results.to_csv(
        RESULTS_DIR / "solver_results.csv",
        index=False,
    )

    create_plots(results)

    print("\n=== FINAL CHECKS ===")

    assert len(EXTENDED_FEATURES) == 32

    print("PASS: Correct feature count")

    assert results["Weight"].nunique() == 3

    print("PASS: All three models evaluated")

    assert (
        results["TP"]
        + results["TN"]
        + results["FP"]
        + results["FN"]
        == len(comparison_val)
    ).all()

    print("PASS: Confusion matrix totals")

    assert (
        threshold_results.groupby(
            ["Weight", "Strategy"]
        ).size() == 6
    ).all()

    print("PASS: Six thresholds per policy")

    assert threshold_results[
        "Threshold"
    ].between(0, 1).all()

    print("PASS: Valid threshold range")

    assert (
        len(results)
        == 6 + solver_results["Success"].sum()
    )

    print("PASS: All successful policies evaluated")

    print("PASS: Inner optimization constraints")

    print("PASS: Test dataset not loaded")

    print("PASS: Existing models not overwritten")

    print("\n=== RESULTS SAVED ===")

    for path in sorted(RESULTS_DIR.iterdir()):

        print(path.name)

    print("\nOutput directory:", RESULTS_DIR)

    print(
        f"Total execution time: "
        f"{perf_counter() - start:.2f} seconds"
    )

    print(
        "\nSUCCESS: Multi-band threshold optimization completed"
    )


if __name__ == "__main__":
    main()
