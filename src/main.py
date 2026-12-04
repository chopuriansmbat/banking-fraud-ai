
import argparse
import copy
import hashlib
import json
import re
import time
import gc
from pathlib import Path

import numpy as np
import pandas as pd

from src.evaluation.evaluate_test import (
    load_transactions,
    prepare_features,
)

from src.inference.predictor import FraudPredictor

from src.explainability.shap_engine_v2 import (
    ShapEngineV2,
)

from src.evidence.evidence_builder import (
    EvidenceBuilder,
)

from src.rag.historical_retriever import (
    HistoricalRetriever,
)

from src.rag.hybrid_context_v2 import (
    HybridRetrieverV2,
    ContextBuilderV2,
    privacy_injection_test,
)


ROOT = Path(__file__).resolve().parents[1]

CONTEXT_DIR = (
    ROOT / "results/rag/hybrid_context_v2"
)

REPORT_DIR = (
    ROOT / "results/llm/qwen_reports_v2"
)

E2E_DIR = ROOT / "results/end_to_end"

TIME_COLUMN = "trans_date_trans_time"


def heading(title):

    print("\n" + "=" * 72)
    print(title)
    print("=" * 72)


def require(condition, message):

    if not condition:
        raise RuntimeError(message)

    print(f"[PASS] {message}")


def digest(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def save_new_json(path, data):

    content = json.dumps(
        data,
        indent=2,
        ensure_ascii=False,
        allow_nan=False,
    )

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with path.open(
        "x",
        encoding="utf-8",
    ) as file:

        file.write(content)

    loaded = json.loads(
        path.read_text(encoding="utf-8")
    )

    if loaded != data:
        raise RuntimeError(
            f"Saved JSON verification failed: {path.name}"
        )


def run_pipeline(case_id, test_index):

    start = time.perf_counter()

    heading("AI Fraud Investigation Pipeline")

    if not re.fullmatch(
        r"CASE-\d{3,8}",
        case_id,
    ):
        raise ValueError("Invalid case ID")

    if int(case_id.split("-")[1]) < 5:
        raise ValueError(
            "Original research cases are protected"
        )

    if test_index < 0:
        raise ValueError("Invalid test index")

    context_path = CONTEXT_DIR / f"{case_id}.json"

    report_path = (
        REPORT_DIR / f"{case_id}_report.json"
    )

    audit_path = (
        E2E_DIR / case_id / "verification.json"
    )

    for path in [
        context_path,
        report_path,
        audit_path,
    ]:

        if path.exists():
            raise FileExistsError(
                f"Existing case artifact: {path}"
            )

    protected_paths = [

        ROOT / "models/final_xgboost_v2.json",

        ROOT / "models/model_config_v2.json",

        CONTEXT_DIR / "summary.json",

        REPORT_DIR / "generation_summary.json",

    ]

    for number in range(1, 5):

        original_id = f"CASE-{number:03d}"

        protected_paths.extend([

            CONTEXT_DIR / f"{original_id}.json",

            REPORT_DIR / f"{original_id}_report.json",

        ])

    original_hashes = {
        path: digest(path)
        for path in protected_paths
    }

    checks = {}

    def check(name, condition):

        checks[name] = bool(condition)

        require(condition, name)

    print("Case:", case_id)
    print("Data source: synthetic test dataset")
    print("Test index:", test_index)

    heading("Transaction and Historical Data")

    train = load_transactions("fraudTrain.csv")

    test = load_transactions("fraudTest.csv")

    if test_index >= len(test):
        raise IndexError("Test index outside dataset")

    target = test.iloc[test_index]

    transaction_time = pd.Timestamp(
        target[TIME_COLUMN]
    )

    transaction_id = target["trans_num"]

    # Retained locally for post-inference verification.
    # Never included in model input or LLM context.

    actual_label = int(target["is_fraud"])

    history = train.loc[
        train[TIME_COLUMN] < transaction_time
    ].copy()

    prior_test = test.loc[
        test[TIME_COLUMN] < transaction_time
    ].copy()

    current = test.iloc[
        [test_index]
    ].copy()

    del train, test, target

    gc.collect()

    history = pd.concat(
        [history, prior_test],
        ignore_index=True,
    ).sort_values(
        TIME_COLUMN,
        kind="stable",
    ).reset_index(drop=True)

    del prior_test

    gc.collect()

    check(
        "Historical transactions strictly precede target",
        (
            history[TIME_COLUMN]
            < transaction_time
        ).all(),
    )

    check(
        "Target transaction excluded from history",
        not history["trans_num"].eq(
            transaction_id
        ).any(),
    )

    print(
        "Prior transactions:",
        f"{len(history):,}",
    )

    print("Target time:", transaction_time)

    heading("Feature Engineering")

    feature_start = time.perf_counter()

    combined = prepare_features(
        history,
        current,
    )

    del history, current

    gc.collect()

    check(
        "Fraud labels excluded from feature data",
        "is_fraud" not in combined.columns,
    )

    check(
        "Target transaction alignment",
        combined.iloc[-1]["trans_num"]
        == transaction_id,
    )

    predictor = FraudPredictor()

    check(
        "Expected 32 model features",
        len(predictor.features) == 32,
    )

    features = combined.iloc[
        [-1]
    ].loc[
        :, predictor.features
    ].copy().reset_index(drop=True)

    del combined

    gc.collect()

    check(
        "Feature order matches model configuration",
        list(features.columns)
        == list(predictor.features),
    )

    print(
        "Feature engineering seconds:",
        f"{time.perf_counter() - feature_start:.2f}",
    )

    heading("XGBoost Prediction")

    prediction = predictor.predict(
        features
    ).iloc[0]

    score = float(
        prediction["fraud_score"]
    )

    threshold = float(
        prediction["threshold"]
    )

    predicted_label = int(
        prediction["prediction"]
    )

    check(
        "Adaptive threshold consistency",
        predicted_label
        == int(score >= threshold),
    )

    print("Amount:", prediction["amount"])
    print("Fraud score:", f"{score:.8f}")
    print("Threshold:", f"{threshold:.8f}")
    print("Decision:", prediction["decision"])

    heading("Independent Test Reproduction")

    reference = pd.read_csv(
        ROOT
        / "results/test_evaluation/test_predictions.csv",
        index_col="test_index",
    )

    expected = reference.loc[test_index]

    check(
        "Saved test transaction timestamp matches",
        pd.Timestamp(expected["transaction_time"])
        == transaction_time,
    )

    check(
        "Saved test amount matches",
        np.isclose(
            float(expected["amount"]),
            float(prediction["amount"]),
            atol=1e-8,
            rtol=0,
        ),
    )

    check(
        "Independent test score reproduced",
        np.isclose(
            score,
            float(expected["fraud_score"]),
            atol=1e-6,
            rtol=0,
        ),
    )

    check(
        "Independent test decision reproduced",
        predicted_label
        == int(expected["prediction"]),
    )

    check(
        "Independent test threshold reproduced",
        np.isclose(
            threshold,
            float(expected["threshold"]),
            atol=1e-12,
            rtol=0,
        ),
    )

    check(
        "Evaluation label alignment",
        actual_label
        == int(expected["actual_label"]),
    )

    del reference, expected

    gc.collect()

    heading("SHAP Explainability")

    shap_engine = ShapEngineV2(
        predictor=predictor,
    )

    evidence_builder = EvidenceBuilder(
        shap_engine=shap_engine,
    )

    evidence = evidence_builder.build(
        features,
        case_id=case_id,
        top_k=5,
    )

    evidence_checks = (
        evidence_builder.validate(evidence)
    )

    for name, passed in evidence_checks.items():

        check(
            f"Evidence: {name}",
            passed,
        )

    check(
        "Evidence decision matches predictor",
        evidence["model_prediction"]["prediction"]
        == predicted_label,
    )

    print(
        "Risk indicators:",
        len(evidence["risk_indicators"]),
    )

    print(
        "Score-reducing indicators:",
        len(evidence["score_reducing_indicators"]),
    )

    heading("Historical FAISS Retrieval")

    historical_retriever = (
        HistoricalRetriever()
    )

    historical = historical_retriever.retrieve(
        features,
        transaction_time=transaction_time,
        case_id=case_id,
    )

    check(
        "Historical case ID matches",
        historical["case_id"] == case_id,
    )

    check(
        "Historical corpus precedes transaction",
        pd.Timestamp(
            historical["historical_corpus"]["end"]
        ) < transaction_time,
    )

    print(
        "Unique historical cases:",
        historical["retrieval_summary"][
            "unique_historical_cases"
        ],
    )

    heading("Hybrid RAG Context")

    hybrid = HybridRetrieverV2()

    builder = ContextBuilderV2(
        hybrid.knowledge_retriever.documents
    )

    retrieval = hybrid.retrieve(
        evidence,
        historical,
    )

    context = builder.build(
        evidence,
        historical,
        retrieval,
    )

    builder.validate(context)

    check(
        "Hybrid context schema validated",
        context["case_id"] == case_id,
    )

    for field in [
        "prediction",
        "fraud_score",
        "threshold",
    ]:

        check(
            f"Original {field} preserved",
            context["model_prediction"][field]
            == evidence["model_prediction"][field],
        )

    print(
        "Knowledge documents:",
        len(context["knowledge_evidence"]),
    )

    print(
        "Accepted queries:",
        retrieval["accepted_queries"],
    )

    print(
        "Rejected queries:",
        retrieval["rejected_queries"],
    )

    heading("Security and Privacy Verification")

    privacy_injection_test(
        builder,
        evidence,
        historical,
        retrieval,
        context,
    )

    check(
        "Privacy field injection test",
        True,
    )

    # Validate mandatory privacy policy when
    # knowledge retrieval returns no documents.

    empty_retrieval = copy.deepcopy(
        retrieval
    )

    empty_retrieval["selected_documents"] = []
    empty_retrieval["selected_document_count"] = 0
    empty_retrieval["accepted_queries"] = 0

    empty_retrieval["rejected_queries"] = len(
        empty_retrieval["queries"]
    )

    for query in empty_retrieval["queries"]:

        query["accepted"] = False
        query["retrieved_document_ids"] = []

    empty_context = builder.build(
        evidence,
        historical,
        empty_retrieval,
    )

    check(
        "Mandatory privacy policy survives empty retrieval",
        empty_context[
            "mandatory_privacy_policy"
        ]["document_id"] == "PB-012",
    )

    json.dumps(
        context,
        allow_nan=False,
    )

    check(
        "Strict JSON compatibility",
        True,
    )

    # Check forbidden field names recursively.

    forbidden = {
        "cc_num",
        "card_number",
        "first",
        "last",
        "street",
        "zip",
        "dob",
        "trans_num",
        "actual_label",
        "is_fraud",
        "cvv",
        "cvc",
        "pin",
    }

    def collect_keys(value):

        keys = set()

        if isinstance(value, dict):

            for key, item in value.items():

                keys.add(str(key).lower())

                keys.update(
                    collect_keys(item)
                )

        elif isinstance(value, list):

            for item in value:

                keys.update(
                    collect_keys(item)
                )

        return keys

    check(
        "Forbidden raw transaction fields excluded",
        not (
            forbidden & collect_keys(context)
        ),
    )

    heading("Protected Artifact Verification")

    for path, expected_hash in original_hashes.items():

        check(
            f"Original file unchanged: {path.name}",
            digest(path) == expected_hash,
        )

    heading("Post-Inference Evaluation")

    result_type = {

        (1, 1): "TP",
        (0, 0): "TN",
        (0, 1): "FP",
        (1, 0): "FN",

    }[(actual_label, predicted_label)]

    print("Actual synthetic label:", actual_label)
    print("Predicted label:", predicted_label)
    print("Evaluation result:", result_type)

    heading("Saving Validated Investigation")

    save_new_json(
        context_path,
        context,
    )

    audit = {

        "case_id": case_id,

        "data_source": "synthetic_test_dataset",

        "test_index": test_index,

        "transaction_time":
            transaction_time.isoformat(),

        "actual_label": actual_label,

        "prediction": predicted_label,

        "evaluation_result": result_type,

        "fraud_score": score,

        "threshold": threshold,

        "context_sha256":
            digest(context_path),

        "checks": checks,

        "passed_checks":
            sum(checks.values()),

        "total_checks": len(checks),

        "human_review_required": True,

        "llm_generated": False,

        "execution_seconds":
            time.perf_counter() - start,

    }

    save_new_json(
        audit_path,
        audit,
    )

    print("[SAVED]", context_path)
    print("[SAVED]", audit_path)

    heading("Local Pipeline Status")

    print("Case:", case_id)

    print(
        "Verification checks:",
        f"{sum(checks.values())}/{len(checks)}",
    )

    print("Model retrained: NO")
    print("Thresholds modified: NO")
    print("Original benchmark files modified: NO")
    print("LLM report generated: NO")
    print("Human review required: YES")

    print(
        "Execution seconds:",
        f"{time.perf_counter() - start:.2f}",
    )

    print("\nLOCAL PIPELINE COMPLETE")


def main():

    parser = argparse.ArgumentParser(
        description=(
            "Synthetic card payment investigation"
        ),
    )

    parser.add_argument(
        "--case-id",
        default="CASE-005",
    )

    parser.add_argument(
        "--test-index",
        type=int,
        default=0,
    )

    parser.add_argument(
        "--synthetic-only",
        action="store_true",
        required=True,
    )

    args = parser.parse_args()

    run_pipeline(
        args.case_id,
        args.test_index,
    )


if __name__ == "__main__":
    main()
