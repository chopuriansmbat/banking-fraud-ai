
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from src.evidence.evidence_builder import EvidenceBuilder


ROOT = Path(__file__).resolve().parents[2]

SHAP_DIR = ROOT / "results" / "shap_v2" / "local"

RESULTS_DIR = ROOT / "results" / "evidence"

SUMMARY_PATH = SHAP_DIR / "local_cases_summary.csv"

FEATURES_PATH = SHAP_DIR / "local_case_features.csv"


def load_cases():

    summary = pd.read_csv(SUMMARY_PATH)

    features = pd.read_csv(
        FEATURES_PATH,
        index_col="validation_index"
    )

    assert len(summary) == 4

    assert len(features) == 4

    assert features.index.is_unique

    assert summary["Validation_Index"].is_unique

    assert set(summary["Case"]) == {
        "TP", "TN", "FP", "FN"
    }

    assert set(summary["Validation_Index"]) == set(
        features.index
    )

    print("[PASS] Four reference cases loaded")

    print("[PASS] Case indices aligned")

    return summary, features


def collect_keys(value):

    keys = set()

    if isinstance(value, dict):

        for key, item in value.items():

            keys.add(key.lower())

            keys.update(collect_keys(item))

    elif isinstance(value, list):

        for item in value:

            keys.update(collect_keys(item))

    return keys


def verify_reference(evidence, reference):

    prediction = evidence["model_prediction"]

    explanation = evidence["explanation"]

    forbidden_keys = {
        "actual_label",
        "is_fraud",
        "cc_num",
        "card_number",
        "first",
        "last",
        "first_name",
        "last_name",
        "street",
        "address",
        "dob",
        "trans_num",
        "age",
        "gender"
    }

    checks = {
        "Reference amount reproduced": np.isclose(
            evidence["transaction"]["amount"],
            reference["Amount"],
            atol=1e-8,
            rtol=0
        ),

        "Reference fraud score reproduced": np.isclose(
            prediction["fraud_score"],
            reference["Fraud_Score"],
            atol=1e-7,
            rtol=0
        ),

        "Reference threshold reproduced": np.isclose(
            prediction["threshold"],
            reference["Threshold"],
            atol=1e-12,
            rtol=0
        ),

        "Reference threshold type reproduced": (
            prediction["threshold_type"]
            == reference["Threshold_Type"]
        ),

        "Reference prediction reproduced": (
            prediction["prediction"]
            == reference["Predicted_Label"]
        ),

        "Reference decision reproduced": (
            prediction["decision"]
            == reference["Decision"]
        ),

        "Reference base value reproduced": np.isclose(
            explanation["base_value"],
            reference["Base_Value"],
            atol=1e-6,
            rtol=0
        ),

        "Reference raw margin reproduced": np.isclose(
            explanation["raw_margin"],
            reference["Raw_Margin"],
            atol=1e-4,
            rtol=0
        ),

        "No forbidden data fields": (
            not collect_keys(evidence).intersection(
                forbidden_keys
            )
        ),

        "Positive indicator limit": (
            len(evidence["risk_indicators"]) <= 5
        ),

        "Negative indicator limit": (
            len(
                evidence["score_reducing_indicators"]
            ) <= 5
        ),

        "Score calibration disclosed": (
            prediction["score_calibrated"] is False
        )
    }

    return checks


def print_evidence(evidence):

    transaction = evidence["transaction"]

    prediction = evidence["model_prediction"]

    explanation = evidence["explanation"]

    print("\n--- TRANSACTION ---")

    print(
        f"Amount: ${transaction['amount']:.2f}"
    )

    print(
        f"Category: {transaction['category']}"
    )

    print(
        f"Hour: {transaction['hour']}"
    )

    print("\n--- MODEL PREDICTION ---")

    print(
        f"Fraud score: "
        f"{prediction['fraud_score']:.8f}"
    )

    print(
        f"Threshold: "
        f"{prediction['threshold']:.8f}"
    )

    print(
        f"Threshold type: "
        f"{prediction['threshold_type']}"
    )

    print(
        f"Decision: {prediction['decision']}"
    )

    print("\n--- RISK INDICATORS ---")

    for item in evidence["risk_indicators"]:

        print(
            f"{item['feature']:30s} "
            f"Value: {str(item['value']):20s} "
            f"SHAP: {item['shap_value']:+.6f}"
        )

    print("\n--- SCORE-REDUCING INDICATORS ---")

    for item in evidence["score_reducing_indicators"]:

        print(
            f"{item['feature']:30s} "
            f"Value: {str(item['value']):20s} "
            f"SHAP: {item['shap_value']:+.6f}"
        )

    print("\n--- EXPLANATION CONSISTENCY ---")

    print(
        f"Margin reconstruction error: "
        f"{explanation['margin_reconstruction_error']:.10f}"
    )

    print(
        f"Score reconstruction error: "
        f"{explanation['score_reconstruction_error']:.10f}"
    )

    print(
        f"Investigation required: "
        f"{evidence['investigation_required']}"
    )


def main():

    start_time = perf_counter()

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("=" * 70)

    print("STRUCTURED EVIDENCE VALIDATION")

    print("=" * 70)

    summary, features = load_cases()

    builder = EvidenceBuilder()

    assert list(features.columns) == (
        builder.predictor.features
    )

    print("[PASS] All 32 model features aligned")

    verification_records = []

    output_records = []

    for position, (_, reference) in enumerate(
        summary.iterrows(),
        start=1
    ):

        case = reference["Case"]

        index = int(reference["Validation_Index"])

        case_id = f"CASE-{position:03d}"

        transaction = features.loc[[index]].copy()

        print("\n" + "=" * 70)

        print(f"REFERENCE CASE: {case}")

        print(f"Case ID: {case_id}")

        print("=" * 70)

        evidence = builder.build(
            transaction,
            case_id=case_id,
            top_k=5
        )

        builder_checks = builder.validate(evidence)

        reference_checks = verify_reference(
            evidence,
            reference
        )

        output_path = RESULTS_DIR / (
            f"{case}_evidence.json"
        )

        builder.save(
            evidence,
            output_path
        )

        with output_path.open(
            "r",
            encoding="utf-8"
        ) as file:

            loaded_evidence = json.load(file)

        checks = {
            **builder_checks,
            **reference_checks,
            "JSON round-trip consistency": (
                loaded_evidence == evidence
            ),
            "JSON file saved": (
                output_path.is_file()
                and output_path.stat().st_size > 0
            )
        }

        print_evidence(evidence)

        print("\n--- VERIFICATION ---")

        for name, passed in checks.items():

            status = "PASS" if passed else "FAIL"

            print(f"[{status}] {name}")

            verification_records.append({
                "Case": case,
                "Check": name,
                "Passed": bool(passed)
            })

        passed_count = sum(
            bool(value)
            for value in checks.values()
        )

        print(
            f"\nPassed checks: "
            f"{passed_count}/{len(checks)}"
        )

        assert all(checks.values()), (
            f"Evidence verification failed: {case}"
        )

        print(
            f"[PASS] Saved {output_path.name}"
        )

        output_records.append({
            "Case": case,
            "Case_ID": case_id,
            "Amount": evidence["transaction"]["amount"],
            "Fraud_Score": evidence[
                "model_prediction"
            ]["fraud_score"],
            "Prediction": evidence[
                "model_prediction"
            ]["prediction"],
            "Actual_Label": int(
                reference["Actual_Label"]
            ),
            "Risk_Indicators": len(
                evidence["risk_indicators"]
            ),
            "Score_Reducing_Indicators": len(
                evidence["score_reducing_indicators"]
            ),
            "JSON_File": output_path.name,
            "File_Size_Bytes": (
                output_path.stat().st_size
            ),
            "Passed_Checks": passed_count,
            "Total_Checks": len(checks)
        })

    verification = pd.DataFrame(
        verification_records
    )

    output_summary = pd.DataFrame(
        output_records
    )

    verification.to_csv(
        RESULTS_DIR / "verification.csv",
        index=False
    )

    output_summary.to_csv(
        RESULTS_DIR / "evidence_summary.csv",
        index=False
    )

    assert verification["Passed"].all()

    print("\n" + "=" * 70)

    print("EVIDENCE VALIDATION SUMMARY")

    print("=" * 70)

    print(
        output_summary.to_string(index=False)
    )

    print("\n--- SAVED FILES ---")

    for path in sorted(RESULTS_DIR.iterdir()):

        if path.is_file():

            print(
                f"{path.name:30s} "
                f"{path.stat().st_size:8,d} bytes"
            )

    print("\n--- FINAL STATUS ---")

    print(
        f"Cases processed: {len(output_summary)}/4"
    )

    print(
        f"Passed checks: "
        f"{verification['Passed'].sum()}"
        f"/{len(verification)}"
    )

    print("Model retrained: NO")

    print("Independent test dataset used: NO")

    print("Actual labels included in evidence: NO")

    print(
        f"Total execution time: "
        f"{perf_counter() - start_time:.2f} seconds"
    )

    print(
        "\nSUCCESS: Structured evidence validation completed"
    )


if __name__ == "__main__":

    main()
