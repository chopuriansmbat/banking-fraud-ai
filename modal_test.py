import modal


app = modal.App("fraud-independent-test")

volume = modal.Volume.from_name(
    "fraud-data",
    create_if_missing=False,
)

image = (
    modal.Image.debian_slim(
        python_version="3.14"
    )
    .pip_install(
        "numpy==2.5.4",
        "pandas==3.1.1",
        "scikit-learn==1.9.1",
        "scipy==1.18.1",
        "xgboost==3.4.1",
        "matplotlib",
        "joblib",
    )
    .add_local_dir(
        "src",
        remote_path="/project/src",
    )
    .add_local_file(
        "models/final_xgboost_v2.json",
        remote_path="/project/models/final_xgboost_v2.json",
    )
    .add_local_file(
        "models/model_config_v2.json",
        remote_path="/project/models/model_config_v2.json",
    )
    .add_local_file(
        "results/final_model_v2/validation_predictions.csv",
        remote_path=(
            "/project/results/final_model_v2/"
            "validation_predictions.csv"
        ),
    )
)


@app.function(
    image=image,
    cpu=8,
    memory=32768,
    timeout=1800,
    volumes={
        "/volume": volume,
    },
)
def run_test():

    import os
    import sys
    import platform
    import resource

    from pathlib import Path
    from time import perf_counter

    start_time = perf_counter()

    project = Path("/project")

    os.chdir(project)

    sys.path.insert(0, str(project))

    print("=" * 65)
    print("CLOUD EVALUATION ENVIRONMENT")
    print("=" * 65)

    print("Python:", platform.python_version())
    print("Visible CPU threads:", os.cpu_count())
    print("Requested CPU cores: 8")
    print("Requested RAM: 32 GiB")
    print("GPU: Not required")

    data_dir = project / "data"

    data_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    for filename in [
        "fraudTrain.csv",
        "fraudTest.csv",
    ]:

        source = Path("/volume") / filename

        destination = data_dir / filename

        if not source.is_file():

            raise FileNotFoundError(source)

        if not destination.exists():

            destination.symlink_to(source)

        print(
            f"[PASS] {filename}: "
            f"{source.stat().st_size / 1024**2:.2f} MiB"
        )

    output_dir = Path("/volume/test_output")

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    from src.evaluation import evaluate_test

    evaluate_test.DATA_DIR = data_dir

    evaluate_test.RESULTS_DIR = output_dir

    print("\nStarting independent evaluation...")

    evaluate_test.main()

    peak_memory_gib = (
        resource.getrusage(
            resource.RUSAGE_SELF
        ).ru_maxrss
        / 1024**2
    )

    print("\n" + "=" * 65)
    print("CLOUD RESOURCE SUMMARY")
    print("=" * 65)

    print(
        f"Peak process RAM: "
        f"{peak_memory_gib:.3f} GiB"
    )

    print(
        f"Total cloud execution time: "
        f"{perf_counter() - start_time:.2f} s"
    )

    expected_files = [
        "test_predictions.csv",
        "test_metrics.csv",
        "validation_vs_test.csv",
        "metric_differences.csv",
        "amount_group_results.csv",
        "test_errors.csv",
        "verification.csv",
        "01_validation_vs_test.png",
        "02_confusion_matrix.png",
        "03_precision_recall_curve.png",
        "04_roc_curve.png",
        "05_amount_recall.png",
        "06_amount_group_recall.png",
        "07_fraud_amount.png",
    ]

    for filename in expected_files:

        path = output_dir / filename

        assert path.is_file(), (
            f"Missing output: {filename}"
        )

        assert path.stat().st_size > 0

    print(
        f"[PASS] All {len(expected_files)} "
        "output files verified"
    )

    volume.commit()

    print("[PASS] Results committed to volume")
    print("Output directory: /test_output")
    print("Cloud evaluation completed successfully.")


@app.local_entrypoint()
def main():

    run_test.remote()