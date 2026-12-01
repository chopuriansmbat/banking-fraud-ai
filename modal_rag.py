import modal


app = modal.App(
    "fraud-historical-rag"
)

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
        "faiss-cpu==1.16.0",
        "pyarrow",
        "joblib",
        "matplotlib",
    )
    .add_local_dir(
        "src",
        remote_path="/project/src",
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
def build_historical_database():

    import os
    import sys
    import resource
    import platform

    from pathlib import Path
    from time import perf_counter

    start_time = perf_counter()

    project = Path("/project")

    os.chdir(project)

    sys.path.insert(
        0,
        str(project),
    )

    print("=" * 65)
    print("CLOUD RETRIEVAL ENVIRONMENT")
    print("=" * 65)

    print(
        "Python:",
        platform.python_version(),
    )

    print("Requested CPU cores: 8")
    print("Requested RAM: 32 GiB")
    print("GPU: Not required")

    data_dir = project / "data"

    data_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    source = Path(
        "/volume/fraudTrain.csv"
    )

    destination = (
        data_dir / "fraudTrain.csv"
    )

    if not source.is_file():

        raise FileNotFoundError(source)

    if not destination.exists():

        destination.symlink_to(source)

    print(
        f"[PASS] Historical dataset: "
        f"{source.stat().st_size / 1024**2:.2f} MiB"
    )

    output_dir = Path(
        "/volume/rag_output"
    )

    index_dir = (
        output_dir / "historical"
    )

    results_dir = (
        output_dir / "results"
    )

    index_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    results_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    from src.rag import build_history

    build_history.INDEX_DIR = index_dir

    build_history.RESULTS_DIR = results_dir

    build_history.main()

    expected_files = [
        index_dir / "all.faiss",
        index_dir / "fraud.faiss",
        index_dir / "legitimate.faiss",
        index_dir / "metadata.parquet",
        index_dir / "preprocessor.joblib",
        index_dir / "config.json",
        results_dir
        / "historical_index_summary.csv",
        results_dir
        / "historical_verification.csv",
    ]

    print("\nVerifying cloud outputs...")

    for path in expected_files:

        assert path.is_file(), (
            f"Missing output: {path}"
        )

        assert path.stat().st_size > 0

        print(
            f"[PASS] {path.name}: "
            f"{path.stat().st_size / 1024**2:.3f} MiB"
        )

    volume.commit()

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

    print(
        f"[PASS] All {len(expected_files)} "
        "output files verified"
    )

    print(
        "[PASS] Results committed to volume"
    )

    print(
        "Output directory: /rag_output"
    )


@app.local_entrypoint()
def main():

    build_historical_database.remote()