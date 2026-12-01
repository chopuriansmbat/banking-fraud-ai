
import modal
from pathlib import Path


# ============================================================
# MODAL CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent

APP_NAME = "fraud-mlp-training"

VOLUME_NAME = "fraud-data"

GPU_TYPE = "A10"

app = modal.App(APP_NAME)

volume = modal.Volume.from_name(VOLUME_NAME)


# ============================================================
# CLOUD ENVIRONMENT
# ============================================================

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

        "torch==2.15.0",
    )

    .add_local_dir(

        str(ROOT / "src"),

        remote_path="/project/src",

        ignore=[

            "**/__pycache__/**",

            "**/*.pyc",
        ],
    )

    .add_local_file(

        str(

            ROOT

            / "results"

            / "hyperparameter_tuning_fast"

            / "model_comparison.csv"
        ),

        remote_path=(

            "/project/results/"

            "hyperparameter_tuning_fast/"

            "model_comparison.csv"
        ),
    )
)


# ============================================================
# REMOTE GPU FUNCTION
# ============================================================

@app.function(

    image=image,

    gpu=GPU_TYPE,

    cpu=4,

    memory=16384,

    timeout=1800,

    volumes={

        "/volume": volume,
    },
)
def train():

    import os
    import sys
    import shutil
    import time
    import torch

    from pathlib import Path

    start_time = time.perf_counter()

    os.environ["MPLBACKEND"] = "Agg"

    project = Path("/project")

    os.chdir(project)

    (project / "results" / "advanced_comparison").mkdir(
    parents=True,
    exist_ok=True,
   )

    sys.path.insert(
        0,
        str(project),
    )

    print("\n=== MODAL GPU ENVIRONMENT ===")

    print("PyTorch:", torch.__version__)

    print(

        "CUDA available:",

        torch.cuda.is_available(),
    )

    if not torch.cuda.is_available():

        raise RuntimeError(

            "CUDA unavailable. "

            "GPU training cannot start."
        )

    print(

        "GPU:",

        torch.cuda.get_device_name(0),
    )

    print(

        "CUDA version:",

        torch.version.cuda,
    )

    gpu_memory = (

        torch.cuda.get_device_properties(0)

        .total_memory

        / 1024**3
    )

    print(

        "GPU memory:",

        round(gpu_memory, 2),

        "GB",
    )

    print("PASS: GPU is available")

    # --------------------------------------------------------
    # DATASET
    # --------------------------------------------------------

    data_dir = project / "data"

    data_dir.mkdir(

        parents=True,

        exist_ok=True,
    )

    source_dataset = Path(

        "/volume/fraudTrain.csv"
    )

    if not source_dataset.exists():

        raise FileNotFoundError(

            "fraudTrain.csv not found in Modal Volume"
        )

    dataset = data_dir / "fraudTrain.csv"

    if not dataset.exists():

        dataset.symlink_to(source_dataset)

    print(

        "Dataset size:",

        round(

            source_dataset.stat().st_size

            / 1024**2,

            2,
        ),

        "MiB",
    )

    print("PASS: Training dataset available")

    # --------------------------------------------------------
    # OUTPUT DIRECTORIES
    # --------------------------------------------------------

    output_dir = Path(

        "/volume/mlp_output"
    )

    results_dir = output_dir / "results"

    models_dir = output_dir / "models"

    results_dir.mkdir(

        parents=True,

        exist_ok=True,
    )

    models_dir.mkdir(

        parents=True,

        exist_ok=True,
    )

    # --------------------------------------------------------
    # TRAINING
    # --------------------------------------------------------

    from src.training import train_mlp

    # Save outputs directly to persistent Modal Volume.

    train_mlp.RESULTS_DIR = results_dir

    train_mlp.MODELS_DIR = models_dir

    train_mlp.MODEL_PATH = (

        models_dir / "mlp_fraud.pt"
    )

    train_mlp.PREPROCESSOR_PATH = (

        models_dir / "mlp_preprocessor.joblib"
    )

    train_mlp.CONFIG_PATH = (

        models_dir / "mlp_config.json"
    )

    print("\n=== STARTING GPU TRAINING ===")

    try:

        train_mlp.main()

    finally:

        # Preserve available outputs even if training
        # raises a normal Python exception.

        volume.commit()

        print(

            "\nAvailable outputs committed to Modal Volume"
        )

    # --------------------------------------------------------
    # VERIFY OUTPUTS
    # --------------------------------------------------------

    expected_models = [

        "mlp_fraud.pt",

        "mlp_preprocessor.joblib",

        "mlp_config.json",
    ]

    for filename in expected_models:

        path = models_dir / filename

        assert path.exists(), (

            f"Missing output: {filename}"
        )

        print(f"PASS: {filename}")

    print("\n=== SAVED MODEL FILES ===")

    for path in sorted(models_dir.iterdir()):

        print(

            path.name,

            f"{path.stat().st_size / 1024:.2f} KB",
        )

    print("\n=== SAVED RESULT FILES ===")

    for path in sorted(results_dir.iterdir()):

        print(path.name)

    elapsed = time.perf_counter() - start_time

    print(

        f"\nModal execution time: "

        f"{elapsed:.2f} seconds"
    )

    print(

        f"Modal execution time: "

        f"{elapsed / 60:.2f} minutes"
    )

    print(

        "\nSUCCESS: GPU training completed"
    )

    return {

        "status": "success",

        "gpu": torch.cuda.get_device_name(0),

        "execution_seconds": elapsed,

        "output_directory": str(output_dir),
    }


# ============================================================
# LOCAL ENTRYPOINT
# ============================================================

@app.local_entrypoint()
def main():

    print("\n=== STARTING MODAL MLP ===")

    print("Requested GPU:", GPU_TYPE)

    result = train.remote()

    print("\n=== MODAL RESULT ===")

    print(result)
