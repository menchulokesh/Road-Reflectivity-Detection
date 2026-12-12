

from pathlib import Path
import math

import mlflow
from mlflow.tracking import MlflowClient
from ultralytics import YOLO


# ======================================
# 1. PROJECT CONFIGURATION
# ======================================

import os

BASE_DIR = Path(__file__).resolve().parent.parent

# Use the existing project directory when supplied by GitHub Actions.
PROJECT_DIR = Path(
    os.getenv("PIPELINE_PROJECT_DIR", str(BASE_DIR)
    )
).resolve()

MODEL_PATH = Path(
    os.getenv(
        "CANDIDATE_MODEL_PATH",
        str(PROJECT_DIR / "models" / "candidate.pt")
        if (PROJECT_DIR / "models" / "candidate.pt").is_file()
        else str(PROJECT_DIR / "models" / "best.pt")
    )
).resolve()
DATA_PATH = PROJECT_DIR / "dataset" / "data.yaml"
DATABASE_PATH = PROJECT_DIR / "mlflow.db"

EXPERIMENT_NAME = "Road-Reflectivity-Detection"
REGISTERED_MODEL_NAME = "Road-Reflectivity-YOLOv8"

ARTIFACT_PATH = PROJECT_DIR / "artifacts" / "pipeline"
IMAGE_SIZE = 640
BATCH_SIZE = 8
DEVICE = "cpu"

# ======================================
# 2. QUALITY GATE THRESHOLDS
# ======================================

THRESHOLDS = {
    "precision": 0.65,
    "recall": 0.60,
    "mAP50": 0.60,
    "mAP50_95": 0.45,
    "reflective_recall": 0.60,
    "reflective_mAP50": 0.60
}

REFLECTIVE_CLASS_ID = 1


# ======================================
# 3. CHECK PROJECT FILES
# ======================================

def check_files():

    print("\nChecking project files...")

    required_files = [
        MODEL_PATH,
        DATA_PATH
    ]

    for file_path in required_files:
        if not file_path.is_file():
            raise FileNotFoundError(
                f"Required file not found: {file_path}"
            )

        print("Found:", file_path)

    print("All required files are available.")


# ======================================
# 4. CONFIGURE MLFLOW
# ======================================

def configure_mlflow():

    tracking_uri = (
        f"sqlite:///{DATABASE_PATH.as_posix()}"
    )

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_registry_uri(tracking_uri)

    mlflow.set_experiment(EXPERIMENT_NAME)

    print("\nMLflow configured successfully.")
    print("Experiment:", EXPERIMENT_NAME)
    print("Tracking URI:", tracking_uri)


# ======================================
# 5. EVALUATE CANDIDATE MODEL
# ======================================

def evaluate_candidate():

    print("\nLoading YOLOv8 Large model...")

    model = YOLO(str(MODEL_PATH))

    ARTIFACT_PATH.mkdir(
        parents=True,
        exist_ok=True
    )

    print("\nStarting validation...")
    print("Device:", DEVICE)
    print("Image size:", IMAGE_SIZE)

    results = model.val(
        data=str(DATA_PATH),
        split="val",
        imgsz=IMAGE_SIZE,
        batch=BATCH_SIZE,
        workers=0,
        device=DEVICE,
        project=str(ARTIFACT_PATH),
        name="candidate_validation",
        exist_ok=True,
        plots=False
    )

    # Check that the reflective class metrics exist.
    if len(results.box.p) <= REFLECTIVE_CLASS_ID:
        raise RuntimeError(
            "Reflective class metrics are unavailable."
        )

    metrics = {
        "precision": float(results.box.mp),
        "recall": float(results.box.mr),
        "mAP50": float(results.box.map50),
        "mAP50_95": float(results.box.map),

        "reflective_precision": float(
            results.box.p[REFLECTIVE_CLASS_ID]
        ),

        "reflective_recall": float(
            results.box.r[REFLECTIVE_CLASS_ID]
        ),

        "reflective_mAP50": float(
            results.box.ap50[REFLECTIVE_CLASS_ID]
        ),

        "reflective_mAP50_95": float(
            results.box.maps[REFLECTIVE_CLASS_ID]
        )
    }

    for name, value in metrics.items():
        if not math.isfinite(value):
            raise RuntimeError(
                f"Invalid evaluation metric: {name}={value}"
            )

    return metrics, Path(results.save_dir)


# ======================================
# 6. CHECK QUALITY GATE
# ======================================

def check_quality_gate(metrics):

    print("\n===================================")
    print("        MODEL QUALITY GATE")
    print("===================================")

    all_passed = True

    for metric_name, minimum in THRESHOLDS.items():

        actual = metrics[metric_name]

        passed = actual >= minimum

        status = "PASS" if passed else "FAIL"

        print(
            f"{metric_name:22} "
            f"Actual: {actual:.4f} | "
            f"Required: {minimum:.4f} | "
            f"{status}"
        )

        if not passed:
            all_passed = False

    if all_passed:
        print("\nQUALITY GATE PASSED!")
    else:
        print("\nQUALITY GATE FAILED!")

    return all_passed


# ======================================
# 7. LOG RESULTS TO MLFLOW
# ======================================

def log_results(metrics, save_dir):

    print("\nLogging results to MLflow...")

    with mlflow.start_run(
        run_name="YOLOv8-Large-Automated-Validation"
    ) as run:

        mlflow.log_params({
            "model": "YOLOv8 Large",
            "dataset": "Road Reflectivity",
            "classes": 2,
            "image_size": IMAGE_SIZE,
            "batch_size": BATCH_SIZE,
            "device": DEVICE,
            "evaluation_split": "val"
        })

        mlflow.log_metrics(metrics)

        mlflow.log_params({
            f"minimum_{name}": value
            for name, value in THRESHOLDS.items()
        })

        mlflow.log_artifact(
            str(MODEL_PATH),
            artifact_path="weights"
        )

        if save_dir.is_dir():
            mlflow.log_artifacts(
                str(save_dir),
                artifact_path="validation_results"
            )

        run_id = run.info.run_id

    print("\nMLflow logging completed.")
    print("Run ID:", run_id)

    return run_id


# ======================================
# 8. REGISTER APPROVED MODEL
# ======================================


def register_approved_model(run_id):

    client = MlflowClient()

    existing_models = {
        model.name
        for model in client.search_registered_models()
    }

    if REGISTERED_MODEL_NAME not in existing_models:
        client.create_registered_model(
            REGISTERED_MODEL_NAME
        )
        print("Registered model created.")

    artifact_uri = f"runs:/{run_id}/weights/best.pt"

    print("\nRegistering approved candidate...")

    version = client.create_model_version(
        name=REGISTERED_MODEL_NAME,
        source=artifact_uri,
        run_id=run_id
    )

    print("Waiting for model registration...")

    client.wait_until_model_version_ready(
        name=REGISTERED_MODEL_NAME,
        version=version.version,
        timeout=300
    )

    registered_version = client.get_model_version(
        name=REGISTERED_MODEL_NAME,
        version=version.version
    )

    if registered_version.status != "READY":
        raise RuntimeError(
            f"Model registration failed: {registered_version.status}"
        )

    print("\nMODEL REGISTRATION SUCCESSFUL")
    print("Model:", REGISTERED_MODEL_NAME)
    print("New version:", version.version)

    print("\nPromoting approved model to champion...")

    client.set_registered_model_alias(
        name=REGISTERED_MODEL_NAME,
        alias="champion",
        version=version.version
    )

    champion = client.get_model_version_by_alias(
        name=REGISTERED_MODEL_NAME,
        alias="champion"
    )

    print("\nCHAMPION PROMOTION SUCCESSFUL")
    print("Champion version:", champion.version)


# ======================================
# 9. MAIN PIPELINE
# ======================================

def main():

    print("\n===================================")
    print(" ROAD REFLECTIVITY MLOPS PIPELINE")
    print("===================================")

    check_files()

    configure_mlflow()

    metrics, save_dir = evaluate_candidate()

    print("\nValidation metrics:")

    for name, value in metrics.items():
        print(f"{name}: {value:.4f}")

    run_id = log_results(metrics, save_dir)

    
    approved = check_quality_gate(metrics)

    if approved:
        register_approved_model(run_id)
    else:
        print("\nCandidate was NOT registered.")
        print("Existing champion model remains unchanged.")

    print("\n===================================")

    if approved:
        print("MODEL APPROVAL STATUS: APPROVED")
        print("PIPELINE EXECUTION STATUS: SUCCESS")
    else:
        print("MODEL APPROVAL STATUS: REJECTED")
        print("PIPELINE EXECUTION STATUS: SUCCESS")
        print("QUALITY GATE FAILED.")
        print("Candidate was NOT registered.")
        print("Existing champion model remains unchanged.")

    print("===================================")

    return approved


if __name__ == "__main__":
    approved = main()
    raise SystemExit(0)